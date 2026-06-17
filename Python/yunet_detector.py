from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np
import requests

from config import YUNET_MODEL_PATH, YUNET_MODEL_URL, ensure_output_dirs


Landmarks = Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class Face:
    x: int
    y: int
    w: int
    h: int
    score: float
    landmarks: Landmarks = ()


def download_yunet_model(model_path: Path = YUNET_MODEL_PATH) -> Path:
    ensure_output_dirs()
    if model_path.exists() and model_path.stat().st_size > 100_000:
        return model_path

    model_path.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(YUNET_MODEL_URL, timeout=60)
    response.raise_for_status()
    model_path.write_bytes(response.content)
    if model_path.stat().st_size <= 100_000:
        raise RuntimeError(f"Downloaded YuNet model looks too small: {model_path}")
    return model_path


class YuNetFaceDetector:
    def __init__(
        self,
        model_path: Path = YUNET_MODEL_PATH,
        score_threshold: float = 0.75,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        model_path = download_yunet_model(model_path)
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path),
            "",
            (320, 320),
            score_threshold,
            nms_threshold,
            top_k,
        )

    def detect(self, image: np.ndarray) -> List[Face]:
        height, width = image.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image)
        if faces is None:
            return []

        results: List[Face] = []
        for face in faces:
            x, y, w, h = face[:4]
            score = float(face[-1])
            x0 = max(0, int(round(x)))
            y0 = max(0, int(round(y)))
            x1 = min(width, int(round(x + w)))
            y1 = min(height, int(round(y + h)))
            box_w = max(0, x1 - x0)
            box_h = max(0, y1 - y0)
            if box_w == 0 or box_h == 0:
                continue
            landmarks: Landmarks = ()
            if len(face) >= 15:
                points = face[4:14].reshape(5, 2)
                landmarks = tuple((float(px), float(py)) for px, py in points)
            results.append(Face(x0, y0, box_w, box_h, score, landmarks))
        return results


def square_box(
    x: int,
    y: int,
    w: int,
    h: int,
    image_width: int,
    image_height: int,
    margin: float = 0.20,
) -> Tuple[int, int, int, int]:
    side = max(w, h) * (1.0 + 2.0 * margin)
    cx = x + w / 2.0
    cy = y + h / 2.0
    x0 = int(round(cx - side / 2.0))
    y0 = int(round(cy - side / 2.0))
    x1 = int(round(cx + side / 2.0))
    y1 = int(round(cy + side / 2.0))

    if x0 < 0:
        x1 -= x0
        x0 = 0
    if y0 < 0:
        y1 -= y0
        y0 = 0
    if x1 > image_width:
        x0 -= x1 - image_width
        x1 = image_width
    if y1 > image_height:
        y0 -= y1 - image_height
        y1 = image_height

    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(image_width, x1)
    y1 = min(image_height, y1)
    return x0, y0, x1, y1


def expand_box(
    x: int,
    y: int,
    w: int,
    h: int,
    image_width: int,
    image_height: int,
    margin: float = 0.20,
) -> Tuple[int, int, int, int]:
    return square_box(x, y, w, h, image_width, image_height, margin)


def _transform_box(matrix: np.ndarray, x: int, y: int, w: int, h: int) -> Tuple[int, int, int, int]:
    corners = np.array(
        [
            [x, y, 1.0],
            [x + w, y, 1.0],
            [x, y + h, 1.0],
            [x + w, y + h, 1.0],
        ],
        dtype=np.float32,
    )
    transformed = corners @ matrix.T
    x0, y0 = transformed.min(axis=0)
    x1, y1 = transformed.max(axis=0)
    return int(round(x0)), int(round(y0)), int(round(x1 - x0)), int(round(y1 - y0))


def aligned_square_crop(image: np.ndarray, face: Face, margin: float = 0.20) -> np.ndarray:
    height, width = image.shape[:2]
    source = image
    x, y, w, h = face.x, face.y, face.w, face.h

    if len(face.landmarks) >= 2:
        left_eye, right_eye = sorted(face.landmarks[:2], key=lambda point: point[0])
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        eye_distance = float(np.hypot(dx, dy))
        angle = float(np.degrees(np.arctan2(dy, dx))) if eye_distance > 1.0 else 0.0

        if eye_distance > 1.0 and abs(angle) <= 35.0:
            center = (face.x + face.w / 2.0, face.y + face.h / 2.0)
            matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
            source = cv2.warpAffine(
                image,
                matrix,
                (width, height),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            x, y, w, h = _transform_box(matrix, face.x, face.y, face.w, face.h)

    x0, y0, x1, y1 = square_box(x, y, w, h, width, height, margin=margin)
    crop = source[y0:y1, x0:x1]
    if crop.size == 0:
        x0, y0, x1, y1 = square_box(face.x, face.y, face.w, face.h, width, height, margin=margin)
        crop = image[y0:y1, x0:x1]
    return crop
