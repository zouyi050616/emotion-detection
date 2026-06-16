import argparse
import json
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch

from config import IMAGE_EXTENSIONS, MODEL_DIR, PREDICTION_DIR, ensure_output_dirs
from model import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect faces and predict facial expressions in images.")
    parser.add_argument("--input", required=True, type=Path, help="Image file or directory.")
    parser.add_argument("--model", type=Path, default=MODEL_DIR / "emotion_cnn.pth")
    parser.add_argument("--out-dir", type=Path, default=PREDICTION_DIR)
    parser.add_argument("--min-face-size", type=int, default=30)
    parser.add_argument("--fallback-whole-image", action="store_true")
    return parser.parse_args()


def load_model(model_path: Path):
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(model_path, map_location=device)
    class_names = checkpoint["class_names"]
    image_size = int(checkpoint.get("image_size", 48))
    model = build_model(num_classes=len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()
    return model, class_names, image_size, device


def preprocess_face(gray_face: np.ndarray, image_size: int) -> torch.Tensor:
    face = cv2.resize(gray_face, (image_size, image_size), interpolation=cv2.INTER_AREA)
    face = cv2.equalizeHist(face)
    face = face.astype(np.float32) / 255.0
    face = (face - 0.5) / 0.5
    return torch.from_numpy(face).unsqueeze(0).unsqueeze(0)


def image_paths(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    return sorted(
        path for path in input_path.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def predict_face(model, gray_face: np.ndarray, class_names: List[str], image_size: int, device: torch.device):
    tensor = preprocess_face(gray_face, image_size).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0].cpu().numpy()
    index = int(probs.argmax())
    return class_names[index], float(probs[index]), probs.tolist()


def annotate_image(
    image_path: Path,
    model,
    class_names: List[str],
    image_size: int,
    device: torch.device,
    face_detector,
    args: argparse.Namespace,
) -> Dict:
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    faces = face_detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(args.min_face_size, args.min_face_size),
    )

    if len(faces) == 0 and args.fallback_whole_image:
        h, w = gray.shape[:2]
        faces = np.array([[0, 0, w, h]])

    detections = []
    for face_index, (x, y, w, h) in enumerate(faces):
        pad = int(0.08 * max(w, h))
        x0 = max(0, x - pad)
        y0 = max(0, y - pad)
        x1 = min(gray.shape[1], x + w + pad)
        y1 = min(gray.shape[0], y + h + pad)
        label, confidence, probabilities = predict_face(
            model,
            gray[y0:y1, x0:x1],
            class_names,
            image_size,
            device,
        )

        cv2.rectangle(image, (x, y), (x + w, y + h), (30, 180, 30), 2)
        text = f"{label}: {confidence:.2f}"
        cv2.putText(image, text, (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 180, 30), 2)
        detections.append(
            {
                "face_index": face_index,
                "box_xywh": [int(x), int(y), int(w), int(h)],
                "label": label,
                "confidence": confidence,
                "probabilities": dict(zip(class_names, probabilities)),
            }
        )

    output_path = args.out_dir / f"{image_path.stem}_pred{image_path.suffix}"
    cv2.imwrite(str(output_path), image)
    return {"input": str(image_path), "output": str(output_path), "detections": detections}


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model, class_names, image_size, device = load_model(args.model)
    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_detector = cv2.CascadeClassifier(cascade_path)
    if face_detector.empty():
        raise RuntimeError(f"Could not load OpenCV Haar cascade: {cascade_path}")

    results = []
    for path in image_paths(args.input):
        result = annotate_image(path, model, class_names, image_size, device, face_detector, args)
        results.append(result)
        print(f"{path.name}: {len(result['detections'])} face(s) -> {result['output']}")

    result_path = args.out_dir / "prediction_results.json"
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prediction metadata saved to {result_path}")


if __name__ == "__main__":
    main()
