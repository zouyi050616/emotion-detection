from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from torchvision import transforms

from config import DEFAULT_MODEL_PATH, MODEL_INPUT_SIZE
from model import build_image_model, build_model


def load_checkpoint(model_path: Path, device: torch.device):
    return torch.load(model_path, map_location=device, weights_only=False)


class EmotionPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH) -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        checkpoint = load_checkpoint(model_path, self.device)
        self.class_names: List[str] = checkpoint["class_names"]
        self.image_size = int(checkpoint.get("image_size", MODEL_INPUT_SIZE))
        self.architecture = checkpoint.get("architecture", "convnext_tiny")
        self.model = build_image_model(self.architecture, num_classes=len(self.class_names), pretrained=False)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose(
            [
                transforms.ToPILImage(),
                transforms.Resize((self.image_size, self.image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def predict_bgr(self, bgr_face: np.ndarray) -> Tuple[str, float, List[float]]:
        probs = self.predict_proba_bgr(bgr_face)
        index = int(probs.argmax())
        return self.class_names[index], float(probs[index]), probs.tolist()

    def predict_proba_bgr(self, bgr_face: np.ndarray) -> np.ndarray:
        rgb_face = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2RGB)
        tensor = self.transform(rgb_face).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
        return probs

    def predict_bgr_tta(self, bgr_face: np.ndarray) -> Tuple[str, float, List[float]]:
        probs_list = [self.predict_proba_bgr(bgr_face)]
        flipped = cv2.flip(bgr_face, 1)
        probs_list.append(self.predict_proba_bgr(flipped))
        avg_probs = np.mean(np.stack(probs_list, axis=0), axis=0)
        index = int(avg_probs.argmax())
        return self.class_names[index], float(avg_probs[index]), avg_probs.tolist()


class CnnEmotionPredictor:
    def __init__(self, model_path: Path) -> None:
        self.device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        checkpoint = load_checkpoint(model_path, self.device)
        self.class_names: List[str] = checkpoint["class_names"]
        self.image_size = int(checkpoint.get("image_size", 48))
        self.model = build_model(num_classes=len(self.class_names))
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()

    def predict_bgr(self, bgr_face: np.ndarray) -> Tuple[str, float, List[float]]:
        gray_face = cv2.cvtColor(bgr_face, cv2.COLOR_BGR2GRAY)
        face = cv2.resize(gray_face, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        face = cv2.equalizeHist(face)
        face = face.astype(np.float32) / 255.0
        face = (face - 0.5) / 0.5
        tensor = torch.from_numpy(face).unsqueeze(0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu().numpy()
        index = int(probs.argmax())
        return self.class_names[index], float(probs[index]), probs.tolist()
