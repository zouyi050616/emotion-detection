import random
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from config import IMAGE_EXTENSIONS


Sample = Tuple[Path, str]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def discover_class_folders(root: Path) -> List[str]:
    return sorted([p.name for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")])


def collect_samples(root: Path, class_names: Sequence[str]) -> List[Sample]:
    samples: List[Sample] = []
    for class_name in class_names:
        class_dir = root / class_name
        if not class_dir.exists():
            continue
        for path in class_dir.rglob("*"):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, class_name))
    return samples


def load_dataset_splits(
    data_dir: Path,
    val_split: float,
    test_split: float,
    seed: int,
) -> Tuple[List[Sample], List[Sample], List[Sample], List[str]]:
    data_dir = data_dir.resolve()
    train_dir = data_dir / "train"
    val_dir = data_dir / "val"
    test_dir = data_dir / "test"

    if train_dir.exists():
        class_names = discover_class_folders(train_dir)
        train_samples = collect_samples(train_dir, class_names)
        val_samples = collect_samples(val_dir, class_names) if val_dir.exists() else []
        test_samples = collect_samples(test_dir, class_names) if test_dir.exists() else []

        if not val_samples:
            train_samples, val_samples = stratified_split(train_samples, val_split, seed)
        if not test_samples and test_split > 0:
            train_samples, test_samples = stratified_split(train_samples, test_split, seed + 1)
        return train_samples, val_samples, test_samples, class_names

    class_names = discover_class_folders(data_dir)
    all_samples = collect_samples(data_dir, class_names)
    train_samples, temp_samples = stratified_split(all_samples, val_split + test_split, seed)
    if not temp_samples:
        return train_samples, [], [], class_names

    relative_test = test_split / max(val_split + test_split, 1e-8)
    val_samples, test_samples = stratified_split(temp_samples, relative_test, seed + 1)
    return train_samples, val_samples, test_samples, class_names


def stratified_split(samples: List[Sample], split_size: float, seed: int) -> Tuple[List[Sample], List[Sample]]:
    if split_size <= 0 or len(samples) < 2:
        return samples, []

    labels = [label for _, label in samples]
    counts = Counter(labels)
    can_stratify = len(counts) > 1 and all(count >= 2 for count in counts.values())
    stratify = labels if can_stratify else None

    train_samples, split_samples = train_test_split(
        samples,
        test_size=split_size,
        random_state=seed,
        shuffle=True,
        stratify=stratify,
    )
    return list(train_samples), list(split_samples)


class EmotionImageDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[Sample],
        class_to_idx: Dict[str, int],
        image_size: int = 48,
        train: bool = False,
    ) -> None:
        self.samples = list(samples)
        self.class_to_idx = class_to_idx
        self.image_size = image_size
        self.train = train

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not read image: {path}")

        image = cv2.resize(image, (self.image_size, self.image_size), interpolation=cv2.INTER_AREA)
        image = cv2.equalizeHist(image)
        if self.train:
            image = augment_grayscale(image)

        image = image.astype(np.float32) / 255.0
        image = (image - 0.5) / 0.5
        tensor = torch.from_numpy(image).unsqueeze(0)
        target = self.class_to_idx[label]
        return tensor, target


def augment_grayscale(image: np.ndarray) -> np.ndarray:
    if random.random() < 0.5:
        image = cv2.flip(image, 1)

    if random.random() < 0.35:
        angle = random.uniform(-10.0, 10.0)
        center = (image.shape[1] / 2, image.shape[0] / 2)
        matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        image = cv2.warpAffine(
            image,
            matrix,
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )

    if random.random() < 0.35:
        alpha = random.uniform(0.85, 1.15)
        beta = random.uniform(-12.0, 12.0)
        image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

    return image


def class_weights(samples: Sequence[Sample], class_to_idx: Dict[str, int]) -> torch.Tensor:
    counts = Counter(label for _, label in samples)
    weights = []
    total = sum(counts.values())
    num_classes = len(class_to_idx)
    for class_name in class_to_idx:
        weights.append(total / max(num_classes * counts.get(class_name, 1), 1))
    return torch.tensor(weights, dtype=torch.float32)
