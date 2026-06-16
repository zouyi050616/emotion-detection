import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from config import DATASET_DIR, FER2013_LABELS, ensure_output_dirs


USAGE_TO_SPLIT = {
    "Training": "train",
    "PublicTest": "val",
    "PrivateTest": "test",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert FER2013 CSV into image folders.")
    parser.add_argument("--csv", required=True, type=Path, help="Path to fer2013.csv.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATASET_DIR / "fer2013_imagefolder",
        help="Output image-folder dataset directory.",
    )
    parser.add_argument("--limit-per-split", type=int, default=0, help="Optional debug limit for each split.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.csv)
    required_columns = {"emotion", "pixels", "Usage"}
    missing = required_columns.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required FER2013 columns: {sorted(missing)}")

    counters = {split: 0 for split in USAGE_TO_SPLIT.values()}
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Converting FER2013"):
        split = USAGE_TO_SPLIT.get(str(row["Usage"]), "train")
        if args.limit_per_split and counters[split] >= args.limit_per_split:
            continue

        label_index = int(row["emotion"])
        label = FER2013_LABELS[label_index]
        pixels = np.fromstring(row["pixels"], dtype=np.uint8, sep=" ")
        if pixels.size != 48 * 48:
            raise ValueError(f"Unexpected pixel count {pixels.size}; expected 2304.")

        image = pixels.reshape(48, 48)
        target_dir = args.out_dir / split / label
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / f"{split}_{label}_{counters[split]:06d}.png"
        cv2.imwrite(str(target_path), image)
        counters[split] += 1

    print("Done. Image-folder dataset written to:")
    print(args.out_dir)
    print("Counts:", counters)


if __name__ == "__main__":
    main()
