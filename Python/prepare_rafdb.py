import argparse
import shutil
from pathlib import Path

from sklearn.model_selection import train_test_split
from tqdm import tqdm

from config import DATASET_DIR, RAFDB_LABEL_MAP, ensure_output_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare RAF-DB basic-expression dataset as image folders.")
    parser.add_argument("--raf-root", required=True, type=Path, help="RAF-DB root directory.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DATASET_DIR / "rafdb",
        help="Output directory in train/val/test/class_name format.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation ratio split from RAF-DB train set.")
    parser.add_argument("--prefer-aligned", action="store_true", default=True, help="Use aligned images when present.")
    parser.add_argument("--copy", action="store_true", help="Copy images instead of creating symlinks.")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def find_label_file(raf_root: Path) -> Path:
    candidates = [
        raf_root / "basic" / "EmoLabel" / "list_patition_label.txt",
        raf_root / "EmoLabel" / "list_patition_label.txt",
        raf_root / "list_patition_label.txt",
        raf_root / "list_partition_label.txt",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError("Could not find RAF-DB list_patition_label.txt under --raf-root.")


def find_image_dirs(raf_root: Path):
    aligned_candidates = [
        raf_root / "basic" / "Image" / "aligned",
        raf_root / "Image" / "aligned",
        raf_root / "aligned",
    ]
    original_candidates = [
        raf_root / "basic" / "Image" / "original",
        raf_root / "Image" / "original",
        raf_root / "original",
    ]
    aligned_dir = next((path for path in aligned_candidates if path.exists()), None)
    original_dir = next((path for path in original_candidates if path.exists()), None)
    if aligned_dir is None and original_dir is None:
        raise FileNotFoundError("Could not find RAF-DB Image/aligned or Image/original directory.")
    return aligned_dir, original_dir


def resolve_image_path(filename: str, aligned_dir: Path, original_dir: Path, prefer_aligned: bool) -> Path:
    candidates = []
    if prefer_aligned and aligned_dir is not None:
        stem = Path(filename).stem
        suffix = Path(filename).suffix or ".jpg"
        candidates.append(aligned_dir / f"{stem}_aligned{suffix}")
        candidates.append(aligned_dir / filename)
    if original_dir is not None:
        candidates.append(original_dir / filename)
    if aligned_dir is not None:
        candidates.append(aligned_dir / filename)

    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Could not locate RAF-DB image for {filename}")


def link_or_copy(src: Path, dst: Path, copy_file: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if copy_file:
        shutil.copy2(src, dst)
    else:
        dst.symlink_to(src.resolve())


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    label_file = find_label_file(args.raf_root)
    aligned_dir, original_dir = find_image_dirs(args.raf_root)

    train_items = []
    test_items = []
    for line in label_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        filename, label_text = line.split()[:2]
        label = RAFDB_LABEL_MAP[int(label_text)]
        item = (filename, label)
        if filename.startswith("train"):
            train_items.append(item)
        else:
            test_items.append(item)

    labels = [label for _, label in train_items]
    train_items, val_items = train_test_split(
        train_items,
        test_size=args.val_ratio,
        random_state=args.seed,
        shuffle=True,
        stratify=labels,
    )

    split_items = {"train": train_items, "val": val_items, "test": test_items}
    for split, items in split_items.items():
        for filename, label in tqdm(items, desc=f"Preparing {split}"):
            src = resolve_image_path(filename, aligned_dir, original_dir, args.prefer_aligned)
            dst = args.out_dir / split / label / src.name
            link_or_copy(src, dst, args.copy)

    print(f"RAF-DB prepared at {args.out_dir}")
    for split, items in split_items.items():
        print(f"{split}: {len(items)} images")


if __name__ == "__main__":
    main()
