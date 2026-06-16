import argparse
from pathlib import Path

import requests
from tqdm import tqdm

from config import TEST_IMAGE_DIR, ensure_output_dirs


PUBLIC_TEST_IMAGES = {
    "single_face_opencv_detect.jpg": "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/cv/face/detect.jpg",
    "multi_face_test3.jpg": "https://raw.githubusercontent.com/informramiz/Face-Detection-OpenCV/master/data/test3.jpg",
    "multi_face_test4.jpg": "https://raw.githubusercontent.com/informramiz/Face-Detection-OpenCV/master/data/test4.jpg",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download public test images for face-expression prediction.")
    parser.add_argument("--out-dir", type=Path, default=TEST_IMAGE_DIR)
    return parser.parse_args()


def download_file(url: str, output_path: Path) -> None:
    response = requests.get(url, timeout=30, stream=True)
    response.raise_for_status()
    total = int(response.headers.get("content-length", 0))
    with output_path.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=output_path.name) as bar:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                bar.update(len(chunk))


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for filename, url in PUBLIC_TEST_IMAGES.items():
        output_path = args.out_dir / filename
        if output_path.exists():
            print(f"Already exists: {output_path}")
            continue
        download_file(url, output_path)
        print(f"Downloaded {output_path}")


if __name__ == "__main__":
    main()
