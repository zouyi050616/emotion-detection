import argparse
from datetime import datetime
from pathlib import Path

import cv2

from config import CAPTURE_DIR, ensure_output_dirs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture images from a camera with OpenCV.")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--out-dir", type=Path, default=CAPTURE_DIR)
    parser.add_argument("--prefix", default="camera")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_output_dirs()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {args.camera_index}")

    print("Camera is open. Press 's' to save an image, 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Could not read frame.")
            break

        cv2.imshow("OpenCV camera capture", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("s"):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = args.out_dir / f"{args.prefix}_{timestamp}.jpg"
            cv2.imwrite(str(output_path), frame)
            print(f"Saved {output_path}")
        elif key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
