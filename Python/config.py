from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = PROJECT_ROOT / "Python"
OUTPUTS_DIR = PROJECT_ROOT / "Outputs"

DATASET_DIR = OUTPUTS_DIR / "dataset"
MODEL_DIR = OUTPUTS_DIR / "models"
PREDICTION_DIR = OUTPUTS_DIR / "predictions"
CAPTURE_DIR = OUTPUTS_DIR / "captured_images"
REPORT_DIR = OUTPUTS_DIR / "training_reports"
TEST_IMAGE_DIR = OUTPUTS_DIR / "test_images"

FER2013_LABELS = [
    "angry",
    "disgust",
    "fear",
    "happy",
    "sad",
    "surprise",
    "neutral",
]

EMOTION_CN = {
    "angry": "angry",
    "disgust": "disgust",
    "fear": "fear",
    "happy": "happy",
    "sad": "sad",
    "surprise": "surprise",
    "neutral": "neutral",
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def ensure_output_dirs() -> None:
    for path in [
        OUTPUTS_DIR,
        DATASET_DIR,
        MODEL_DIR,
        PREDICTION_DIR,
        CAPTURE_DIR,
        REPORT_DIR,
        TEST_IMAGE_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
