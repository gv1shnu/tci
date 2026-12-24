"""Download pinned public detector weights and official EasyOCR models."""

import argparse
import hashlib
import urllib.request
from pathlib import Path

PLATE_URL = "https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/83c98fbe7412fe8b3950adb5637cfd08b0f04809/best.pt"
PLATE_SHA256 = "2d95861825bb4184404344c9cf809f40fd31dba785fe54e8ba5b9a3583789822"
# IISc's Indian-traffic detector (UVH-26, Apache-2.0), used beside the general YOLO model.
INDIAN_URL = "https://huggingface.co/iisc-aim/UVH-26/resolve/4a22412775adb6f97f22735647afee976b4638a0/weights/YOLOv11-S/UVH-26-MV-YOLOv11-S.pt"
INDIAN_SHA256 = "12dbeb8f6fa207d19446fa652fc4313359fbec267027c8c01641004dcf1d0150"


def fetch(url: str, path: Path, sha256: str) -> None:
    if not path.exists():
        urllib.request.urlretrieve(url, path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != sha256:
        path.unlink()
        raise RuntimeError(f"{path.name} checksum mismatch; download removed.")


parser = argparse.ArgumentParser()
parser.add_argument("--ocr", action="store_true")
args = parser.parse_args()
Path("models").mkdir(exist_ok=True)
from ultralytics import YOLO  # noqa: E402

model = YOLO("models/yolo11n.pt")
print(f"Detector ready: {model.ckpt_path}")
fetch(INDIAN_URL, Path("models/uvh26_yolo11s.pt"), INDIAN_SHA256)
print("Indian traffic detector ready")
if args.ocr:
    fetch(PLATE_URL, Path("models/license_plate.pt"), PLATE_SHA256)
    import easyocr

    easyocr.Reader(
        ["en"],
        gpu=False,
        model_storage_directory="models/ocr",
        download_enabled=True,
        verbose=False,
    )
    print("Plate detector and OCR models ready")
