from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs/solar_crack/yolov8s_crack/weights/best.pt"
DATA_YAML = ROOT / "data.yaml"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun train.py first.")

    model = YOLO(str(MODEL_PATH))
    device = 0 if torch.cuda.is_available() else "cpu"

    metrics = model.val(
        data=str(DATA_YAML),
        imgsz=1024,
        batch=8,
        device=device,
        split="val",
        plots=True,
    )

    print("\n========== Validation ==========")
    print(f"mAP50-95: {metrics.box.map:.4f}")
    print(f"mAP50:    {metrics.box.map50:.4f}")
    print(f"mAP75:    {metrics.box.map75:.4f}")
    print("Per-class mAP50-95:", metrics.box.maps)

if __name__ == "__main__":
    main()
