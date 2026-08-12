from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
DATA_YAML = ROOT / "data.yaml"

def main():
    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"Missing dataset config: {DATA_YAML}")

    model = YOLO("yolov8s.pt")

    model.train(
        data=str(DATA_YAML),
        epochs=150,
        imgsz=1024,
        batch=8,
        device=device,
        workers=4,
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        patience=30,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=5.0,
        translate=0.1,
        scale=0.4,
        shear=2.0,
        perspective=0.0005,
        flipud=0.2,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.05,
        pretrained=True,
        amp=True,
        cos_lr=True,
        close_mosaic=10,
        val=True,
        project=str(ROOT / "runs/solar_crack"),
        name="yolov8s_crack",
        exist_ok=True,
        save=True,
        save_period=10,
        verbose=True,
        seed=42,
        deterministic=True,
        plots=True,
    )

    best = ROOT / "runs/solar_crack/yolov8s_crack/weights/best.pt"
    print(f"\nTraining complete.\nBest model: {best}")

if __name__ == "__main__":
    main()
