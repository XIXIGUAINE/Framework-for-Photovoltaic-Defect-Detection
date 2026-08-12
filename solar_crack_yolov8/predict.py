from pathlib import Path
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs/solar_crack/yolov8s_crack/weights/best.pt"
SOURCE = ROOT / "test_images"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}\nRun train.py first.")

    model = YOLO(str(MODEL_PATH))
    device = 0 if torch.cuda.is_available() else "cpu"

    results = model.predict(
        source=str(SOURCE),
        conf=0.25,
        iou=0.50,
        imgsz=1024,
        device=device,
        save=True,
        save_txt=True,
        save_conf=True,
        project=str(ROOT / "runs/predict"),
        name="solar_crack",
        exist_ok=True,
        verbose=True,
    )

    total = 0
    for i, result in enumerate(results, start=1):
        boxes = result.boxes
        count = 0 if boxes is None else len(boxes)
        total += count
        print(f"\nImage {i}: {count} crack(s)")
        if boxes is not None:
            for j, box in enumerate(boxes, start=1):
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                print(
                    f"  #{j}: class={model.names[cls_id]}, conf={conf:.3f}, "
                    f"bbox=({x1}, {y1}, {x2}, {y2})"
                )

    print(f"\nTotal cracks: {total}")
    print(f"Saved to: {ROOT / 'runs/predict/solar_crack'}")

if __name__ == "__main__":
    main()
