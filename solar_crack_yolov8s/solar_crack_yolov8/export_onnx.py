from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs/solar_crack/yolov8s_crack/weights/best.pt"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    result = model.export(
        format="onnx",
        imgsz=1024,
        dynamic=True,
        simplify=True,
        opset=17,
    )
    print(f"Export complete: {result}")

if __name__ == "__main__":
    main()
