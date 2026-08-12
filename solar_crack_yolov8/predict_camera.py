from pathlib import Path
import time
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs/solar_crack/yolov8s_crack/weights/best.pt"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))
    device = 0 if torch.cuda.is_available() else "cpu"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera 0.")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    prev = time.time()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = model.predict(
                frame,
                imgsz=1024,
                conf=0.25,
                iou=0.5,
                device=device,
                verbose=False,
            )[0]

            annotated = result.plot()
            now = time.time()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            crack_count = len(result.boxes) if result.boxes is not None else 0

            cv2.putText(
                annotated, f"FPS: {fps:.1f}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )
            cv2.putText(
                annotated, f"Cracks: {crack_count}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
            )

            cv2.imshow("YOLOv8 Solar Crack Detection - press Q to quit", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
