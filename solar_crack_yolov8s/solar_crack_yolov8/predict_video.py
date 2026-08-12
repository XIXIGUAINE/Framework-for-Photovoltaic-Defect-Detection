from pathlib import Path
import cv2
import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "runs/solar_crack/yolov8s_crack/weights/best.pt"
VIDEO_PATH = ROOT / "solar_panel.mp4"
OUTPUT_PATH = ROOT / "solar_crack_result.mp4"

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Input video not found: {VIDEO_PATH}")

    model = YOLO(str(MODEL_PATH))
    device = 0 if torch.cuda.is_available() else "cpu"
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25.0

    writer = cv2.VideoWriter(
        str(OUTPUT_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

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
            writer.write(annotated)
            cv2.imshow("Solar Crack Detection - press Q to quit", annotated)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()

    print(f"Saved: {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
