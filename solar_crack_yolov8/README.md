# YOLOv8 太阳能板裂缝检测完整项目

本项目用于单类别 `crack`（太阳能板裂缝）目标检测。

## 1. 环境

推荐 Python 3.10 或 3.11。

```bash
python -m venv .venv
```

Windows:
```bash
.venv\Scripts\activate
```

Linux/macOS:
```bash
source .venv/bin/activate
```

安装依赖：
```bash
pip install -r requirements.txt
```

> 如果你需要 NVIDIA GPU，请根据你的 CUDA 环境安装匹配的 PyTorch 版本。

## 2. 数据集

目录已经创建：

```text
datasets/solar_crack/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

每张图片必须有同名 txt 标签，例如：

```text
images/train/001.jpg
labels/train/001.txt
```

标签格式：

```text
class_id x_center y_center width height
```

坐标均归一化到 `[0, 1]`。

单类别裂缝：
```text
0 0.531250 0.447917 0.187500 0.041667
```

## 3. 数据检查

放好数据后执行：

```bash
python check_dataset.py
```

## 4. 训练

```bash
python train.py
```

默认：
- 模型：`yolov8s.pt`
- 输入：1024
- epochs：150
- batch：8
- 类别：crack

模型会保存到：

```text
runs/solar_crack/yolov8s_crack/weights/best.pt
```

若显存不足，请在 `train.py` 中把 `batch=8` 改成 4 或 2，或者把 `imgsz=1024` 改成 800/640。

## 5. 验证

```bash
python val.py
```

输出 mAP50-95、mAP50、mAP75 等指标。

## 6. 图片检测

把图片放入：

```text
test_images/
```

执行：

```bash
python predict.py
```

结果输出到：

```text
runs/predict/solar_crack/
```

## 7. 视频检测

把视频放到项目根目录并命名：

```text
solar_panel.mp4
```

运行：

```bash
python predict_video.py
```

结果：

```text
solar_crack_result.mp4
```

## 8. 摄像头检测

```bash
python predict_camera.py
```

按 `Q` 退出。

## 9. ONNX 导出

训练完成后：

```bash
python export_onnx.py
```

## 10. 可选：自动划分原始数据

创建：

```text
raw/
├── images/
└── labels/
```

将全部原图及同名 YOLO 标签放进去，然后：

```bash
python split_dataset.py
```

默认按 70% / 20% / 10% 划分 train / val / test。

## 裂缝检测建议

裂缝属于细长、小目标，建议优先保证原图清晰度，并使用 `imgsz=1024` 或更高分辨率。若原图非常大且裂缝只有少量像素，进一步建议使用切片/滑窗检测，而不是把整张 4K/6K 图直接压缩到 640。

如果你的目标不是矩形框定位，而是需要裂缝的真实轮廓、面积和长度，请改用 YOLO segmentation。
