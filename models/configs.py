"""Список экспериментов и кратко про модели."""

from dataclasses import dataclass, asdict
from typing import Any


@dataclass
class ExperimentConfig:
    name: str
    model_type: str  # yolo | faster_rcnn
    weights: str
    epochs: int
    batch: int
    imgsz: int
    lr0: float
    optimizer: str = "AdamW"
    seed: int = 42
    patience: int = 15
    augment: bool = True
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# 5 моделей × 2 эксперимента = 10 экспериментов
EXPERIMENTS: list[ExperimentConfig] = [
    # YOLO26s
    ExperimentConfig(
        name="yolo26s_exp1",
        model_type="yolo",
        weights="yolo26s.pt",
        epochs=30,
        batch=16,
        imgsz=640,
        lr0=0.01,
        description="lr=0.01, batch=16, 640px",
    ),
    ExperimentConfig(
        name="yolo26s_exp2",
        model_type="yolo",
        weights="yolo26s.pt",
        epochs=30,
        batch=8,
        imgsz=512,
        lr0=0.001,
        description="lr=0.001, batch=8, 512px",
    ),
    # YOLO26m
    ExperimentConfig(
        name="yolo26m_exp1",
        model_type="yolo",
        weights="yolo26m.pt",
        epochs=30,
        batch=8,
        imgsz=640,
        lr0=0.01,
        description="lr=0.01, batch=8, 640px",
    ),
    ExperimentConfig(
        name="yolo26m_exp2",
        model_type="yolo",
        weights="yolo26m.pt",
        epochs=30,
        batch=4,
        imgsz=512,
        lr0=0.001,
        description="lr=0.001, batch=4, 512px",
    ),
    # YOLOv10m
    ExperimentConfig(
        name="yolov10m_exp1",
        model_type="yolo",
        weights="yolov10m.pt",
        epochs=30,
        batch=8,
        imgsz=640,
        lr0=0.01,
        description="lr=0.01, batch=8, 640px",
    ),
    ExperimentConfig(
        name="yolov10m_exp2",
        model_type="yolo",
        weights="yolov10m.pt",
        epochs=30,
        batch=4,
        imgsz=512,
        lr0=0.001,
        description="lr=0.001, batch=4, 512px",
    ),
    # RT-DETR-L
    ExperimentConfig(
        name="rtdetr_l_exp1",
        model_type="yolo",
        weights="rtdetr-l.pt",
        epochs=30,
        batch=4,
        imgsz=640,
        lr0=0.0001,
        description="lr=0.0001, batch=4, 640px",
    ),
    ExperimentConfig(
        name="rtdetr_l_exp2",
        model_type="yolo",
        weights="rtdetr-l.pt",
        epochs=30,
        batch=2,
        imgsz=512,
        lr0=0.00001,
        description="lr=1e-5, batch=2, 512px",
    ),
    # Faster R-CNN
    ExperimentConfig(
        name="faster_rcnn_exp1",
        model_type="faster_rcnn",
        weights="fasterrcnn_resnet50_fpn_v2",
        epochs=20,
        batch=4,
        imgsz=640,
        lr0=0.005,
        description="lr=0.005, batch=4, 640px",
    ),
    ExperimentConfig(
        name="faster_rcnn_exp2",
        model_type="faster_rcnn",
        weights="fasterrcnn_resnet50_fpn_v2",
        epochs=20,
        batch=2,
        imgsz=512,
        lr0=0.001,
        description="lr=0.001, batch=2, 512px",
    ),
]

MODEL_DESCRIPTIONS = {
    "yolo26s": {
        "architecture": "компактная YOLO26, быстрая на слабом GPU",
        "params": "~9M",
        "framework": "Ultralytics / PyTorch",
    },
    "yolo26m": {
        "architecture": "средняя YOLO26, чуть точнее за счёт глубины сети",
        "params": "~20M",
        "framework": "Ultralytics / PyTorch",
    },
    "yolov10m": {
        "architecture": "YOLOv10 среднего размера, без NMS на этапе инференса",
        "params": "~16M",
        "framework": "Ultralytics / PyTorch",
    },
    "rtdetr-l": {
        "architecture": "RT-DETR с трансформерным декодером, хорошо ловит мелкие объекты",
        "params": "~32M",
        "framework": "Ultralytics / PyTorch",
    },
    "faster_rcnn": {
        "architecture": "Faster R-CNN + ResNet50-FPN, классическая двухстадийная схема",
        "params": "~41M",
        "framework": "TorchVision / PyTorch",
    },
}
