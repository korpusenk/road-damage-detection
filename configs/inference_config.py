"""Inference config: weights paths and hyperparameters."""

CLASS_NAMES = {0: "crack", 1: "pothole", 2: "manhole"}
RCNN_CLASS_NAMES = {1: "crack", 2: "pothole", 3: "manhole"}
CLASS_ORDER = ("crack", "pothole", "manhole")
CLASS_COLORS = {
    "crack": (0, 0, 255),
    "pothole": (0, 165, 255),
    "manhole": (0, 255, 255),
}


class ModelInferenceConfig:
    DEFAULTS = {
        "yolo": {"conf": 0.25, "iou": 0.45, "imgsz": 640},
        "rtdetr": {"conf": 0.30, "iou": 0.40, "imgsz": 640},
        "rcnn": {"conf": 0.35, "iou": 0.45, "imgsz": 640},
    }

    CONFIGS = {
        "yolo26s": {
            "path": "results/experiments/yolo26s_exp1/weights/best.pt",
            "type": "yolo",
            "experiment": "yolo26s_exp1",
            **DEFAULTS["yolo"],
        },
        "yolo26m": {
            "path": "results/experiments/yolo26m_exp1/weights/best.pt",
            "type": "yolo",
            "experiment": "yolo26m_exp1",
            **DEFAULTS["yolo"],
        },
        "yolov10m": {
            "path": "results/experiments/yolov10m_exp1/weights/best.pt",
            "type": "yolo",
            "experiment": "yolov10m_exp1",
            **DEFAULTS["yolo"],
        },
        "rtdetr": {
            "path": "results/experiments/rtdetr_l_exp1/weights/best.pt",
            "type": "rtdetr",
            "experiment": "rtdetr_l_exp1",
            **DEFAULTS["rtdetr"],
        },
        "rcnn": {
            "path": "results/experiments/faster_rcnn_exp2/last.pt",
            "type": "rcnn",
            "experiment": "faster_rcnn_exp2",
            **DEFAULTS["rcnn"],
        },
    }

    @classmethod
    def get(cls, model_name: str) -> dict:
        cfg = cls.CONFIGS.get(model_name)
        if not cfg:
            raise ValueError(f"Unknown model: {model_name}. Choose from {list(cls.CONFIGS)}")
        return cfg
