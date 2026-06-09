"""Запуск обучения через Ultralytics."""

from pathlib import Path

from ultralytics import YOLO


def train_yolo(
    weights: str,
    data_yaml: str,
    project: str,
    name: str,
    epochs: int,
    batch: int,
    imgsz: int,
    lr0: float,
    seed: int = 42,
    device: str = "0",
) -> Path:
    model = YOLO(weights)
    results = model.train(
        data=data_yaml,
        project=project,
        name=name,
        epochs=epochs,
        batch=batch,
        imgsz=imgsz,
        lr0=lr0,
        seed=seed,
        device=device,
        patience=15,
        save=True,
        plots=True,
        verbose=True,
        exist_ok=True,
    )
    return Path(project) / name
