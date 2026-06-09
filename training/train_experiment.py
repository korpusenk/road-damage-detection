"""Обучение одного эксперимента."""

import argparse
import json
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_config(exp_dir: Path, config: dict):
    exp_dir.mkdir(parents=True, exist_ok=True)
    with open(exp_dir / "experiment_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def train_yolo_experiment(cfg: dict, data_yaml: str, results_root: Path, device: str):
    from models.yolo_wrapper import train_yolo

    exp_dir = results_root / cfg["name"]
    save_config(exp_dir, {**cfg, "started_at": datetime.now().isoformat(), "device": device})

    out = train_yolo(
        weights=cfg["weights"],
        data_yaml=data_yaml,
        project=str(results_root),
        name=cfg["name"],
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        imgsz=cfg["imgsz"],
        lr0=cfg["lr0"],
        seed=cfg["seed"],
        device=device,
    )
    return out


def train_faster_rcnn_experiment(cfg: dict, data_root: Path, results_root: Path, device: str):
    from models.faster_rcnn import train_faster_rcnn

    exp_dir = results_root / cfg["name"]
    save_config(exp_dir, {**cfg, "started_at": datetime.now().isoformat(), "device": device})

    return train_faster_rcnn(
        data_root=data_root,
        output_dir=exp_dir,
        epochs=cfg["epochs"],
        batch=cfg["batch"],
        imgsz=cfg["imgsz"],
        lr=cfg["lr0"],
        seed=cfg["seed"],
        device=device,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True, help="Имя эксперимента")
    parser.add_argument("--device", default="0")
    args = parser.parse_args()

    from models.configs import EXPERIMENTS

    exp = next((e for e in EXPERIMENTS if e.name == args.name), None)
    if exp is None:
        raise ValueError(f"Эксперимент {args.name} не найден")

    cfg = exp.to_dict()
    set_seed(cfg["seed"])
    results_root = ROOT / "results" / "experiments"
    data_yaml = str(ROOT / "data" / "data.yaml")
    data_root = ROOT / "datasets"

    if cfg["model_type"] == "yolo":
        train_yolo_experiment(cfg, data_yaml, results_root, args.device)
    else:
        device = f"cuda:{args.device}" if args.device.isdigit() else args.device
        train_faster_rcnn_experiment(cfg, data_root, results_root, device)

    print(f"Эксперимент {args.name} завершён")


if __name__ == "__main__":
    main()
