"""Сбор метрик в одну таблицу."""

import json
import sys
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP_ROOT = ROOT / "results" / "experiments"
OUTPUT = ROOT / "results" / "summary"
OUTPUT.mkdir(parents=True, exist_ok=True)


def parse_yolo_results(exp_dir: Path) -> dict | None:
    """Читает results.csv из папки ultralytics train."""
    csv_path = exp_dir / "results.csv"
    if not csv_path.exists():
        return None

    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]
    last = df.iloc[-1]

    metrics = {
        "epochs_trained": len(df),
        "train_box_loss": float(last.get("train/box_loss", 0)),
        "train_cls_loss": float(last.get("train/cls_loss", 0)),
        "train_dfl_loss": float(last.get("train/dfl_loss", 0)),
        "val_box_loss": float(last.get("val/box_loss", 0)),
        "val_cls_loss": float(last.get("val/cls_loss", 0)),
        "precision": float(last.get("metrics/precision(B)", last.get("metrics/precision", 0))),
        "recall": float(last.get("metrics/recall(B)", last.get("metrics/recall", 0))),
        "mAP50": float(last.get("metrics/mAP50(B)", last.get("metrics/mAP50", 0))),
        "mAP50_95": float(last.get("metrics/mAP50-95(B)", last.get("metrics/mAP50-95", 0))),
        "fitness": float(last.get("fitness", 0)),
    }

    # История для графиков
    history = {
        "epoch": df["epoch"].tolist() if "epoch" in df.columns else list(range(1, len(df) + 1)),
        "train_box_loss": df.get("train/box_loss", pd.Series()).tolist(),
        "val_box_loss": df.get("val/box_loss", pd.Series()).tolist(),
        "mAP50": df.get("metrics/mAP50(B)", df.get("metrics/mAP50", pd.Series())).tolist(),
        "mAP50_95": df.get("metrics/mAP50-95(B)", df.get("metrics/mAP50-95", pd.Series())).tolist(),
        "precision": df.get("metrics/precision(B)", df.get("metrics/precision", pd.Series())).tolist(),
        "recall": df.get("metrics/recall(B)", df.get("metrics/recall", pd.Series())).tolist(),
    }
    metrics["history"] = history
    return metrics


def parse_faster_rcnn_results(exp_dir: Path, imgsz: int) -> dict | None:
    json_path = exp_dir / "results.json"
    if not json_path.exists():
        return None
    with open(json_path, encoding="utf-8") as f:
        history = json.load(f)

    from evaluation.faster_rcnn_metrics import evaluate

    device = "cuda" if torch.cuda.is_available() else "cpu"
    det_metrics = evaluate(exp_dir, ROOT / "datasets", imgsz, device=device)

    out = {
        "epochs_trained": len(history.get("train_loss", [])),
        "train_loss": history["train_loss"][-1] if history.get("train_loss") else 0,
        "val_loss": history["val_loss"][-1] if history.get("val_loss") else 0,
        "history": history,
    }
    if det_metrics:
        out.update(det_metrics)
    return out


def f1_score(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def main():
    from models.configs import EXPERIMENTS

    all_results = []
    for exp in EXPERIMENTS:
        exp_dir = EXP_ROOT / exp.name
        cfg_path = exp_dir / "experiment_config.json"
        config = {}
        if cfg_path.exists():
            with open(cfg_path, encoding="utf-8") as f:
                config = json.load(f)

        if exp.model_type == "yolo":
            metrics = parse_yolo_results(exp_dir)
        else:
            metrics = parse_faster_rcnn_results(exp_dir, exp.imgsz)

        if metrics is None:
            print(f"Нет результатов для {exp.name}")
            continue

        row = {
            "experiment": exp.name,
            "model": exp.weights.replace(".pt", ""),
            "epochs": exp.epochs,
            "batch": exp.batch,
            "imgsz": exp.imgsz,
            "lr0": exp.lr0,
            **{k: v for k, v in metrics.items() if k != "history"},
        }
        if "precision" in metrics and "recall" in metrics:
            row["f1"] = f1_score(metrics["precision"], metrics["recall"])
        all_results.append({"config": config, "metrics": metrics, "summary": row})

    # Таблица
    if all_results:
        df = pd.DataFrame([r["summary"] for r in all_results])
        df.to_csv(OUTPUT / "results_table.csv", index=False, encoding="utf-8-sig")

    with open(OUTPUT / "all_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2, default=str)

    print(f"Собрано {len(all_results)} экспериментов -> {OUTPUT}")
    return all_results


if __name__ == "__main__":
    main()
