"""Графики по результатам."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SUMMARY = ROOT / "results" / "summary"
PLOTS = ROOT / "results" / "plots"
PLOTS.mkdir(parents=True, exist_ok=True)

MODEL_LABELS = {
    "yolo26s": "YOLO26s",
    "yolo26m": "YOLO26m",
    "yolov10m": "YOLOv10m",
    "rtdetr-l": "RT-DETR-L",
    "fasterrcnn_resnet50_fpn_v2": "Faster R-CNN",
}
COLORS = ["#2563eb", "#7c3aed", "#db2777", "#ea580c", "#059669"]


def load_results():
    path = SUMMARY / "all_results.json"
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _best_per_model(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])
    return df.loc[df.groupby("model")["mAP50_95"].idxmax()].sort_values("mAP50_95", ascending=False)


def plot_loss_curves(results: list):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for res in results:
        name = res["summary"]["experiment"]
        hist = res["metrics"].get("history", {})
        if hist.get("train_box_loss"):
            axes[0].plot(range(1, len(hist["train_box_loss"]) + 1), hist["train_box_loss"], label=name, alpha=0.75)
        if hist.get("val_box_loss"):
            axes[1].plot(range(1, len(hist["val_box_loss"]) + 1), hist["val_box_loss"], label=name, alpha=0.75)
        if hist.get("train_loss"):
            axes[0].plot(range(1, len(hist["train_loss"]) + 1), hist["train_loss"], label=name, alpha=0.75)
        if hist.get("val_loss"):
            axes[1].plot(range(1, len(hist["val_loss"]) + 1), hist["val_loss"], label=name, alpha=0.75)
        if hist.get("mAP50"):
            axes[2].plot(range(1, len(hist["mAP50"]) + 1), hist["mAP50"], label=name, alpha=0.75)
        if hist.get("mAP50_95"):
            axes[3].plot(range(1, len(hist["mAP50_95"]) + 1), hist["mAP50_95"], label=name, alpha=0.75)

    titles = ["Train loss", "Val loss", "mAP@50", "mAP@50-95"]
    for ax, title in zip(axes, titles):
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=6, ncol=2)

    plt.tight_layout()
    plt.savefig(PLOTS / "loss_and_map_curves.png", dpi=150)
    plt.close()


def plot_metrics_comparison(results: list):
    rows = [r["summary"] for r in results if pd.notna(r["summary"].get("mAP50_95"))]
    if not rows:
        return
    df = _best_per_model(pd.DataFrame(rows))

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, metric, title in zip(axes, ["precision", "recall", "f1"], ["Precision", "Recall", "F1"]):
        bars = ax.bar(df["label"], df[metric], color=COLORS[: len(df)])
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.tick_params(axis="x", rotation=20)
        for bar, val in zip(bars, df[metric]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.02, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS / "precision_recall_f1.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, col, title in zip(axes, ["mAP50", "mAP50_95"], ["mAP@50", "mAP@50-95"]):
        bars = ax.bar(df["label"], df[col], color=COLORS[: len(df)])
        ax.set_title(title)
        ax.set_ylim(0, max(0.55, df[col].max() + 0.05))
        ax.tick_params(axis="x", rotation=20)
        for bar, val in zip(bars, df[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.01, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=8)
    plt.tight_layout()
    plt.savefig(PLOTS / "map_comparison.png", dpi=150)
    plt.close()


def plot_hyperparam_dependency(results: list):
    rows = [r["summary"] for r in results if pd.notna(r["summary"].get("mAP50_95"))]
    if not rows:
        return
    df = pd.DataFrame(rows)
    df["label"] = df["model"].map(MODEL_LABELS).fillna(df["model"])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    params = [("lr0", "Learning rate"), ("batch", "Batch size"), ("imgsz", "Image size, px")]
    for ax, (param, xlabel) in zip(axes, params):
        for label in sorted(df["label"].unique()):
            sub = df[df["label"] == label].sort_values(param)
            ax.plot(sub[param], sub["mAP50_95"], "-o", linewidth=2, markersize=6, label=label)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("mAP@50-95")
        ax.grid(True, alpha=0.3)
        if param == "lr0":
            ax.set_xscale("log")
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(PLOTS / "hyperparam_dependency.png", dpi=150)
    plt.close()


def plot_model_comparison(results: list):
    rows = [r["summary"] for r in results if pd.notna(r["summary"].get("mAP50_95"))]
    if not rows:
        return
    df = _best_per_model(pd.DataFrame(rows))

    fig, ax = plt.subplots(figsize=(10, 5))
    x = range(len(df))
    width = 0.35
    ax.bar([i - width / 2 for i in x], df["mAP50"], width, label="mAP@50", color="#3b82f6")
    ax.bar([i + width / 2 for i in x], df["mAP50_95"], width, label="mAP@50-95", color="#f97316")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["label"], rotation=15)
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.6)
    ax.set_title("Best experiment per model")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS / "model_comparison.png", dpi=150)
    plt.close()


def main():
    results = load_results()
    if not results:
        print("Нет данных. Запустите: python finalize.py")
        return
    plot_loss_curves(results)
    plot_metrics_comparison(results)
    plot_hyperparam_dependency(results)
    plot_model_comparison(results)
    print(f"Графики: {PLOTS}")


if __name__ == "__main__":
    main()
