"""Анализ датасета."""

import json
import os
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
OUTPUT = ROOT / "results" / "data_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)


def load_config():
    with open(ROOT / "data" / "data.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def analyze_split(split: str):
    img_dir = DATASETS / split / "images"
    lbl_dir = DATASETS / split / "labels"
    class_counts = Counter()
    boxes_per_image = []
    widths, heights = [], []
    image_sizes = []

    for lbl_file in lbl_dir.glob("*.txt"):
        with open(lbl_file, encoding="utf-8") as f:
            lines = [ln.strip() for ln in f if ln.strip()]
        boxes_per_image.append(len(lines))
        for line in lines:
            parts = line.split()
            cls_id = int(parts[0])
            class_counts[cls_id] += 1
            widths.append(float(parts[3]))
            heights.append(float(parts[4]))

    for img_file in img_dir.iterdir():
        if img_file.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            with Image.open(img_file) as im:
                image_sizes.append(im.size)

    return {
        "num_images": len(list(img_dir.glob("*"))),
        "class_counts": dict(class_counts),
        "avg_boxes_per_image": float(np.mean(boxes_per_image)) if boxes_per_image else 0,
        "bbox_width_mean": float(np.mean(widths)) if widths else 0,
        "bbox_height_mean": float(np.mean(heights)) if heights else 0,
        "image_width_mean": float(np.mean([s[0] for s in image_sizes])) if image_sizes else 0,
        "image_height_mean": float(np.mean([s[1] for s in image_sizes])) if image_sizes else 0,
    }


def plot_class_distribution(stats: dict, config: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    names = config["names"]

    for ax, (split, data) in zip(axes, stats.items()):
        counts = data["class_counts"]
        labels = [names.get(int(k), str(k)) for k in sorted(counts.keys())]
        values = [counts.get(int(k), 0) for k in sorted(counts.keys())]
        ax.bar(labels, values, color=["#4C72B0", "#55A868", "#C44E52"])
        ax.set_title(f"Распределение классов — {split}")
        ax.set_ylabel("Количество объектов")
        ax.tick_params(axis="x", rotation=15)

    plt.tight_layout()
    plt.savefig(OUTPUT / "class_distribution.png", dpi=150)
    plt.close()


def plot_bbox_sizes(stats: dict):
    fig, ax = plt.subplots(figsize=(8, 5))
    splits = list(stats.keys())
    widths = [stats[s]["bbox_width_mean"] for s in splits]
    heights = [stats[s]["bbox_height_mean"] for s in splits]
    x = np.arange(len(splits))
    ax.bar(x - 0.2, widths, 0.4, label="Ширина (норм.)")
    ax.bar(x + 0.2, heights, 0.4, label="Высота (норм.)")
    ax.set_xticks(x)
    ax.set_xticklabels(splits)
    ax.set_title("Средний размер bounding box")
    ax.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT / "bbox_sizes.png", dpi=150)
    plt.close()


def main():
    config = load_config()
    stats = {}
    for split in ["train", "valid"]:
        if (DATASETS / split).exists():
            stats[split] = analyze_split(split)

    out = {"config": config, "splits": stats}
    with open(OUTPUT / "dataset_stats.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    plot_class_distribution(stats, config)
    plot_bbox_sizes(stats)
    print(f"Анализ сохранён в {OUTPUT}")


if __name__ == "__main__":
    main()
