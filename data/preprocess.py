"""Проверка и нормализация разметки."""

import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ROOT / "datasets"
CLEAN = ROOT / "datasets_clean"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def validate_label_line(line: str, nc: int = 3) -> bool:
    parts = line.strip().split()
    if len(parts) != 5:
        return False
    cls_id = int(parts[0])
    if cls_id < 0 or cls_id >= nc:
        return False
    coords = [float(p) for p in parts[1:]]
    return all(0 <= c <= 1 for c in coords) and coords[2] > 0 and coords[3] > 0


def clean_split(split: str, nc: int = 3) -> dict:
    src_img = DATASETS / split / "images"
    src_lbl = DATASETS / split / "labels"
    dst_img = CLEAN / split / "images"
    dst_lbl = CLEAN / split / "labels"
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    removed = {"no_label": 0, "bad_label": 0, "no_image": 0, "kept": 0}

    for lbl_path in src_lbl.glob("*.txt"):
        stem = lbl_path.stem
        img_path = None
        for ext in IMG_EXTS:
            candidate = src_img / f"{stem}{ext}"
            if candidate.exists():
                img_path = candidate
                break
        if img_path is None:
            removed["no_image"] += 1
            continue

        with open(lbl_path, encoding="utf-8") as f:
            lines = [ln for ln in f if ln.strip()]

        if not lines:
            removed["no_label"] += 1
            continue

        valid_lines = [ln for ln in lines if validate_label_line(ln, nc)]
        if not valid_lines:
            removed["bad_label"] += 1
            continue

        # Нормализация: перезапись с единым форматом
        with open(dst_lbl / lbl_path.name, "w", encoding="utf-8") as f:
            for ln in valid_lines:
                parts = ln.strip().split()
                f.write(
                    f"{int(parts[0])} {float(parts[1]):.6f} "
                    f"{float(parts[2]):.6f} {float(parts[3]):.6f} {float(parts[4]):.6f}\n"
                )

        # Копирование изображения (без изменения пикселей — аугментация при обучении)
        shutil.copy2(img_path, dst_img / img_path.name)
        removed["kept"] += 1

    return removed


def main():
    stats = {}
    for split in ["train", "valid"]:
        if (DATASETS / split).exists():
            stats[split] = clean_split(split)

    # Обновляем symlink-путь: используем очищенный датасет если он создан
    print("Предобработка завершена:", stats)
    print(f"Очищенный датасет: {CLEAN}")


if __name__ == "__main__":
    main()
