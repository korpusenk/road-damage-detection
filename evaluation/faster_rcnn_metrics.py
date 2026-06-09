"""Подсчёт mAP / Precision / Recall для обученного Faster R-CNN."""

import json
from pathlib import Path

import torch
import torchvision
from torch.utils.data import DataLoader
from torchmetrics.detection import MeanAveragePrecision
from tqdm import tqdm

from models.faster_rcnn import YoloDetectionDataset, collate_fn


def _load_model(weights_path: Path, device: str):
    num_classes = 4
    base = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=base)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()
    return model


def evaluate(exp_dir: Path, data_root: Path, imgsz: int, device: str = "cuda", conf: float = 0.25):
    weights = exp_dir / "last.pt"
    if not weights.exists():
        return None

    cache = exp_dir / "metrics.json"
    if cache.exists() and cache.stat().st_mtime >= weights.stat().st_mtime:
        with open(cache, encoding="utf-8") as f:
            return json.load(f)

    model = _load_model(weights, device)
    loader = DataLoader(
        YoloDetectionDataset(data_root, "valid", imgsz),
        batch_size=4,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    metric = MeanAveragePrecision(box_format="xyxy", iou_type="bbox")
    tp, fp, fn = 0, 0, 0
    iou_thr = 0.5

    with torch.no_grad():
        for images, targets in tqdm(loader, desc=f"eval {exp_dir.name}", leave=False):
            images = [img.to(device) for img in images]
            outputs = model(images)

            preds, targs = [], []
            for out, tgt in zip(outputs, targets):
                mask = out["scores"] >= conf
                pred_boxes = out["boxes"][mask].cpu()
                pred_labels = (out["labels"][mask] - 1).cpu()
                pred_scores = out["scores"][mask].cpu()

                gt_boxes = tgt["boxes"]
                gt_labels = (tgt["labels"] - 1).cpu()

                preds.append(
                    {"boxes": pred_boxes, "scores": pred_scores, "labels": pred_labels}
                )
                targs.append({"boxes": gt_boxes, "labels": gt_labels})

                matched_gt = set()
                order = torch.argsort(pred_scores, descending=True)
                for i in order:
                    pb, pl = pred_boxes[i], int(pred_labels[i])
                    found = False
                    for j in range(len(gt_boxes)):
                        if j in matched_gt or int(gt_labels[j]) != pl:
                            continue
                        iou = _box_iou(pb, gt_boxes[j])
                        if iou >= iou_thr:
                            tp += 1
                            matched_gt.add(j)
                            found = True
                            break
                    if not found:
                        fp += 1
                fn += len(gt_boxes) - len(matched_gt)

            metric.update(preds, targs)

    scores = metric.compute()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    result = {
        "precision": float(precision),
        "recall": float(recall),
        "mAP50": float(scores["map_50"]),
        "mAP50_95": float(scores["map"]),
    }

    with open(cache, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    return result


def _box_iou(a, b):
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return float(inter / (area_a + area_b - inter))
