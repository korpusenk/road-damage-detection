"""Road damage detection: crack, pothole, manhole."""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import torch
import torchvision
from torchvision.transforms import functional as F
from ultralytics import RTDETR, YOLO

from configs.inference_config import (
    CLASS_COLORS,
    CLASS_NAMES,
    CLASS_ORDER,
    RCNN_CLASS_NAMES,
    ModelInferenceConfig,
)

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def resolve_default_source() -> str:
    demo = ROOT / "test" / "videos" / "sample.mp4"
    if demo.exists():
        return str(demo)
    for split in ("valid", "train"):
        img_dir = ROOT / "datasets" / split / "images"
        if img_dir.exists():
            for ext in IMAGE_EXT:
                files = sorted(img_dir.glob(f"*{ext}"))
                if files:
                    return str(files[0])
    return str(demo)


def load_model(model_key: str, device: torch.device):
    cfg = ModelInferenceConfig.get(model_key)
    weights = ROOT / cfg["path"]
    if not weights.exists():
        raise FileNotFoundError(
            f"Weights not found: {weights}\n"
            f"Train first: python training/train_experiment.py --name {cfg['experiment']}"
        )

    print(f"[INFO] Model: {model_key} | weights: {weights.name}")

    if cfg["type"] == "yolo":
        model = YOLO(str(weights))
    elif cfg["type"] == "rtdetr":
        model = RTDETR(str(weights))
    else:
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=None)
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
            in_features, 4
        )
        model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
        model.to(device)
        model.eval()

    return model, cfg


def _clip_box(x1, y1, x2, y2, w, h):
    return max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)


def draw_label(frame, x1, y1, x2, y2, name: str, score: float):
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = _clip_box(x1, y1, x2, y2, w, h)
    if x2 <= x1 or y2 <= y1:
        return
    color = CLASS_COLORS.get(name, (0, 255, 0))
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    text = f"{name} {score:.2f}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    ty = max(y1 - 6, th + 4)
    cv2.rectangle(frame, (x1, ty - th - 4), (x1 + tw + 4, ty + 2), color, -1)
    cv2.putText(frame, text, (x1 + 2, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def draw_hud(frame, counts: dict, model_key: str, fps: float | None = None):
    y = 28
    cv2.putText(frame, f"Detections ({model_key}):", (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    y += 26
    for name in CLASS_ORDER:
        count = counts.get(name, 0)
        cv2.putText(
            frame, f"  {name}: {count}", (12, y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, CLASS_COLORS[name], 1,
        )
        y += 22
    if fps is not None:
        cv2.putText(frame, f"FPS: {fps:.1f}", (12, frame.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)


def infer_rcnn(model, frame, cfg, device):
    h, w = frame.shape[:2]
    imgsz = cfg["imgsz"]
    tensor = F.to_tensor(cv2.resize(frame, (imgsz, imgsz))).to(device)
    counts = {}

    with torch.no_grad():
        pred = model([tensor])[0]

    sx, sy = w / imgsz, h / imgsz
    for box, label, score in zip(pred["boxes"], pred["labels"], pred["scores"]):
        score = float(score)
        if score < cfg["conf"]:
            continue
        name = RCNN_CLASS_NAMES.get(int(label), f"id:{int(label)}")
        counts[name] = counts.get(name, 0) + 1
        x1, y1, x2, y2 = (box.cpu().numpy() * [sx, sy, sx, sy]).astype(int)
        draw_label(frame, x1, y1, x2, y2, name, score)
    return frame, counts


def infer_ultralytics(model, frame, cfg):
    results = model.predict(frame, conf=cfg["conf"], iou=cfg["iou"], imgsz=cfg["imgsz"], verbose=False)
    annotated = frame.copy()
    counts = {}
    boxes = results[0].boxes
    if boxes is not None and len(boxes):
        for box in boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            name = CLASS_NAMES.get(cls_id, f"id:{cls_id}")
            counts[name] = counts.get(name, 0) + 1
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            draw_label(annotated, x1, y1, x2, y2, name, score)
    return annotated, counts


def infer_frame(model, cfg, frame, device):
    if cfg["type"] == "rcnn":
        return infer_rcnn(model, frame.copy(), cfg, device)
    return infer_ultralytics(model, frame, cfg)


def run_stream(model_key: str, source, output: str = "", show: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(model_key, device)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError(f"Cannot open source: {source}")

    writer = None
    if output:
        out_dir = os.path.dirname(output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_out = cap.get(cv2.CAP_PROP_FPS) or 25
        writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (w, h))

    window = f"Road Damage — {model_key}"
    if show:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.time()
        annotated, counts = infer_frame(model, cfg, frame, device)
        draw_hud(annotated, counts, model_key, fps=1.0 / max(time.time() - t0, 1e-6))
        if writer:
            writer.write(annotated)
        if show:
            cv2.imshow(window, annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"[INFO] Saved: {output}")
    if show:
        cv2.destroyAllWindows()


def run_image(model_key: str, source: str, output: str = "", show: bool = True):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_model(model_key, device)

    frame = cv2.imread(source)
    if frame is None:
        raise ValueError(f"Cannot read image: {source}")

    t0 = time.time()
    annotated, counts = infer_frame(model, cfg, frame, device)
    draw_hud(annotated, counts, model_key, fps=1.0 / max(time.time() - t0, 1e-6))

    if output:
        out_dir = os.path.dirname(output)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        cv2.imwrite(output, annotated)
        print(f"[INFO] Saved: {output}")
        if not show:
            return

    if show:
        window = f"Road Damage — {model_key}"
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.imshow(window, annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def main():
    models = list(ModelInferenceConfig.CONFIGS.keys())
    parser = argparse.ArgumentParser(
        description="Road damage detection: crack, pothole, manhole.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("-m", "--model", default="rtdetr", choices=models)
    parser.add_argument("-s", "--source", default=None, help="Image/video path or camera index (0)")
    parser.add_argument("-o", "--output", default="", help="Save annotated image/video")
    parser.add_argument("--no-show", action="store_true", help="Do not open preview window")
    args = parser.parse_args()

    raw_source = args.source if args.source is not None else resolve_default_source()
    source = int(raw_source) if str(raw_source).isdigit() else raw_source

    if isinstance(source, str) and not os.path.exists(source):
        print(f"[ERROR] File not found: {source}")
        print("[HINT] Add test/videos/sample.mp4 or pass --source path/to/file")
        sys.exit(1)

    show = not args.no_show and not args.output
    ext = Path(source).suffix.lower() if isinstance(source, str) else ""
    try:
        if isinstance(source, int) or ext in VIDEO_EXT:
            run_stream(args.model, source, args.output, show=show)
        elif ext in IMAGE_EXT:
            run_image(args.model, source, args.output, show=show)
        else:
            print(f"[ERROR] Unsupported format: {ext or source}")
            sys.exit(1)
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
