"""Faster R-CNN на YOLO-разметке."""

import json
import random
from pathlib import Path

import torch
import torch.optim as optim
import torchvision
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as F
from tqdm import tqdm


class YoloDetectionDataset(Dataset):
    def __init__(self, root: Path, split: str, imgsz: int):
        self.img_dir = root / split / "images"
        self.lbl_dir = root / split / "labels"
        self.imgsz = imgsz
        self.samples = sorted(self.img_dir.glob("*"))
        self.samples = [
            p for p in self.samples if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path = self.samples[idx]
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        boxes, labels = [], []
        if lbl_path.exists():
            with open(lbl_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) != 5:
                        continue
                    cls_id = int(parts[0]) + 1  # background = 0
                    xc, yc, bw, bh = map(float, parts[1:])
                    x1 = (xc - bw / 2) * w
                    y1 = (yc - bh / 2) * h
                    x2 = (xc + bw / 2) * w
                    y2 = (yc + bh / 2) * h
                    boxes.append([x1, y1, x2, y2])
                    labels.append(cls_id)

        target = {
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "labels": torch.tensor(labels, dtype=torch.int64),
            "image_id": torch.tensor([idx]),
        }

        image = F.resize(image, [self.imgsz, self.imgsz])
        scale_x = self.imgsz / w
        scale_y = self.imgsz / h
        if boxes:
            scaled_boxes, scaled_labels = [], []
            for b, lbl in zip(boxes, labels):
                x1 = max(0.0, b[0] * scale_x)
                y1 = max(0.0, b[1] * scale_y)
                x2 = min(float(self.imgsz), b[2] * scale_x)
                y2 = min(float(self.imgsz), b[3] * scale_y)
                if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                    scaled_boxes.append([x1, y1, x2, y2])
                    scaled_labels.append(lbl)
            if scaled_boxes:
                target["boxes"] = torch.tensor(scaled_boxes, dtype=torch.float32)
                target["labels"] = torch.tensor(scaled_labels, dtype=torch.int64)
            else:
                target["boxes"] = torch.zeros((0, 4), dtype=torch.float32)
                target["labels"] = torch.zeros((0,), dtype=torch.int64)

        image = F.to_tensor(image)
        return image, target


def collate_fn(batch):
    return tuple(zip(*batch))


def train_faster_rcnn(
    data_root: Path,
    output_dir: Path,
    epochs: int,
    batch: int,
    imgsz: int,
    lr: float,
    seed: int = 42,
    device: str = "cuda",
):
    random.seed(seed)
    torch.manual_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ds = YoloDetectionDataset(data_root, "train", imgsz)
    val_ds = YoloDetectionDataset(data_root, "valid", imgsz)

    train_loader = DataLoader(
        train_ds, batch_size=batch, shuffle=True, collate_fn=collate_fn, num_workers=0
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch, shuffle=False, collate_fn=collate_fn, num_workers=0
    )

    num_classes = 4  # 3 класса + background
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(weights=weights)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = torchvision.models.detection.faster_rcnn.FastRCNNPredictor(
        in_features, num_classes
    )
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(params, lr=lr)

    history = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for images, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} train"):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        history["train_loss"].append(epoch_loss / max(len(train_loader), 1))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in tqdm(val_loader, desc=f"Epoch {epoch+1}/{epochs} val"):
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                model.train()  # loss only in train mode
                loss_dict = model(images, targets)
                val_loss += sum(loss_dict.values()).item()
                model.eval()
        history["val_loss"].append(val_loss / max(len(val_loader), 1))

        torch.save(model.state_dict(), output_dir / "last.pt")

    with open(output_dir / "results.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    return output_dir
