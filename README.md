![ROAD DAMAGE DETECTION](docs/hero.svg)

# Road Damage Detection

Computer vision project for detecting road-surface defects in images and video.

## Detected classes

- Crack
- Pothole
- Manhole

## Models

The repository contains experiments with YOLO, RT-DETR and Faster R-CNN ResNet50-FPN.

## Dataset

The project uses the Road Damage Dataset from Kaggle.

## Installation

Python 3.10+ is recommended. Install dependencies with:

```bash
pip install -r requirements.txt
```

## Inference

Run inference on the default demo source:

```bash
python main.py
```

Select a model or input source:

```bash
python main.py --model yolo26s
python main.py --source path/to/video.mp4
python main.py --source 0
```

## Evaluation

The repository contains comparison results for the evaluated models. See the project reports for metrics and experiment details.

## Repository structure

- `configs/` — inference configuration
- `training/` — training scripts
- `evaluation/` — evaluation utilities
- `models/` — model-related files
- `results/` — experiment outputs
- `test/` — test and demo assets

## Limitations

Datasets and trained weights are handled locally and are not included in the repository.
