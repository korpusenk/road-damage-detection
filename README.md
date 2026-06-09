![Демонстрация детекции](results/plots/demo_inference.jpg)

*Рисунок 1 — Пример работы RT-DETR-L на кадре с дороги*

**Датасет:** [Road Damage Dataset](https://www.kaggle.com/datasets/lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes) (Kaggle)

# Детекция дефектов дорожного покрытия

Детекция дефектов асфальта по трём классам: `crack` (трещина), `pothole` (выбоина), `manhole` (люк).

Сравнительный бенчмарк **5 архитектур × 2 эксперимента**: YOLO26s, YOLO26m, YOLOv10m, RT-DETR-L, Faster R-CNN ResNet50-FPN.

---

## Ключевые особенности

- Веса `.pt` не в Git — хранятся локально в `results/experiments/` после обучения.
- Параметры `conf`, `iou`, `imgsz` и пути к весам — в `configs/inference_config.py`.
- CLI `main.py`: изображение, видео, веб-камера; на боксах подписи классов (`crack`, `pothole`, `manhole`).

---

## Развёртывание (Python 3.10+)

```bash
git clone <url>
cd проект
python -m venv .venv
```

**Windows:** `.\.venv\Scripts\Activate.ps1`  
**Linux / macOS:** `source .venv/bin/activate`

```bash
pip install -r requirements.txt
```

Датасет в `datasets/` (YOLO):

```bash
kaggle datasets download -d lorenzoarcioni/road-damage-dataset-potholes-cracks-and-manholes -p datasets --unzip
```

| split | images |
|-------|--------|
| train | 1722   |
| valid | 287    |

---

## CLI

```bash
python main.py
python main.py --model yolo26s
python main.py --source path/to/video.mp4
python main.py --source 0
python main.py --help
```

- `-m`, `--model` — `yolo26s`, `yolo26m`, `yolov10m`, `rtdetr`, `rcnn`
- `-s`, `--source` — файл или индекс камеры (`0`)
- `-o`, `--output` — сохранить результат (без окна)

По умолчанию: RT-DETR + первый доступный кадр из `datasets/` или `test/videos/sample.mp4`.

---

## Результаты моделей

| Модель | mAP@50 | mAP@50-95 | Precision | Recall |
|--------|--------|-----------|-----------|--------|
| **RT-DETR-L** | **0.504** | **0.252** | 0.521 | 0.523 |
| YOLO26m | 0.475 | 0.224 | 0.487 | 0.520 |
| YOLO26s | 0.467 | 0.223 | 0.506 | 0.498 |
| YOLOv10m | 0.455 | 0.208 | 0.529 | 0.476 |
| Faster R-CNN | 0.310 | 0.128 | 0.146 | 0.550 |

Метрики и графики: `results/summary/results_table.csv`, `results/plots/`.

По mAP@50-95 лучший результат — **RT-DETR-L**; для быстрого инференса — **YOLO26m**.

---

## Обучение

```bash
python training/train_experiment.py --name rtdetr_l_exp1
python training/run_all_experiments.py
python finalize.py
```

---

## Структура репозитория

```
├── configs/
│   └── inference_config.py   # conf, iou, пути к весам
├── data/
│   └── data.yaml             # классы и пути к датасету
├── models/                   # конфиги экспериментов
├── training/
├── evaluation/
├── results/
│   ├── experiments/          # веса (локально)
│   ├── summary/
│   └── plots/
├── test/videos/              # demo-видео
├── main.py
├── finalize.py
└── requirements.txt
```
