"""Собрать метрики и перерисовать графики после обучения."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

for script in ["evaluation/collect_results.py", "evaluation/plot_results.py"]:
    subprocess.check_call([sys.executable, str(ROOT / script)], cwd=str(ROOT))

print("Готово: results/summary/ и results/plots/")
