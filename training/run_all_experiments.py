"""Последовательный запуск всех экспериментов."""

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def main():
    from models.configs import EXPERIMENTS

    log_dir = ROOT / "results" / "experiments"
    log_dir.mkdir(parents=True, exist_ok=True)
    run_log = []

    for exp in EXPERIMENTS:
        print(f"\n{'='*60}\nЗапуск: {exp.name}\n{'='*60}")
        start = datetime.now()
        cmd = [sys.executable, str(ROOT / "training" / "train_experiment.py"), "--name", exp.name]
        result = subprocess.run(cmd, cwd=str(ROOT))
        entry = {
            "name": exp.name,
            "started": start.isoformat(),
            "finished": datetime.now().isoformat(),
            "returncode": result.returncode,
            "config": exp.to_dict(),
        }
        run_log.append(entry)
        with open(log_dir / "run_log.json", "w", encoding="utf-8") as f:
            json.dump(run_log, f, ensure_ascii=False, indent=2)

        if result.returncode != 0:
            print(f"ОШИБКА в {exp.name}, код {result.returncode}")

    print("\nВсе эксперименты завершены. Лог:", log_dir / "run_log.json")


if __name__ == "__main__":
    main()
