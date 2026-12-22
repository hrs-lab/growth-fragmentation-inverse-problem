"""Run all numerical experiments in sequence."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "run_closed_form_checks.py",
    "run_table4_oracle_recovery.py",
    "run_table5_mellin_roundtrip.py",
]


def main() -> None:
    root = Path(__file__).resolve().parent
    for name in SCRIPTS:
        print(f"=== {name} ===")
        subprocess.run([sys.executable, str(root / name)], check=True)


if __name__ == "__main__":
    main()