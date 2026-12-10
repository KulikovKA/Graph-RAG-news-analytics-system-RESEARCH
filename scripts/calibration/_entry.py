"""Общий вход для запуска файлов из каталога calibration."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def run(command):
    from calibration.ofat_runner import main

    return main(command)


def report():
    from calibration.ofat_runner import DEFAULT_OUTPUT
    from calibration.ofat_report import build_summary

    cli = argparse.ArgumentParser(description="Собрать отчёт по завершённым экспериментам OFAT")
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = cli.parse_args()
    try:
        build_summary(args.output.resolve())
    except (OSError, ValueError) as error:
        print(f"COMP-RET-004 OFAT: {error}", file=sys.stderr)
        return 1
    return 0
