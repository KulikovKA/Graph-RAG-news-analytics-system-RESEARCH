"""Подключение существующего пути scripts для прямого запуска."""

# Модуль OFAT добавляет общий scripts в sys.path.
import _entry  # noqa: F401


def run(command):
    from calibration.interactions.runner import main

    return main(command)


def report():
    from calibration.interactions.runner import report_main

    return report_main()


def publish():
    from calibration.interactions.publication import main

    return main()
