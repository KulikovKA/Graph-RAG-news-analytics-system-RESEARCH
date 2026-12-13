"""Подключение локального scripts для команд COMP-RET-007."""

import _entry  # noqa: F401


def run(experiment):
    from calibration.translation_study.runner import main

    return main(experiment)


def release(command):
    from calibration.translation_study.release import main

    return main(command)
