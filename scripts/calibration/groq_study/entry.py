"""Прямые точки входа EXP-18."""

import _entry  # noqa: F401


def run():
    from calibration.groq_study.runner import main
    return main()


def release(command):
    from calibration.groq_study.release import main
    return main(command)
