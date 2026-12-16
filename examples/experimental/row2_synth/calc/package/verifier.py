"""Calc package script: ``capture`` reads the saved workbook (and PDF); ``grade`` scores those facts alone."""

from pathlib import Path

from examples.experimental.row2_synth.calc import task

_PKG = Path(__file__).parent


def capture(env, archive_dir):
    return task.capture(env, _PKG, archive_dir)


def grade(facts):
    return task.grade(facts, _PKG)
