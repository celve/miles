"""Calc package script: ``setup(env)`` opens this package's workbook in the desktop's Calc."""

from pathlib import Path

from examples.experimental.row2_synth.calc import task

_PKG = Path(__file__).parent


def setup(env):
    task.setup(env, _PKG)
