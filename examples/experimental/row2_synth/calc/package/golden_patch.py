"""Calc package script: ``apply(env)`` produces the reference end state (lookup formulas, save, any PDF)."""

from pathlib import Path

from examples.experimental.row2_synth.calc import task

_PKG = Path(__file__).parent


def apply(env):
    task.golden(env, _PKG)
