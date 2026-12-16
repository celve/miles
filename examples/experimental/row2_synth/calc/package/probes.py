"""Calc package script: the no-op, the GUI demonstration, alternate valid completions and targeted mistakes."""

from pathlib import Path

from examples.experimental.row2_synth.calc import task

_PKG = Path(__file__).parent

ALTERNATES = task.alternates(_PKG)
MISTAKES = task.mistakes(_PKG)


def noop(env):
    task.noop(env, _PKG)


def demonstrate(env):
    task.demonstrate(env, _PKG)
