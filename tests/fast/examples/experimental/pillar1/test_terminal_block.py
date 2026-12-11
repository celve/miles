import subprocess
import time

import pytest
from examples.experimental.pillar1.terminal_block import BLOCK_SCRIPT, typed_code

_VRML = (
    '#VRML_SIM R2023b utf8\nWorldInfo {\n  gravity 0 0 0\n}\nViewpoint {\n  position 0 0 5\n}\nRobot {\n  name "cubesat"\n}\n'
    * 2
)
_SUMO = '<additional>\n  <parkingArea id="pa_1" lane="E_0_0" startPos="10" endPos="40"/>\n' * 4 + "</additional>\n"
_REPORT = (
    "Freeform Fin Integration Report\n=====\nFin Type: Freeform (3 fins)\nThickness: 3.0 mm\nApogee: 233 m\nStability: 3.97 cal\n"
    * 2
)
_GMAT = "%General Mission Analysis Tool(GMAT) Script\nCreate Spacecraft Sat;\nSat.SMA = 7000;\nCreate Propagator Prop;\nBeginMissionSequence;\nPropagate Prop(Sat) {Sat.ElapsedDays = 1};\n"
_COURSE_FORM = (
    "Create a new course\nCourse name: Introduction to Cell Biology\nShort name: BIO101\n"
    "Summary: This course covers cellular structures and their functions in living organisms.\nVisibility: Show"
)
_BEGIN_REPORT = (
    "Begin Analysis\nStudy: Myoglobin solvent-accessible surface area\nMethod: Values were measured in the application.\n"
    "Result: The selected region has an accessible surface area of 120 square angstroms.\n"
    "Conclusion: The measured area agrees with the displayed structure."
)
_BEGIN_BLOCKS = "Begin Tank\n   Name: PropTank\n   InitialMass: 400.0\n   Isp: 285.0\nEnd Tank\n" * 3
_JSON = (
    '{\n  "sma_angle_degrees": 28.4,\n  "aortomesenteric_distance_mm": 11.2,\n  "notes": "measured in the axial view"\n}\n'
    * 2
)


# LIN-2761's cases (celve/miles #76, #88), then the Script-Fu and Python-Fu consoles its detect.py caught.
@pytest.mark.parametrize(
    ("typed", "gated"),
    [
        ("cat > /tmp/out.csv << EOF", True),
        ("import bpy", True),
        ("python import os; os.makedirs('/home/ga/PyMOL_Data/images')", True),
        ('Print #f, "import os, json, csv"', True),
        ("import os # load filesystem support", True),
        ('exec("import os # comment")', True),
        ("from .helpers import value", True),
        ("import os, \\\n    sys", True),
        ("cd /home/ga && ls -l", True),
        ("  echo indented", True),
        ("\n  ls -l /home/ga", True),
        (_GMAT, True),
        (_BEGIN_BLOCKS, True),
        (".shell python3 /tmp/fk.py", True),
        ("!mkdir -p /home/ga/exports", True),
        ("Sub Run()\n  Shell \"bash -c 'ls'\"\nEnd Sub", True),
        (_VRML, True),
        (_SUMO, True),
        ('Fog {\n  fogType "EXPONENTIAL"\n  visibilityRange 50.0\n}', True),
        ("  ContactProperties { coulombFriction 0.4 }", True),
        ("(gimp-image-flip (car (gimp-image-list)) ORIENT-HORIZONTAL)", True),
        ("(let* ((image (car (gimp-image-list)))) (gimp-displays-flush))", True),
        ("(define (flip img) (gimp-image-flip img 0))", True),
        ("(script-fu-drop-shadow 1 2 8 8 15 '(0 0 0) 80 TRUE)", True),
        ("(plug-in-gauss RUN-NONINTERACTIVE img layer 5 5 0)", True),
        ("pdb.gimp_image_flip(img, ORIENTATION_HORIZONTAL)", True),
        ("Gimp.get_images()[0].flip(Gimp.OrientationType.HORIZONTAL)", True),
        ("Quarterly report", False),
        ("=SUM(A1:A9)", False),
        ("Introduction to Cells - an overview of cell biology", False),
        ("An echo of the old design", False),
        ("Rerun ANALYZE after a large\n   import of new tracks or invoices", False),
        (_REPORT, False),
        (_JSON, False),
        (_COURSE_FORM, False),
        (_BEGIN_REPORT, False),
        ("Results {see below}", False),
        ("Total {count} items", False),
        ("Results {see [appendix]}", False),
        ("Results {see 2nd paragraph}", False),
        ("Report {status TRUE positive}", False),
        ('{"notes": "Current Results {count 2} were measured"}', False),
        ("SELECT 'Current Results {count 2}' AS notes;", False),
        ("Flip the image (gimp is open)", False),
        ("The pdb file is attached", False),
    ],
)
def test_typed_shell_or_code_is_recognised(typed, gated):
    assert typed_code(typed) is gated


def test_a_malformed_typed_node_is_rejected_without_backtracking():
    start = time.perf_counter()
    assert not typed_code("WorldInfo { gravity " + "111 " * 14 + "oops }")
    assert time.perf_counter() - start < 1.0


def test_the_block_takes_xfce_terminals_and_its_run_dialog_but_leaves_vs_code():
    assert subprocess.run(["bash", "-n", "-c", BLOCK_SCRIPT]).returncode == 0
    names = set(BLOCK_SCRIPT.split('NAMES="')[1].split('"')[0].split())
    assert {"xfce4-terminal", "xterm", "x-terminal-emulator", "gnome-terminal", "xfce4-appfinder", "xfrun4"} <= names
    assert "code" not in names
