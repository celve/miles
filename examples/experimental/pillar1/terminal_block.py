"""LIN-2761's terminal block and typed-code gate (celve/miles #76 and #88 on ``LIN-1985/investigate-existing-recipes-for``),
ported to Pillar 1's desktop templates.

A policy that may use a terminal learns the terminal rather than the GUI (LIN-2752: 143 of 144 passes of a trained
Qwen3.8-27B came from shell work). ``BLOCK_SCRIPT`` runs as root after the task's reset; what it cannot take away, a
console inside an app, is what ``typed_code`` is for: an episode that typed shell or code text scores 0.

The templates run XFCE, not LIN-2761's GNOME, so the block also takes XFCE's run dialog. VS Code stays: 156 held-out
``vscode`` records launch it, so its integrated terminal is left to the gate.
"""

import re

# Terminal emulators and run dialogs become root-only, their launchers go, and any already running is killed.
BLOCK_SCRIPT = r"""
set -u
U=$1
NAMES="gnome-terminal gnome-terminal.real gnome-terminal.wrapper gnome-terminal-server x-terminal-emulator xterm uxterm
  lxterm koi8rxterm xfce4-terminal xfce4-terminal.wrapper lxterminal terminator tilix konsole kgx gnome-console
  mate-terminal urxvt rxvt alacritty kitty sakura guake tilda xdg-terminal-exec xfce4-appfinder xfrun4"
blocked=""
for name in $NAMES; do
  for p in $(which -a "$name" 2>/dev/null) /usr/bin/$name /usr/local/bin/$name /usr/libexec/$name /usr/lib/gnome-terminal/$name; do
    if [ -f "$p" ] && [ "$(stat -L -c %a "$p")" != 700 ]; then chown root:root "$(readlink -f "$p")"; chmod 0700 "$p"; blocked="$blocked $p"; fi
  done
done
for f in /usr/share/applications/*erminal*.desktop /usr/share/applications/*xterm*.desktop \
    /usr/share/applications/xfce4-run.desktop /usr/share/applications/xfce4-appfinder.desktop \
    /usr/share/applications/org.gnome.Console.desktop /home/$U/.local/share/applications/*erminal*.desktop; do
  [ -e "$f" ] && mv "$f" "$f.blocked"
done
for name in $NAMES; do pkill -x "$(printf %.15s "$name")"; done
sleep 1
for name in xterm xfce4-terminal gnome-terminal x-terminal-emulator xfce4-appfinder xfrun4; do
  runuser -u $U -- sh -c "p=\$(command -v $name) && test -x \"\$p\"" && echo "STILL-RUNNABLE $name"
done
# envd never reaps, so a killed terminal can linger as a zombie, which is no terminal.
ps -eo stat=,comm= | awk '$1 !~ /^Z/ && ($2 == "xfce4-terminal" || $2 == "xterm" || $2 == "gnome-terminal-")' \
  | grep -q . && echo "STILL-RUNNING a terminal"
echo "blocked:$blocked"
"""

# LIN-2752's detectors for a shell command or a line of code in typed text. Command words count only in command
# position, since "Introduction to Cells - ..." is prose; DBeaver's ".shell"/"!cmd" and Basic macros are shells too.
_SHELL = re.compile(
    r"(cat > |cat <<|blender -b|ogr2ogr|find / |cd /home|<< .EOF|\.shell |bash -c|\bShell\s*\(?\x22|^\s*Sub \w+\s*\("
    r"|^!\w|(?:^|\s)(?:python3|mkdir|sudo) |(?:^[ \t]*|[;&|(]\s*)(?:ls -|echo |find |ls |cd |sed |grep |cp |mv |chmod |head |pip |cat ))",
    re.M,
)
# A Python import statement, also after PyMOL's "python " or inside a quoted script line; the bare word is
# prose ("a large import of new tracks" in a DBeaver report). The last alternatives are GIMP's Script-Fu and
# Python-Fu consoles, which #76 and #88 missed and LIN-2761's detect.py caught.
_MODULE = r"[A-Za-z_][\w.]*"
_NAMES = r"\w+(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*\w+(?:[ \t]+as[ \t]+\w+)?)*"
_CODE = re.compile(
    rf"(?:^|[;\x22'])[ \t]*(?:python[ \t]+)?"
    rf"(?:import[ \t]+{_MODULE}(?:[ \t]+as[ \t]+\w+)?(?:[ \t]*,[ \t]*{_MODULE}(?:[ \t]+as[ \t]+\w+)?)*"
    rf"|from[ \t]+(?:\.+(?:{_MODULE})?|{_MODULE})[ \t]+import[ \t]+(?:\*|\(.*|{_NAMES}))[ \t]*(?:$|[;#,\x22'\\])"
    r"|print\(|slicer\.|bpy\.|\bdef |\w+ = \w+\.\w+\("
    r"|\(gimp-|\(script-fu|\(plug-in-|\(let\*? |\(define |\bpdb\.|\bGimp\.",
    re.M,
)
# An app's own file typed out whole (draw.io/SUMO/VLC XML, Webots VRML, a GMAT script) skips its GUI like `cat > file`.
_APP_FILE = re.compile(
    r"#VRML|#!WRML|<\?xml|^\s*<\w+[\s>/]|^\s*\w+\s*\{\s*$|\bGMATScript\b|\bBEGINScript\b|\bBeginMissionSequence\b"
    r"|\bPropagate\s+\w+\(|\.(?:SMA|ECC|Epoch|DateFormat)\s*=|^\s*Begin\s+([A-Z]\w*)\s*$[\s\S]*?^\s*End\s+\1\s*$"
    r"|^\s*Create\s+(?:Spacecraft|Propagator|ForceModel|ImpulsiveBurn|FiniteBurn|ReportFile|XYPlot|OrbitView|GroundTrackPlot"
    r"|Variable|Array|String|CoordinateSystem|GroundStation|DifferentialCorrector|Formation|Thruster|ChemicalTank|FuelTank"
    r"|EphemerisFile|Barycenter|LibrationPoint|Optimizer)\b",
    re.M,
)

# One Webots node typed whole ("Fog { fogType ... }") is under the length bar below, so it counts alone when it
# names a Webots node type and its body is nothing but field-value pairs.
_VRML_NODES = (
    "Accelerometer|Altimeter|Appearance|Background|BallJoint|BallJointParameters|Billboard|Box|Brake|Camera|Capsule"
    "|Charger|Color|Compass|Cone|Connector|ContactProperties|Coordinate|Cylinder|Damping|DirectionalLight|Display"
    "|DistanceSensor|ElevationGrid|Emitter|Focus|Fog|GPS|Group|Gyro|HingeJoint|HingeJointParameters|ImageTexture"
    "|IndexedFaceSet|IndexedLineSet|InertialUnit|JointParameters|LED|Lens|LensFlare|Lidar|LightSensor|LinearMotor"
    "|Material|Mesh|Muscle|Normal|PBRAppearance|Pen|Physics|Plane|PointLight|PointSet|Pose|PositionSensor|Propeller"
    "|Radar|RangeFinder|Receiver|Recognition|Robot|RotationalMotor|Shape|SliderJoint|Slot|Solid|Speaker|Sphere"
    "|SpotLight|TextureCoordinate|TextureTransform|TouchSensor|Track|TrackWheel|Transform|Viewpoint|WorldInfo|Zoom"
)
_VRML_NUM = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_VRML_VALUE = rf"(?:{_VRML_NUM}(?:[ \t]+{_VRML_NUM})*|\x22[^\x22\n]*\x22|TRUE|FALSE|NULL|\[[\s\d.eE+,-]*\])(?=[\s}}])"
_VRML_NODE = re.compile(
    rf"(?<![\w.])(?:DEF\s+\w+\s+)?(?:{_VRML_NODES})\s*\{{" rf"(?:\s*[a-z][A-Za-z0-9]*\s+{_VRML_VALUE})+\s*\}}"
)


def typed_code(text: str) -> bool:
    if _SHELL.search(text) or _CODE.search(text) or _VRML_NODE.search(text):
        return True
    return len(text) > 150 and text.count("\n") >= 4 and bool(_APP_FILE.search(text))
