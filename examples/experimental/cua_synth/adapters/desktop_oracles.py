"""Hand-written oracles and negative probes for the upstream desktop tasks the live gate re-admits.

ScaleCUA tasks ship no solution, and HybridCUA ships none for its RL bundles; these were written for LIN-3778.
Keys are ScaleCUA task file stems and HybridCUA bundle ids. Every probe leaves a plausibly-wrong state the
task's own verifier must score exactly 0; HybridCUA's rewards give partial credit, so their probes miss
every scored component rather than half of them. Five HybridCUA oracles and five ScaleCUA ones are
LIN-3678's and LIN-3736's hand solutions, which scored 1.0 on these templates there.
"""

_CDP_TAB = (
    'python3 -c "import json, urllib.request as u; t = json.load(u.urlopen(u.Request('
    "'http://localhost:1337/json/new?{url}', method='PUT'))); u.urlopen('http://localhost:1337/json/activate/' + t['id'])\""
    " && sleep 10"
)
_SUDO = "printf 'password\\n' | sudo -S -p '' sh -c {cmd}"
_XCU = """python3 - <<'PY'
import os, re
p = os.path.expanduser('~/.config/libreoffice/4/user/registrymodifications.xcu')
item = ('<item oor:path="/org.openoffice.Office.Common/Save/Document"><prop oor:name="AutoSaveTimeIntervall" '
        'oor:op="fuse"><value>{minutes}</value></prop></item>')
text = open(p).read()
text = re.sub(r'<item oor:path="/org.openoffice.Office.Common/Save/Document"><prop oor:name="AutoSaveTimeIntervall".*?</item>', '', text)
open(p, 'w').write(text.replace('</oor:items>', item + '\\n</oor:items>'))
PY"""
_VLCRC = """f=/home/user/.config/vlc/vlcrc; pkill -u user -x vlc; sleep 3; mkdir -p "$(dirname $f)"; touch $f
for kv in {pairs}; do k=${{kv%%=*}}; if grep -qE "^#?$k=" $f; then sed -i -E "s/^#?$k=.*/$kv/" $f; else echo "$kv" >> $f; fi; done"""
_CHROME_PREF = """pkill -x chrome; sleep 3; python3 - <<'PY'
import json, os
p = os.path.expanduser('~/.config/google-chrome/Default/Preferences')
d = json.load(open(p))
{edit}
json.dump(d, open(p, 'w'))
PY"""
_DOCX = """pkill -f soffice.bin; sleep 3; rm -f /home/user/.~lock.oct_ops_review.docx#; python3 - <<'PY'
import docx
src, dst = '/home/user/oct_ops_review.docx', {dst!r}
fixes = {{"Overall output held steady in August.": "Overall output held steady in September, a 3% gain on August.",
         "Owner: TBD": "Owner: Priya Raman (deadline 3 October 2026)"}}
d = docx.Document(src)
for p in d.paragraphs:
    if p.text in fixes:
        new = fixes[p.text]
        p.runs[0].text = new
        for r in p.runs[1:]:
            r.text = ''
d.save(dst)
PY"""
_CALC_VAR = """pkill -f soffice.bin; sleep 3; rm -f /home/user/Desktop/.~lock.course_budget_fy26.xlsx#; python3 - <<'PY'
import openpyxl
p = '/home/user/Desktop/course_budget_fy26.xlsx'
wb = openpyxl.load_workbook(p)
ws = wb['Var']
for r in range(2, 6):
    ws.cell(row=r, column={col}).value = ws.cell(row=r, column=3).value - ws.cell(row=r, column=2).value
wb.save(p)
PY"""
_VSCODE = """mkdir -p ~/.config/Code/User; python3 - <<'PY'
import json, os
p = os.path.expanduser('~/.config/Code/User/settings.json')
try:
    d = json.load(open(p))
except (OSError, ValueError):
    d = {{}}
d.update({settings})
json.dump(d, open(p, 'w'), indent=2)
PY"""


def bash(source: str) -> dict:
    return {"lang": "bash", "source": source}


def probe(name: str, kind: str, source: str) -> dict:
    return {"name": name, "kind": kind, "script": bash(source)}


SCALECUA = {
    "13584542-872b-42d8-b299-866967b5c3ef_traj_verify_0": {
        "oracle": bash("gsettings set org.gnome.desktop.interface clock-format 12h"),
        "probes": [
            probe("seconds", "unrelated_write", "gsettings set org.gnome.desktop.interface clock-show-seconds true")
        ],
    },
    "a462a795-fdc7-4b23-b689-e8b6df786b78_traj_verify_3": {
        "oracle": bash("(whoami; hostname) > ~/sys_info.txt"),
        "probes": [probe("user-only", "partial", "whoami > ~/sys_info.txt")],
    },
    "42d25c08-fb87-4927-8b65-93631280a26f_traj_verify_4": {
        "oracle": bash("ls ~/Documents/Novels/'Pass Through'/*.txt | wc -l > ~/chapter_count.txt"),
        "probes": [probe("off-by-one", "wrong_value", "echo 6 > ~/chapter_count.txt")],
    },
    # Its VeriGen metric gives 0.5 to the jpg-only copy, so the strict-zero probe rule rejects the task.
    "23393935-50c7-4a86-aeea-2b78fd089c5c_traj_verify_5": {
        "oracle": bash(
            "mkdir -p ~/Desktop/cpjpg ~/Desktop/cppng && find ~/Desktop/photos -name '*.jpg' -exec cp {} ~/Desktop/cpjpg/ \\; "
            "&& find ~/Desktop/photos -name '*.png' -exec cp {} ~/Desktop/cppng/ \\;"
        ),
        "probes": [
            probe(
                "jpg-only",
                "partial",
                "mkdir -p ~/Desktop/cpjpg && find ~/Desktop/photos -name '*.jpg' -exec cp {} ~/Desktop/cpjpg/ \\;",
            )
        ],
    },
    "7b6c7e24-c58a-49fc-a5bb-d57b80e5b4c3_traj_verify_4": {
        "oracle": bash(_CHROME_PREF.format(edit="d['enable_do_not_track'] = True")),
        "probes": [
            probe("referrers", "wrong_entity", _CHROME_PREF.format(edit="d.setdefault('enable_referrers', False)"))
        ],
    },
    # VeriGen's get_active_url_from_accessTree never matches Chrome's frame names; LIN-3736's VM scores this oracle 0 too.
    "0d8b7de3-e8de-4d86-b9fd-dd2dce58a217_traj_verify_4": {
        "oracle": bash(_CDP_TAB.format(url="https://www.wikipedia.org/")),
        "probes": [probe("wikimedia", "wrong_entity", _CDP_TAB.format(url="https://www.wikimedia.org/"))],
    },
    "94d95f96-9699-4208-98ba-3c3119edf9c2_traj_verify_3": {
        "oracle": bash("gsettings set org.gnome.desktop.interface enable-animations false"),
        "probes": [
            probe("cursor-blink", "wrong_entity", "gsettings set org.gnome.desktop.interface cursor-blink false")
        ],
    },
    "b3d4a89c-53f2-4d6b-8b6a-541fb5d205fa_traj_verify_7": {
        "oracle": bash("gsettings set org.gnome.desktop.interface text-scaling-factor 1.25"),
        "probes": [probe("150", "wrong_value", "gsettings set org.gnome.desktop.interface text-scaling-factor 1.5")],
    },
    "4783cc41-c03c-4e1b-89b4-50658f642bd5_traj_verify_3": {
        "oracle": bash("mv ~/Desktop/dir3 ~/Desktop/dir1/"),
        "probes": [
            probe("inner-only", "wrong_entity", "mv ~/Desktop/dir3/dir4 ~/Desktop/dir1/"),
            probe("empty-copy", "partial", "mkdir ~/Desktop/dir1/dir3"),
        ],
    },
    "5ac2891a-eacd-4954-b339-98abba077adb_traj_verify_3": {
        "oracle": bash(_VLCRC.format(pairs="qt-minimal-view=1")),
        "probes": [probe("fs-controller", "wrong_entity", _VLCRC.format(pairs="qt-fs-controller=0"))],
    },
    "2cd43775-7085-45d8-89fa-9e35c0a915cf_traj_verify_3": {
        "oracle": bash("pkill -f soffice.bin; sleep 3; " + _XCU.format(minutes=1)),
        "probes": [probe("two-minutes", "wrong_value", "pkill -f soffice.bin; sleep 3; " + _XCU.format(minutes=2))],
    },
    "fbb548ca-c2a6-4601-9204-e39a2efc507b_traj_verify_4": {
        "oracle": bash(
            "mkdir -p ~/.config/GIMP/2.10 && echo '(icon-theme \"Symbolic\")' >> ~/.config/GIMP/2.10/gimprc"
        ),
        "probes": [
            probe(
                "color",
                "wrong_value",
                "mkdir -p ~/.config/GIMP/2.10 && echo '(icon-theme \"Color\")' >> ~/.config/GIMP/2.10/gimprc",
            )
        ],
    },
    "08c73485-7c6d-4681-999d-919f5c32dcfa_traj_verify_0": {
        "oracle": bash(
            "pkill -x thunderbird; sleep 3; echo 'user_pref(\"mail.server.default.applyIncomingFilters\", true);' "
            ">> ~/.thunderbird/t5q2a5hp.default-release/prefs.js"
        ),
        "probes": [
            probe(
                "false",
                "wrong_value",
                "pkill -x thunderbird; sleep 3; echo 'user_pref(\"mail.server.default.applyIncomingFilters\", false);' "
                ">> ~/.thunderbird/t5q2a5hp.default-release/prefs.js",
            )
        ],
    },
    "8ea73f6f-9689-42ad-8c60-195bbf06a7ba_traj_verify_0": {
        "oracle": bash(
            "python3 -c \"from PIL import Image; p = '/home/user/Desktop/low_resolution.jpeg'; "
            "Image.open(p).convert('RGB').resize((2560, 1702)).save(p, 'JPEG')\""
        ),
        "probes": [
            probe(
                "1700",
                "wrong_value",
                "python3 -c \"from PIL import Image; p = '/home/user/Desktop/low_resolution.jpeg'; "
                "Image.open(p).convert('RGB').resize((2560, 1700)).save(p, 'JPEG')\"",
            )
        ],
    },
}

HYBRIDCUA = {
    "02c9c9c9-9f63-4712-9fc8-672c38b8e6ce": {
        "oracle": bash(
            "python3 -c \"from PIL import Image; Image.open('/home/user/Desktop/desk.png').convert('RGB')"
            ".crop((0,0,1320,1000)).save('/home/user/Desktop/desk_crop.png')\""
        ),
        "probes": [
            probe(
                "wrong-name",
                "wrong_entity",
                "python3 -c \"from PIL import Image; Image.open('/home/user/Desktop/desk.png').convert('RGB')"
                ".crop((0,0,1320,1000)).save('/home/user/Desktop/desk_cropped.png')\"",
            )
        ],
    },
    "3c867901-ee3e-4414-a42b-1de5f2f95799": {
        "oracle": bash(_VLCRC.format(pairs="menu-language=de sub-language=de")),
        "probes": [probe("french", "wrong_value", _VLCRC.format(pairs="menu-language=fr sub-language=fr"))],
    },
    "4fc58eff-d996-4330-af85-eb44db09245c": {
        "oracle": bash(
            "cd /home/user/household_planning && chmod 754 budget_review.sh && chmod 644 pantry_frozen.txt "
            "pantry_dry.txt && chmod 750 notes"
        ),
        "probes": [
            probe("other-folder", "wrong_entity", "mkdir -p ~/Documents/planning && chmod 750 ~/Documents/planning")
        ],
    },
    "b65dcca7-63de-4e07-9a80-39823a339bd4": {
        "oracle": bash(
            "python3 - <<'PY'\nimport pymupdf, shutil\np = '/home/user/document.pdf'; d = pymupdf.open(p); m = d.metadata\n"
            "m['title'] = 'Invoice 2041 — Harbor Lane Project'; m['author'] = 'Alex Rivera'\n"
            "d.set_metadata(m); d.save('/tmp/fixed.pdf'); d.close(); shutil.move('/tmp/fixed.pdf', p)\nPY"
        ),
        "probes": [
            probe(
                "typos",
                "wrong_value",
                "python3 - <<'PY'\nimport pymupdf, shutil\np = '/home/user/document.pdf'; d = pymupdf.open(p); m = d.metadata\n"
                "m['title'] = 'Invoice 2014 — Harbor Lane Project'; m['author'] = 'Alex Rivers'\n"
                "d.set_metadata(m); d.save('/tmp/fixed.pdf'); d.close(); shutil.move('/tmp/fixed.pdf', p)\nPY",
            )
        ],
    },
    "e9a581e8-4d08-4654-ae97-ec3243f4a0a9": {
        "oracle": bash("sed -i 's/Grand Hall/Atrium Pavilion/g' /home/user/registration/badges.txt"),
        "probes": [
            probe(
                "copy-edited",
                "wrong_entity",
                "sed 's/Grand Hall/Atrium Pavilion/g' /home/user/registration/badges.txt > /home/user/registration/badges_new.txt",
            )
        ],
    },
    "29055fbb-cb8a-4434-b29f-d09891ab14d7": {
        "oracle": bash(_DOCX.format(dst="/home/user/oct_ops_review.docx")),
        "probes": [probe("save-as", "wrong_entity", _DOCX.format(dst="/home/user/oct_ops_review_fixed.docx"))],
    },
    "67ed88f2-682c-4d3d-8d1d-d6116d559e37": {
        "oracle": bash(
            _CHROME_PREF.format(edit="d.setdefault('webkit', {}).setdefault('webprefs', {})['zoom_level'] = 1")
        ),
        "probes": [
            probe(
                "125",
                "wrong_value",
                _CHROME_PREF.format(edit="d.setdefault('webkit', {}).setdefault('webprefs', {})['zoom_level'] = 2"),
            )
        ],
    },
    "57a6c8cc-7730-4bc9-bcbd-fb1c824b3a6d": {
        "oracle": bash(_SUDO.format(cmd="\"echo 'registrars:RegDesk2026!' | chpasswd && usermod -U registrars\"")),
        "probes": [
            probe(
                "still-locked",
                "partial",
                _SUDO.format(cmd="\"echo 'registrars:RegDesk2026!' | chpasswd && passwd -l registrars\""),
            )
        ],
    },
    "98e434c4-eaf1-4e77-aad7-c457cea067cc": {
        "oracle": bash("mkdir -p ~/shared/records && cp ~/Documents/transcripts.csv ~/shared/records/"),
        "probes": [
            probe(
                "typo-dir",
                "wrong_entity",
                "mkdir -p ~/shared/record && cp ~/Documents/transcripts.csv ~/shared/record/",
            )
        ],
    },
    "8a01718a-989a-4c55-9a10-f90093dd342d": {
        "oracle": bash(_VLCRC.format(pairs="network-caching=3000")),
        "probes": [probe("file-cache", "wrong_entity", _VLCRC.format(pairs="file-caching=3000"))],
    },
    "1af2262e-d3f9-4895-885b-e26e0dc65ba9": {
        "oracle": bash(
            _VSCODE.format(settings="{'editor.renderWhitespace': 'all', 'editor.matchBrackets': 'always'}")
        ),
        "probes": [
            probe(
                "near",
                "wrong_value",
                _VSCODE.format(settings="{'editor.renderWhitespace': 'boundary', 'editor.matchBrackets': 'near'}"),
            )
        ],
    },
    "704f3cf7-d155-493d-a631-32bec914fc35": {
        "oracle": bash(_CALC_VAR.format(col=4)),
        "probes": [probe("column-e", "wrong_entity", _CALC_VAR.format(col=5))],
    },
}
