#!/usr/bin/env python3
"""Leave Thunderbird one profile, the one it launches, with a Local Folders account, after the build's first run.

Setups find the profile by the first Path= in profiles.ini, while Thunderbird opens installs.ini's choice, so with two
they wrote mail into a profile Thunderbird never showed. They write it under Mail/Local Folders, which Thunderbird only
lists once an account points there, as it does in any profile that has had an account set up.
"""

import configparser
import pathlib
import shutil

LOCAL_FOLDERS = """\
user_pref("mail.account.account1.server", "server1");
user_pref("mail.accountmanager.accounts", "account1");
user_pref("mail.accountmanager.localfoldersserver", "server1");
user_pref("mail.server.server1.directory-rel", "[ProfD]Mail/Local Folders");
user_pref("mail.server.server1.hostname", "Local Folders");
user_pref("mail.server.server1.name", "Local Folders");
user_pref("mail.server.server1.type", "none");
user_pref("mail.server.server1.userName", "nobody");
"""

base = pathlib.Path("/home/user/.thunderbird")
ini = configparser.ConfigParser(strict=False)
ini.optionxform = str
ini.read(base / "profiles.ini")
installs = [s for s in ini.sections() if s.startswith("Install")]
keep = ini[installs[0]]["Default"]
for section in ini.sections():
    path = ini[section].get("Path")
    if section.startswith("Profile") and path != keep:
        shutil.rmtree(base / path, ignore_errors=True)
install = installs[0]
(base / "profiles.ini").write_text(
    f"[Profile0]\nName=default-release\nIsRelative=1\nPath={keep}\nDefault=1\n\n"
    f"[General]\nStartWithLastProfile=1\nVersion=2\n\n[{install}]\nDefault={keep}\nLocked=1\n"
)
(base / "installs.ini").write_text(f"[{install[len('Install'):]}]\nDefault={keep}\nLocked=1\n")
profile = base / keep
(profile / "Mail" / "Local Folders").mkdir(parents=True, exist_ok=True)
with open(profile / "prefs.js", "a") as prefs:
    prefs.write(LOCAL_FOLDERS)
# Without this, a profile that holds only Local Folders opens on the account wizard, which OSWorld's used profile does not.
(profile / "user.js").write_text('user_pref("mail.provider.suppress_dialog_on_startup", true);\n')
