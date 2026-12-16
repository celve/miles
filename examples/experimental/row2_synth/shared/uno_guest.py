"""Guest-side: a private headless LibreOffice reached over UNO. Runs under the guest's /usr/bin/python3.

Its own user profile keeps it apart from the desktop's Calc window, so reading or writing a file never touches
the learner's session state; ``ReadOnly`` loads succeed while that window holds the file's lock.
"""

import contextlib
import os
import random
import shutil
import subprocess
import time

import uno
from com.sun.star.beans import PropertyValue

CONNECT_TIMEOUT_S = 90


def props(**kwargs):
    out = []
    for k, v in kwargs.items():
        p = PropertyValue()
        p.Name, p.Value = k, v
        out.append(p)
    return tuple(out)


@contextlib.contextmanager
def office():
    port = random.randint(20000, 29999)
    profile = f"/tmp/row2-uno-{port}"
    proc = subprocess.Popen(
        [
            "soffice",
            "--headless",
            "--invisible",
            "--norestore",
            "--nologo",
            "--nodefault",
            f"-env:UserInstallation=file://{profile}",
            f"--accept=socket,host=127.0.0.1,port={port};urp;",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        yield _connect(port)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(profile, ignore_errors=True)


def _connect(port):
    local = uno.getComponentContext()
    resolver = local.ServiceManager.createInstanceWithContext("com.sun.star.bridge.UnoUrlResolver", local)
    deadline = time.time() + CONNECT_TIMEOUT_S
    while True:
        try:
            ctx = resolver.resolve(f"uno:socket,host=127.0.0.1,port={port};urp;StarOffice.ComponentContext")
            return ctx.ServiceManager.createInstanceWithContext("com.sun.star.frame.Desktop", ctx)
        except Exception:
            if time.time() > deadline:
                raise
            time.sleep(0.5)


def load(desktop, path, read_only):
    url = uno.systemPathToFileUrl(os.path.abspath(path))
    doc = desktop.loadComponentFromURL(url, "_blank", 0, props(Hidden=True, ReadOnly=read_only))
    if doc is None:
        raise RuntimeError(f"LibreOffice could not load {path}")
    return doc
