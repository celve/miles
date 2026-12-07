#!/bin/bash
# The template's ready command: the snapshot is taken the moment this passes, so it waits for every part of the desktop.
export DISPLAY=:0 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus XDG_RUNTIME_DIR=/run/user/1000
as_user() { if [ "$(id -u)" = 0 ]; then runuser -u user -- "$@"; else "$@"; fi; }
xdpyinfo -display :0 >/dev/null 2>&1 \
  && as_user dbus-send --session --dest=org.freedesktop.DBus --print-reply / org.freedesktop.DBus.ListNames >/dev/null 2>&1 \
  && as_user pactl info >/dev/null 2>&1 \
  && wmctrl -m 2>/dev/null | grep -q '^Name: Xfwm4' \
  && pgrep -u user -x xfce4-panel >/dev/null \
  && pgrep -u user -x xfdesktop >/dev/null \
  && curl -sf -o /dev/null http://127.0.0.1:6080/vnc.html
