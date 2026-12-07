#!/bin/bash
# The template's start command: the desktop OSWorld's VM gives CUA-Gym's tasks, run as `user` on :0, captured live in the snapshot.
set -u
export DISPLAY=:0 XDG_RUNTIME_DIR=/run/user/1000 DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus LANG=en_HK.UTF-8
log=/tmp/cuagym-desktop
mkdir -p "$log" && chmod 777 "$log"

# The sandbox service runs this as root; plain `docker run` runs it as `user`, with the root-only steps done at build time.
if [ "$(id -u)" = 0 ]; then
  install -d -m 700 -o user -g user /run/user/1000
  install -d -m 1777 /tmp/.X11-unix /tmp/.ICE-unix
  grep -qw "$(hostname)" /etc/hosts || echo "127.0.1.1 $(hostname)" >> /etc/hosts
  as_user() { runuser -u user -- "$@"; }
else
  as_user() { "$@"; }
fi

as_user Xvfb :0 -screen 0 1920x1080x24 -dpi 96 -ac -nolisten tcp -s 0 >"$log/xvfb.log" 2>&1 &
for _ in $(seq 1 100); do xdpyinfo -display :0 >/dev/null 2>&1 && break; sleep 0.2; done

as_user dbus-daemon --session --address="$DBUS_SESSION_BUS_ADDRESS" --nofork --nopidfile >"$log/dbus.log" 2>&1 &
for _ in $(seq 1 50); do [ -S /run/user/1000/bus ] && break; sleep 0.2; done

as_user xset s off s noblank
# A null sink stands in for the sound card, as ALSA's default device is routed to PulseAudio (/etc/asound.conf).
as_user pulseaudio -n --daemonize=no --exit-idle-time=-1 --log-target=stderr -L module-native-protocol-unix \
  -L "module-null-sink sink_name=null sink_properties=device.description=Null" -L module-always-sink >"$log/pulse.log" 2>&1 &
as_user startxfce4 >"$log/xfce.log" 2>&1 &

# 5900 stays in-guest; noVNC on 6080 is what the sandbox gateway can carry, for watching an episode.
as_user x11vnc -display :0 -forever -shared -nopw -localhost -rfbport 5900 -quiet >"$log/x11vnc.log" 2>&1 &
as_user websockify --web /usr/share/novnc 6080 localhost:5900 >"$log/novnc.log" 2>&1 &

wait
