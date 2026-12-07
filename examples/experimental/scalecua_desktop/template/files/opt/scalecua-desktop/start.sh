#!/bin/bash
# ScaleCUA's desktop: cuagym-desktop, then OSWorld's guest server on :5000 and a WebSocket bridge to each port ScaleCUA's controllers dial.
set -u
log=/tmp/cuagym-desktop
mkdir -p "$log" && chmod 777 "$log"
# ScaleCUA's judges expect the OSWorld VM's hostname; cuagym-desktop's start.sh then names it in /etc/hosts.
if [ "$(id -u)" = 0 ]; then
  hostname user-virtual-machine
  as_user() { runuser -u user -- "$@"; }
else
  as_user() { "$@"; }
fi
/opt/cuagym-desktop/start.sh &
for _ in $(seq 1 150); do /opt/cuagym-desktop/ready.sh >/dev/null 2>&1 && break; sleep 0.2; done
(cd /home/user && as_user env DISPLAY=:0 XDG_SESSION_TYPE=x11 XDG_RUNTIME_DIR=/run/user/1000 \
  DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus LANG=en_HK.UTF-8 python3 /home/user/server/main.py >"$log/osworld-server.log" 2>&1) &
# The gateway carries HTTP and WebSockets only, and rewrites Host; the client tunnels raw TCP so Chrome's CDP URLs stay reachable.
for port in 5000 9222 8080; do
  as_user env PYTHONPATH=/opt/scalecua-desktop/websockify python3 -m websockify "1$port" "localhost:$port" >"$log/bridge-$port.log" 2>&1 &
done
wait
