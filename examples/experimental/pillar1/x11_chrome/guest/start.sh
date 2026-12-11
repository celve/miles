#!/bin/bash
# start.sh <family>: serve the site, bring up the X11 display with Chrome on the start page, then run the guest server.
# The template's start command, run as root with X11_SCREEN, X11_URL and X11_CHROME_FLAGS set; its snapshot keeps all of it.
set -euo pipefail
FAMILY=$1 HERE=/opt/x11-chrome
export DISPLAY=:0

wait_for() { for _ in $(seq 600); do "$@" >/dev/null 2>&1 && return; sleep 0.1; done; echo "not ready: $*" >&2; exit 1; }
as_agent() { setsid runuser -u ubuntu -- env -C /tmp HOME=/home/ubuntu DISPLAY=$DISPLAY "$@" >>"/var/log/x11-$1.log" 2>&1 </dev/null & }

KEYS=()
case $FAMILY in
  webharbor)
    setsid /opt/webharbor-harness/site_entrypoint.sh >/var/log/site.log 2>&1 </dev/null &
    host=${X11_URL#http://}
    printf '{"URLBlocklist": ["*"], "URLAllowlist": ["%s"]}' "${host%/}" >/etc/opt/chrome/policies/managed/origin.json ;;
  mobilegym)
    nginx
    # Chrome's shortcuts that cover, zoom, reload or close the one window that is the phone
    KEYS=(C-{t,n,w,h,j,s,p,u,f,g,r} C-S-{t,n,w,o,i,j,c,r,Delete} {C,A}-F4 {,C-,S-}F5 F1 F3 F7 F12 S-Escape C-minus {C,C-S}-equal) ;;
esac

mkdir -p /tmp/.X11-unix /state/chrome && chmod 1777 /tmp/.X11-unix && chown ubuntu: /state/chrome
setsid Xvfb $DISPLAY -screen 0 "${X11_SCREEN}x24" -nolisten tcp >/var/log/xvfb.log 2>&1 </dev/null &
wait_for xdpyinfo
ln -sfn X0 /tmp/.X11-unix/X1  # computer-1 looks for :1
SWALLOW=$(printf '<keybind key="%s"><action name="Execute"><command>true</command></action></keybind>' "${KEYS[@]}")
sed "s|<keyboard/>|${KEYS:+<keyboard>$SWALLOW</keyboard>}|" $HERE/openbox.xml >/tmp/openbox.xml
as_agent openbox --config-file /tmp/openbox.xml
wait_for /usr/bin/curl -fsS "$X11_URL"
# shellcheck disable=SC2086
as_agent google-chrome --user-data-dir=/state/chrome --remote-debugging-port=9222 --no-first-run --no-default-browser-check \
  --password-store=basic --disable-background-networking --disable-component-update $X11_CHROME_FLAGS
PYTHONPATH=$HERE/lib exec python3 $HERE/server.py "$FAMILY" --start-url "$X11_URL"
