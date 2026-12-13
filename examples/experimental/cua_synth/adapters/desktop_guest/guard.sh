#!/bin/sh
# Runs a generated verifier's command where it reads the guest but cannot act on it: as `nobody` reading every file
# (CAP_DAC_READ_SEARCH) on host name `cua-judge`, with no display, session bus, network or sight of guest processes,
# every mount read-only and /tmp overlaid by a throwaway layer, so its own identity is never the agent's.
if [ "$(id -u)" != 0 ]; then
  echo password | sudo -S -p '' sh "$0" "$@"
  exit $?
fi
exec unshare --mount --net --uts --ipc --pid --fork --mount-proc sh -c '
set -e
mount --make-rprivate /
hostname cua-judge
findmnt -rno TARGET | while read -r m; do
  case "$m" in /proc*|/sys*|/dev*) ;; *) mount -o remount,bind,ro "$m" 2>/dev/null || true ;; esac
done
mount -t tmpfs -o mode=755 cua-judge /mnt
mkdir /mnt/upper /mnt/work && chmod 1777 /mnt/upper
mount -t overlay cua-judge -o lowerdir=/tmp,upperdir=/mnt/upper,workdir=/mnt/work /tmp
for d in /tmp/.X11-unix /tmp/.ICE-unix /run/user /var/tmp /dev/shm; do
  if [ -d "$d" ]; then mount -t tmpfs -o mode=1777 cua-judge "$d"; fi
done
cd /home/user
exec setpriv --reuid=nobody --regid=nogroup --clear-groups --inh-caps=-all,+dac_read_search \
  --ambient-caps=-all,+dac_read_search --bounding-set=-all,+dac_read_search \
  env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin HOME=/home/user LANG=C.UTF-8 "$@"
' cua-judge "$@"
