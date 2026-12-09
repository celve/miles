#!/bin/bash
# Ready once the desktop, the guest server and the bridges answer.
/opt/cuagym-desktop/ready.sh \
  && curl -sf -o /dev/null http://127.0.0.1:5000/platform \
  && [ "$(hostname)" = user-virtual-machine ] \
  && for port in 15000 19222 18080; do (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null || exit 1; done
