# ScaleCUA's no-KVM desktop (LIN-3727): LIN-2125's cuagym-desktop, OSWorld's Ubuntu 22.04 apps and settings on :0, plus ScaleCUA's guest server.
# build_template.py turns each COPY into a base64 RUN, because AgentENV has no build context (AgentENV#23), then installs the VM's Chrome 130.
FROM mirror.gcr.io/library/ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
# OSWorld's VM runs en_HK.UTF-8 in Asia/Hong_Kong, which sets how LibreOffice shows dates and numbers (CUA-Lite probed the VM).
ENV LANG=en_HK.UTF-8
ENV DISPLAY=:0
ENV XDG_RUNTIME_DIR=/run/user/1000
ENV DBUS_SESSION_BUS_ADDRESS=unix:path=/run/user/1000/bus

RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl gnupg locales sudo tzdata \
    && sed -i -e 's/^# *en_US.UTF-8 UTF-8/en_US.UTF-8 UTF-8/' -e 's/^# *en_HK.UTF-8 UTF-8/en_HK.UTF-8 UTF-8/' /etc/locale.gen \
    && locale-gen && update-locale LANG=en_HK.UTF-8 \
    && ln -sf /usr/share/zoneinfo/Asia/Hong_Kong /etc/localtime && echo Asia/Hong_Kong > /etc/timezone \
    && rm -rf /var/lib/apt/lists/*

RUN (id -u user >/dev/null 2>&1 || useradd -m -u 1000 -s /bin/bash user) && usermod -aG sudo user && echo 'user:password' | chpasswd

# The desktop, and the tools Harbor computer-1 shells out to (LIN-2045's desktop Dockerfile).
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb x11-utils x11-xserver-utils xauth xdotool wmctrl scrot imagemagick webp xclip xsel \
        dbus dbus-x11 at-spi2-core dconf-service dconf-gsettings-backend gsettings-desktop-schemas libglib2.0-bin librsvg2-common \
        xfce4-session xfwm4 xfce4-panel xfdesktop4 xfce4-settings xfconf xdg-user-dirs xdg-utils xterm \
        x11vnc novnc websockify \
        yaru-theme-gtk yaru-theme-icon fonts-ubuntu fonts-liberation fonts-dejavu fonts-crosextra-carlito fonts-crosextra-caladea \
        fonts-noto-core fonts-noto-cjk fonts-noto-color-emoji \
        procps psmisc iproute2 iptables file less nano vim-tiny unzip zip git wget jq rsync socat ffmpeg poppler-utils \
        openssh-client build-essential nodejs npm \
    && rm -rf /var/lib/apt/lists/*

# The apps CUA-Gym's setup scripts launch, at the versions OSWorld's VM documents (LibreOffice 7.3, GIMP 2.10.30, VLC 3.0.16).
RUN apt-get update && apt-get install -y --no-install-recommends \
        libreoffice-calc libreoffice-writer libreoffice-impress libreoffice-draw libreoffice-gtk3 \
        libreoffice-script-provider-python python3-uno \
        evince nautilus gnome-terminal gedit eog vlc gimp thunderbird \
    && rm -rf /var/lib/apt/lists/*

# Google's Chrome rather than Ubuntu's snap stub; `chromium` is computer-1's default browser path.
RUN curl -fsSL -o /tmp/chrome.deb https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/chrome.deb \
    && ln -sf /usr/bin/google-chrome /usr/bin/chromium \
    && rm -rf /tmp/chrome.deb /var/lib/apt/lists/*

RUN echo 'code code/add-microsoft-repo boolean false' | debconf-set-selections \
    && curl -fsSL -o /tmp/code.deb https://update.code.visualstudio.com/1.91.1/linux-deb-x64/stable \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/code.deb \
    && rm -rf /tmp/code.deb /var/lib/apt/lists/*

# xcf2png, which GIMP tasks' checkers call, left Ubuntu after 20.04; focal's build runs on jammy's libraries.
RUN curl -fsSL -o /tmp/xcftools.deb http://archive.ubuntu.com/ubuntu/pool/universe/x/xcftools/xcftools_1.0.7-6ubuntu0.20.04.1_amd64.deb \
    && apt-get update && apt-get install -y --no-install-recommends /tmp/xcftools.deb \
    && rm -rf /tmp/xcftools.deb /var/lib/apt/lists/*

RUN curl -fsSL -o /tmp/fonts.zip https://huggingface.co/datasets/xlangai/ubuntu_osworld_file_cache/resolve/main/fonts_20250608_fixed.zip \
    && unzip -q -o /tmp/fonts.zip -d /usr/share/fonts/ && rm /tmp/fonts.zip && fc-cache -f

# Firefox from Mozilla's deb, since Ubuntu's `firefox` is a snap stub; PulseAudio gives VLC and the browsers a (null) sound device.
RUN install -d -m 0755 /etc/apt/keyrings \
    && curl -fsSL -o /etc/apt/keyrings/packages.mozilla.org.asc https://packages.mozilla.org/apt/repo-signing-key.gpg \
    && echo 'deb [signed-by=/etc/apt/keyrings/packages.mozilla.org.asc] https://packages.mozilla.org/apt mozilla main' > /etc/apt/sources.list.d/mozilla.list \
    && printf 'Package: *\nPin: origin packages.mozilla.org\nPin-Priority: 1000\n' > /etc/apt/preferences.d/mozilla \
    && apt-get update && apt-get install -y --no-install-recommends firefox pulseaudio pulseaudio-utils libasound2-plugins \
    && rm -rf /var/lib/apt/lists/*

# What the bundles' setup and reward scripts import, CUA-Gym's vm_requirements.txt, and OSWorld's guest-server requirements, for system python3.
# Versions are pinned by pip-constraints.txt, a `pip freeze` of the image they were first resolved in.
COPY pip-constraints.txt /opt/cuagym-desktop/pip-constraints.txt
RUN apt-get update && apt-get install -y --no-install-recommends python3 python3-pip python3-dev python3-tk python3-gi python3-dbus \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m pip install --no-cache-dir pip==26.2.2 \
    && python3 -m pip install --no-cache-dir --ignore-installed -c /opt/cuagym-desktop/pip-constraints.txt \
        requests urllib3 idna certifi chardet PyYAML \
    && python3 -m pip install --no-cache-dir -c /opt/cuagym-desktop/pip-constraints.txt \
        openpyxl python-docx python-pptx PyMuPDF lxml Pillow odfpy ezodf xlwt xlrd pyexcel-ods3 msoffcrypto-tool \
        PyPDF2 pypdf pikepdf pdfminer.six fpdf2 reportlab mutagen piexif gimpformats \
        numpy pandas scipy scikit-learn scikit-image opencv-python-headless matplotlib seaborn \
        httpx beautifulsoup4 toml tomli python-dateutil packaging colorama psutil \
        Flask Flask-SQLAlchemy fastapi uvicorn Django SQLAlchemy psycopg2-binary asyncpg redis alembic \
        PyJWT Jinja2 python-dotenv pydantic pydantic-settings pygame pytest \
        PyAutoGUI python-xlib pyperclip playwright

COPY files/ /

RUN cp /etc/xdg/xfce4/panel/default.xml /home/user/.config/xfce4/xfconf/xfce-perchannel-xml/xfce4-panel.xml \
    && chmod +x /opt/cuagym-desktop/*.sh \
    && chown -R user:user /home/user \
    && runuser -u user -- xdg-user-dirs-update \
    && (cd /home/user && runuser -u user -- env -u DISPLAY timeout 30 thunderbird --headless >/dev/null 2>&1; test -f /home/user/.thunderbird/profiles.ini) \
    && rm -f /home/user/.thunderbird/*/lock /home/user/.thunderbird/*/.parentlock \
    && runuser -u user -- python3 /opt/cuagym-desktop/one-thunderbird-profile.py \
    && install -d -m 700 -o user -g user /run/user/1000 && install -d -m 1777 /tmp/.X11-unix /tmp/.ICE-unix \
    && mkdir -p /logs && chmod 777 /logs && chmod 1777 /tmp /var/tmp

# What ScaleCUA's guest server and judges need beyond cuagym-desktop (LIN-3727's container layer).
RUN apt-get update && apt-get install -y --no-install-recommends python3-pyatspi python-is-python3 dconf-cli \
    && rm -rf /var/lib/apt/lists/* && python3 -m pip install --no-cache-dir ipython
# The bridges' websockify, apart from the judges' packages: jammy's 0.10.0 drops queued data when the target closes (0.13.0 flushes it).
RUN python3 -m pip install --no-cache-dir --no-deps --target /opt/scalecua-desktop/websockify websockify==0.13.0
# GNOME's toolkit-accessibility, on in the VM, makes Chrome publish its tree over AT-SPI; the active-URL judges read the address bar from it.
RUN mkdir -p /etc/dconf/profile /etc/dconf/db/local.d \
    && printf 'user-db:user\nsystem-db:local\n' > /etc/dconf/profile/user \
    && printf '[org/gnome/desktop/interface]\ntoolkit-accessibility=true\n' > /etc/dconf/db/local.d/00-a11y && dconf update
RUN mkdir -p /home/user/server \
    && curl -fsSL https://codeload.github.com/THUDM/SCALE-CUA/tar.gz/3929e2fe364623153f2caa94ead71dc1aea50fb0 \
       | tar -xz --strip-components=4 -C /home/user/server SCALE-CUA-3929e2fe364623153f2caa94ead71dc1aea50fb0/osworld_eval/desktop_env/server \
    && test -f /home/user/server/main.py && chown -R user:user /home/user/server && chmod +x /opt/scalecua-desktop/*.sh

USER user
WORKDIR /home/user

CMD ["/opt/scalecua-desktop/start.sh"]
