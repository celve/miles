# Browser-page sandbox: headless Chromium under Playwright, the page server's runtime, Node 22,
# nginx and CJK/emoji fonts. build_template.py builds it on AgentENV and adds the server source;
# AgentENV builds cannot COPY, so keep this file to FROM, USER, RUN, ENV and WORKDIR.
FROM python:3.12-slim-bookworm

# E2B builds as a non-root user unless told otherwise; Chromium and nginx setup need root
USER root

# one variable per ENV: the e2b SDK's Dockerfile parser keeps the space before a line continuation
ENV DEBIAN_FRONTEND=noninteractive
ENV PIP_NO_CACHE_DIR=1
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/ms-playwright
ENV PYTHONPATH=/opt/browser_page/adapters

RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl xz-utils libatomic1 nginx procps \
      fonts-noto-cjk fonts-noto-color-emoji fonts-noto-core fontconfig \
 && rm -rf /var/lib/apt/lists/*

RUN curl -fsSL https://nodejs.org/dist/v22.23.4/node-v22.23.4-linux-x64.tar.xz \
      | tar -xJ -C /usr/local --strip-components=1 \
 && node --version

RUN pip install playwright==1.65.3 aiohttp==3.14.5 \
 && playwright install --with-deps chromium-headless-shell \
 && rm -rf /var/lib/apt/lists/* \
 && fc-cache -f

RUN mkdir -p /opt/browser_page/server /opt/browser_page/adapters

WORKDIR /opt/browser_page
