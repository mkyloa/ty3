# ty3-jellyfin: сайдкар, що перекладає субтитри для Jellyfin.
#   docker build -t ty3-jellyfin .
#   docker build -t ty3-jellyfin --build-arg INSTALL_CLAUDE_CLI=1 .   # для backend=claude-cli
FROM python:3.13-slim

ARG INSTALL_CLAUDE_CLI=0

# ffmpeg — витягання вбудованих субтитрів із .mkv/.mp4 і конвертація ASS/VTT
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && if [ "$INSTALL_CLAUDE_CLI" = "1" ]; then \
      apt-get install -y --no-install-recommends nodejs npm \
      && npm install -g @anthropic-ai/claude-code \
      && npm cache clean --force; \
    fi \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[gemini]"

# /data — черга, робочі файли прогонів, кеш відповідей моделі (resume після збою)
ENV TY3_STATE_DIR=/data \
    TY3_SIDECAR_CONFIG=/config/sidecar.toml \
    HOME=/data \
    PYTHONUNBUFFERED=1
VOLUME ["/data"]
EXPOSE 8099

HEALTHCHECK --interval=60s --timeout=5s --start-period=20s \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8099/healthz', timeout=4)" || exit 1

ENTRYPOINT ["ty3-jellyfin"]
CMD ["serve"]
