# Same userland as the server this ran on (Ubuntu 22.04: Python 3.10,
# espeak-ng 1.50, ffmpeg 4.4), so phonemes and scores stay as they were.
FROM ubuntu:22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip espeak-ng ffmpeg libsndfile1 ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# constraints.txt pins every package to the version that was running.
COPY requirements.txt constraints.txt ./
# torch comes from the CPU-only index: the default wheel carries ~2 GB of CUDA.
RUN python3 -m pip install --upgrade pip \
 && python3 -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt -c constraints.txt
COPY *.py ./
COPY static ./static
# The model cache is a volume mounted on this user's home (HF_HOME=/cache/huggingface).
RUN useradd --system --create-home --home-dir /cache app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=6s --start-period=10m --retries=3 \
  CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5)"
# Reached only from the Docker network (nginx and the API), hence 0.0.0.0 and any proxy.
CMD ["python3", "-m", "uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers", "--forwarded-allow-ips=*", "--timeout-keep-alive", "65"]
