FROM python:3.12-slim-bookworm AS audio-runtime

ARG HTI_INSTALL_BASIC_PITCH=1

# NUMBA_CACHE_DIR: librosa (Basic Pitch worker) caches numba code, and the root filesystem is
# read-only in Kubernetes.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba-cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && if [ "$HTI_INSTALL_BASIC_PITCH" = "1" ]; then apt-get install -y --no-install-recommends python3.11-venv; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /service
COPY workers /service/workers
RUN if [ "$HTI_INSTALL_BASIC_PITCH" = "1" ]; then \
        /usr/bin/python3.11 -m venv /opt/basic-pitch \
        && sh workers/install-basic-pitch.sh /opt/basic-pitch/bin/python; \
    fi
ENV HTI_BASIC_PITCH_PYTHON=/opt/basic-pitch/bin/python

FROM audio-runtime AS service
COPY pyproject.toml README.md ./
COPY app ./app
COPY third_party ./third_party
COPY artifacts/checkpoints/humtrans-max-v4-factorized ./artifacts/checkpoints/humtrans-max-v4-factorized
# CPU-only PyTorch: the default PyPI wheel on x86_64 pulls several GB of CUDA libraries.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu 'torch>=2.2,<3.0' \
    && pip install --no-cache-dir '.[neural]'

RUN mkdir -p /service/data/transcriptions && chown 10001:10001 /service/data/transcriptions
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
