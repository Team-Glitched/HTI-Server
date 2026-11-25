FROM python:3.12-slim-bookworm AS audio-runtime

ARG HTI_INSTALL_BASIC_PITCH=1

# NUMBA_CACHE_DIR: librosa (Basic Pitch worker) caches numba code, and the root filesystem is
# read-only in Kubernetes. NVIDIA_DRIVER_CAPABILITIES: the nvidia runtime mounts only the compute
# driver libraries and nvidia-smi.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    NUMBA_CACHE_DIR=/tmp/numba-cache \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && if [ "$HTI_INSTALL_BASIC_PITCH" = "1" ]; then apt-get install -y --no-install-recommends python3.11-venv; fi \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /service
# Only the installer and its requirements, so code changes keep this slow layer cached.
COPY app/models/basic_pitch/install-basic-pitch.sh app/models/basic_pitch/requirements.txt /service/basic-pitch-setup/
RUN if [ "$HTI_INSTALL_BASIC_PITCH" = "1" ]; then \
        /usr/bin/python3.11 -m venv /opt/basic-pitch \
        && sh basic-pitch-setup/install-basic-pitch.sh /opt/basic-pitch/bin/python; \
    fi
ENV HTI_BASIC_PITCH_PYTHON=/opt/basic-pitch/bin/python

FROM audio-runtime AS service
# Dependencies first, from pyproject.toml alone, so a code-only change reuses these layers and a
# node pulls only the few-MB app layer instead of the ~3.8 GB PyTorch one. The project is installed
# from a stub (empty package, blank README) and removed again, leaving just its dependencies.
# CUDA 12.6 PyTorch: the last CUDA line whose wheels still carry Pascal (sm_60, runs on the GT 1030's
# sm_61); 12.8+ and 13 drop it. Its nvidia-* libraries also serve the Basic Pitch worker's ONNX
# Runtime (bundled_cuda_library_dirs). Without a GPU it runs on CPU.
# triton (~0.9 GB) only serves torch.compile, which the server never uses; the import check fails
# the build if torch ever starts needing it at import. NCCL, cuSPARSELt and NVSHMEM stay although
# the server uses none of them: libtorch_cuda.so links them, so import torch fails without them.
COPY pyproject.toml /tmp/deps/
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1' \
    && mkdir /tmp/deps/app && touch /tmp/deps/app/__init__.py /tmp/deps/README.md \
    && pip install --no-cache-dir '/tmp/deps[neural]' \
    && pip uninstall -y hti-midi-service triton \
    && python -c "import torch" \
    && rm -rf /tmp/deps

RUN mkdir -p /service/data/transcriptions && chown 10001:10001 /service/data/transcriptions
# The API, conversion flow, model code and weights; .dockerignore keeps out local-only checkpoints.
# uvicorn imports them from the working directory, so the project itself is not pip-installed.
COPY app ./app
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
