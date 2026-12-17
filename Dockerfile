# syntax=docker/dockerfile:1.19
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

FROM audio-runtime AS basic-pitch
ARG HTI_INSTALL_BASIC_PITCH
# Only the installer and its requirements, so code changes keep this slow layer cached.
COPY app/models/basic_pitch/install-basic-pitch.sh app/models/basic_pitch/requirements.txt /service/basic-pitch-setup/
RUN mkdir -p /opt/basic-pitch \
    && if [ "$HTI_INSTALL_BASIC_PITCH" = "1" ]; then \
        /usr/bin/python3.11 -m venv /opt/basic-pitch \
        && sh basic-pitch-setup/install-basic-pitch.sh /opt/basic-pitch/bin/python; \
    fi

FROM audio-runtime AS torch-runtime
# Keep the CUDA stack independent of the application's dependencies and source.
# CUDA 12.6 PyTorch: the last CUDA line whose wheels still carry Pascal (sm_60, runs on the GT 1030's
# sm_61); 12.8+ and 13 drop it. Its nvidia-* libraries also serve the Basic Pitch worker's ONNX
# Runtime (bundled_cuda_library_dirs). Without a GPU it runs on CPU.
# triton (~0.9 GB) only serves torch.compile, which the server never uses; the import check fails
# the build if torch ever starts needing it at import. NCCL, cuSPARSELt and NVSHMEM stay although
# the server uses none of them: libtorch_cuda.so links them, so import torch fails without them.
RUN --mount=type=cache,id=narackrock-hti-pip,target=/root/.cache/pip,sharing=locked \
    pip install --index-url https://download.pytorch.org/whl/cu126 'torch==2.14.1' \
    && pip uninstall -y triton \
    && python -c "import torch"

FROM torch-runtime AS service
# Install only the service dependencies; the pinned neural stack is already present.
COPY pyproject.toml /tmp/deps/
RUN --mount=type=cache,id=narackrock-hti-pip,target=/root/.cache/pip,sharing=locked \
    mkdir /tmp/deps/app && touch /tmp/deps/app/__init__.py /tmp/deps/README.md \
    && pip install /tmp/deps \
    && pip uninstall -y hti-midi-service \
    && python -c "import torch" \
    && rm -rf /tmp/deps

RUN mkdir -p /service/data/transcriptions && chown 10001:10001 /service/data/transcriptions
COPY --link --from=basic-pitch /opt/basic-pitch /opt/basic-pitch
ENV HTI_BASIC_PITCH_PYTHON=/opt/basic-pitch/bin/python

# Reuse each checkpoint layer independently. Keep the weight paths used by the model loaders.
COPY --link --exclude=**/weights/** app/ ./app/
COPY --link app/models/hti_vocal/weights/humtrans-max-v4-factorized/vocal-v4-final.pt ./app/models/hti_vocal/weights/humtrans-max-v4-factorized/
COPY --link app/models/gtcrn/weights/model_trained_on_dns3.tar ./app/models/gtcrn/weights/
COPY --link app/models/pesto/weights/mir-1k_g7.ckpt ./app/models/pesto/weights/
USER 10001:10001
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
