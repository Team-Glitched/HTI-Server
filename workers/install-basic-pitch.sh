#!/bin/sh
set -eu

python=$1
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# The upstream wheel declares platform-specific TensorFlow/Core ML dependencies.
# The worker requests ONNX explicitly and uses only the requirements below.
"$python" -m pip install --no-cache-dir -r "$here/basic-pitch-requirements.txt"
# onnxruntime-gpu 1.26.0 is the last PyPI build for CUDA 12; CUDA 13 builds drop Pascal (sm_6x),
# which the production GeForce GT 1030 is. It also runs on CPU. Other platforms use the CPU build.
if [ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ]; then
    "$python" -m pip install --no-cache-dir 'onnxruntime-gpu==1.26.0'
else
    "$python" -m pip install --no-cache-dir 'onnxruntime>=1.17,<2'
fi
"$python" -m pip install --no-cache-dir --no-deps 'basic-pitch==0.4.0'
