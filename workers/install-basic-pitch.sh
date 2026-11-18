#!/bin/sh
set -eu

python=$1
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)
# The upstream wheel declares platform-specific TensorFlow/Core ML dependencies.
# The worker requests ONNX explicitly and uses only the requirements below.
"$python" -m pip install --no-cache-dir -r "$here/basic-pitch-requirements.txt"
"$python" -m pip install --no-cache-dir --no-deps 'basic-pitch==0.4.0'
