#!/bin/sh
# Run this from a fresh folder with about 30 GiB free and sufficient RAM. No sudo.
set -eu
T=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
mkdir -p sources/unet backup_graph out toolkit
cp "$T/export.py" "$T/smoke.py" "$T/quantmeta.py" "$T/inputs.py" "$T/signature.py" toolkit/
sh "$T/setup.sh"
venv/bin/python "$T/noexecstack.py"
sh "$T/download.sh"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2
venv/bin/python toolkit/export.py
venv/bin/mnnconvert -f ONNX --modelFile toolkit/fused.onnx --MNNModel out/unet.mnn --weightQuantBits 4 --weightQuantBlock 64 --weightQuantAsymmetric --saveExternalData
for stage in check clip unet vae; do venv/bin/python toolkit/smoke.py "$stage" --size 256; done
