set -eu
cd "$(dirname "$0")"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 PYTHONUNBUFFERED=1
while [ ! -f setup.ok ] || [ ! -f download.ok ]; do sleep 5; done
avail=$(awk '/MemAvailable:/{print $2}' /proc/meminfo); [ "$avail" -gt 14000000 ] || { echo "Not starting: insufficient available memory"; exit 8; }
date -u; nice -n 8 /usr/bin/time -v venv/bin/python toolkit/export.py >export.log 2>&1
date -u; nice -n 8 /usr/bin/time -v venv/bin/mnnconvert -f ONNX --modelFile toolkit/fused.onnx --MNNModel out/unet.mnn --weightQuantBits 4 --weightQuantBlock 64 --weightQuantAsymmetric --saveExternalData >convert.log 2>&1
test -s out/unet.mnn; test -s out/unet.mnn.weight; touch converted.ok; date -u
