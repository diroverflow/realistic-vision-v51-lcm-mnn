set -eu
export RV_TILE=24 RV_TEST_DIR=test/tile24 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MALLOC_ARENA_MAX=1 MALLOC_TRIM_THRESHOLD_=131072
for st in clip unet vae; do nice -n 8 venv/bin/python toolkit/smoke.py "$st" --size 256 >test/tile24/"$st".log 2>&1; done
touch tiled.ok
