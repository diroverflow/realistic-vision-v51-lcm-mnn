set -eu
export PATH="$PWD/boot/bin:$PATH" PYTHONPATH="$PWD/boot" UV_PYTHON_INSTALL_DIR="$PWD/python" UV_CACHE_DIR="$PWD/uv-cache"
python3 -m pip install --disable-pip-version-check --target "$PWD/boot" uv
uv python install 3.11
uv venv -p 3.11 venv
uv pip install -p venv/bin/python --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1' 
uv pip install -p venv/bin/python 'diffusers==0.32.2' 'transformers==4.48.3' 'peft==0.14.0' 'accelerate==1.2.1' 'onnx==1.17.0' 'numpy<2' 'MNN==3.6.3' safetensors pillow
touch setup.ok
