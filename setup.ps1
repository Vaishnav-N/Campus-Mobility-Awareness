$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
$py = ".\.venv\Scripts\python.exe"

& $py -m pip install --upgrade pip
& $py -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt

# easyocr pulls in the headless OpenCV build, which cannot open video windows
& $py -m pip uninstall -y opencv-python-headless opencv-python
& $py -m pip install opencv-python

& $py scripts\check_gpu.py
