import hashlib
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import requests
from huggingface_hub import hf_hub_download

from .reader import Reader


REPO = "Hami23/waraq-urdu-ocr"
MODEL = "waraq-urdu-ocr-Q8_0.gguf"
PROJECTOR = "mmproj-waraq-urdu-ocr-F16.gguf"
BUILD = "b13526"
DOWNLOADS = f"https://github.com/ggml-org/llama.cpp/releases/download/{BUILD}/"
WINDOWS_CUDA = {
    "llama-b13526-bin-win-cuda-13.5-x64.zip": "f17f1a78b7d9599442726ccdaccf19397043a444fafa2c4236dd0e8117fe6ea3",
    "cudart-llama-bin-win-cuda-13.5-x64.zip": "c2bf4cc202bfbaaa7a0b75f5082457c3811326947bb216059b72839d844e9cba",
}
HELP = (
    "llama-server was not found. Install llama.cpp (macOS or Linux: brew install llama.cpp, "
    "Windows: winget install llama.cpp), or pass --server with the path to llama-server."
)


def home():
    return Path(os.environ.get("WARAQ_HOME") or Path.home() / ".cache" / "waraq")


def has_nvidia():
    if not shutil.which("nvidia-smi"):
        return False
    try:
        return subprocess.run(["nvidia-smi", "-L"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def fetch(name, sha256, folder):
    path = folder / name
    part = folder / (name + ".part")
    print(f"Downloading {name}", file=sys.stderr, flush=True)
    digest = hashlib.sha256()
    with requests.get(DOWNLOADS + name, stream=True, timeout=60) as response:
        response.raise_for_status()
        with part.open("wb") as stream:
            for chunk in response.iter_content(1 << 20):
                stream.write(chunk)
                digest.update(chunk)
    if digest.hexdigest() != sha256:
        part.unlink()
        raise RuntimeError(f"{name} is damaged. Run the command again.")
    part.replace(path)
    return path


def windows_server():
    folder = home() / "llama.cpp" / BUILD
    server = folder / "llama-server.exe"
    done = folder / "complete"
    if done.is_file() and server.is_file():
        return server
    folder.mkdir(parents=True, exist_ok=True)
    for name, sha256 in WINDOWS_CUDA.items():
        archive = fetch(name, sha256, folder)
        with zipfile.ZipFile(archive) as bundle:
            for member in bundle.infolist():
                if not member.is_dir():
                    (folder / Path(member.filename).name).write_bytes(bundle.read(member))
        archive.unlink()
    done.touch()
    return server


def find_server(path=None):
    chosen = path or os.environ.get("LLAMA_SERVER")
    if chosen:
        found = shutil.which(str(chosen))
        if not found:
            raise FileNotFoundError(f"No llama-server at {chosen}")
        return Path(found)
    if sys.platform == "win32" and has_nvidia():
        return windows_server()
    found = shutil.which("llama-server")
    if not found:
        raise FileNotFoundError(HELP)
    return Path(found)


def load(model=None, projector=None, server=None, log=None):
    server = find_server(server)
    model = model or hf_hub_download(REPO, MODEL)
    projector = projector or hf_hub_download(REPO, PROJECTOR)
    return Reader(server, model, projector, log=log)
