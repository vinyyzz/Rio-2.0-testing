"""Package the public-input Step 7 runner as an inspectable, self-contained notebook.

Embed only an explicit list of source modules and the frozen judge instructions.
Private labels, old traces, credentials, caches and model weights stay out.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT / "output/colab/Rio-Step-7-Qwen-7B.ipynb"
FILES = """agreement.py baseline.py benchmark.py benchmark_run.py claim_judge.py
embeddings.py evaluate.py experiment.py faithfulness.py judge.py ollama_client.py
paired.py retrieval.py review_labels.py verify_claims.py colab_search.py colab_run.py""".split()

START = '''# Rio Scientific QA | Step 7 on a free GPU

**125 papers, 438 questions, 17 configurations, 7,446 result rows.** The first eight methods retain the original retrieval settings. Qwen2.5 7B generates answers. The original Qwen2.5 3B claim judge checks them.

Use **Runtime → Change runtime type → T4 GPU** if available at no charge, then **Runtime → Run all**. Approve Drive mounting in your own account. No API key, paid inference service, private human labels or Mac server is used. Run only one copy at a time.

The notebook fetches public QASPER v0.3 and verifies the Mac benchmark digest. Downloads include about 4.7 GB for Qwen 7B, 1.9 GB for the judge, plus Ollama and retrieval models on temporary VM storage. Only checkpoints and reports persist in My Drive / Rio QA Colab. Drive mounting gives notebook code access to your Drive. Review the cells before authorizing it.

**Resume** by running all cells again on a free GPU. The default time budget covers two hours of evaluation per session. For a shorter test set PAPER_LIMIT to 1. Each restart continues with unfinished work. Interrupt the last cell to pause. A sudden disconnect may repeat the unfinished phase of one question. Do not delete the checkpoint folder.

You can also create an empty file named PAUSE inside the printed run folder to stop at the next question boundary. Remove that marker before resuming. This has no connection to the Mac's Step 8b marker.'''
CONFIG = '''from pathlib import Path
import os, shutil, subprocess, sys, time, hashlib, json, urllib.request
import torch
from google.colab import drive

PAPER_LIMIT = 125  # Maximum additional papers per session
MINUTES = 120      # Stop between questions after this evaluation time
WORKERS = 2        # Switch to 1 on a smaller GPU

if not torch.cuda.is_available():
    raise RuntimeError("No GPU assigned. Choose a free GPU when available. No CPU fallback or purchase.")
free = shutil.disk_usage("/content").free / 2**30
print(torch.cuda.get_device_name(), round(torch.cuda.get_device_properties(0).total_memory/2**30, 1),
      "GiB VRAM |", round(free, 1), "GiB free disk")
if free < 20 and not Path("/content/rio-bin/bin/ollama").exists():
    raise RuntimeError("A fresh runtime needs 20 GiB free disk.")
drive.mount("/content/drive")
store = Path("/content/drive/MyDrive/Rio QA Colab")
if not store.parent.is_dir():
    raise RuntimeError("Drive mount unavailable. Stopping before inference.")
store.mkdir(exist_ok=True)
project = Path("/content/rio-7b")
project.mkdir(exist_ok=True)
os.chdir(project)
print("Checkpoint destination", store)'''

SETUP = '''# Install the Python packages in a temporary environment, keeping Colab's CUDA PyTorch.
env_dir = Path("/content/rio-gpu-env")
python = str(env_dir / "bin/python")
if not Path(python).is_file():
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--system-site-packages", str(env_dir)], check=True)
subprocess.run([python, "-m", "pip", "install", "--quiet",
                "sentence-transformers==5.7.0", "transformers==4.57.6",
                "huggingface-hub==0.36.2", "safetensors"], check=True)
os.environ.update(USE_TF="0", USE_FLAX="0", TOKENIZERS_PARALLELISM="false",
                  HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1")
subprocess.run([python, "-c", "import sentence_transformers, torch; assert torch.cuda.is_available()"], check=True)
print("Python GPU environment ready")'''

SERVER = '''# Run a private loopback-only Ollama process in this temporary GPU VM.
runtime = Path("/content/rio-bin")
runtime.mkdir(exist_ok=True)
exe = runtime / "bin/ollama"
ready = runtime / "version-0.40.25"
if not exe.is_file() or not ready.exists():
    if not shutil.which("zstd"):
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=True)
    archive = Path("/content/ollama-linux-amd64.tar.zst")
    url = "https://github.com/ollama/ollama/releases/download/v0.40.25/ollama-linux-amd64.tar.zst"
    subprocess.run(["curl", "-fL", "--retry", "4", "-o", str(archive), url], check=True)
    with archive.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    if digest != "48dae470e2cf4a5d42d36dcf8a9364facef4bd277bf2a7a5e7518a9991d4ef99":
        raise RuntimeError("Ollama archive checksum mismatch. Do not install.")
    subprocess.run(["tar", "--zstd", "-xf", str(archive), "-C", str(runtime)], check=True)
    ready.touch()

env = dict(os.environ, OLLAMA_HOST="127.0.0.1:11434", OLLAMA_NO_CLOUD="1",
           OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_MAX_LOADED_MODELS="2",
           OLLAMA_MODELS="/content/rio-models", OLLAMA_KEEP_ALIVE="15m")
def server_version():
    """Avoid starting duplicate servers when re-running this notebook."""
    try:
        with urllib.request.urlopen("http://127.0.0.1:11434/api/version", timeout=3) as response:
            return json.load(response)["version"]
    except OSError:
        return None

if not server_version():
    with open("/content/rio-ollama.log", "ab") as log:
        server = subprocess.Popen([str(exe), "serve"], env=env, stdout=log, stderr=log)
    for attempt in range(40):
        time.sleep(1)
        if server_version():
            break
if server_version() != "0.40.25":
    raise RuntimeError("Inspect /content/rio-ollama.log and restart in a clean GPU runtime.")
for name in ("qwen2.5:7b", "qwen2.5:3b"):
    print("Checking", name, flush=True)
    subprocess.run([str(exe), "pull", name], env=env, check=True, stdout=subprocess.DEVNULL,
                   stderr=open("/content/rio-pull.log", "a"))
print("Models ready. The runner also verifies both model digests.")'''

LAUNCH = '''# A single foreground process owns this run. Stop the cell to pause.
import signal
worker = subprocess.Popen([python, "-u", "colab_run.py", str(store),
                           str(PAPER_LIMIT), str(MINUTES), str(WORKERS)], env=env)
try:
    if worker.wait() != 0:
        raise RuntimeError("Worker stopped. Read the error above. Committed batches remain on Drive.")
except KeyboardInterrupt:
    worker.send_signal(signal.SIGINT)
    worker.wait()
    print("Interrupted. Run all to continue from verified checkpoints.")'''

def build():
    """Write standard notebook cells with visible source and empty execution history."""
    cells = []
    def add(source, kind="code", **metadata):
        """Give each cell a stable ID so Colab can track edits."""
        uid = f"rio-{len(cells):03}"
        cell = {"id": uid, "cell_type": kind, "metadata": {"id": uid, **metadata},
                "source": source.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    add(START, "markdown")
    add(CONFIG)
    add("## Set up the temporary GPU runtime", "markdown")
    add(SETUP)
    add("## Project modules\nThe following cells write the scoring, retrieval and judging files to temporary VM storage. Each cell is inspectable.", "markdown")
    for filename in FILES:
        contents = (ROOT / filename).read_text()
        compile(contents, filename, "exec")
        add(f"%%writefile {filename}\n" + contents, cellView="form")
    judge = json.loads((ROOT / "runs/step7/protocol.json").read_text())["judge"]
    add("%%writefile judge_spec.json\n" + json.dumps(judge, indent=2), cellView="form")
    add("## Start local inference in Colab\nOnly the Colab VM can reach its Ollama service.", "markdown")
    add(SERVER)
    add("## Run and resume\nThe runner verifies the development example, then checkpoints every question. "
        "Only a full replay produces complete.json. See RESULTS.md and summary.json for counts, "
        "paired paper-bootstrap intervals and the matching 25-paper subset.", "markdown")
    add(LAUNCH)
    notebook = {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"name": NOTEBOOK.name,
                             "gpuType": "T4", "provenance": []},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    NOTEBOOK.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n")
    return NOTEBOOK


if __name__ == "__main__":
    print(build())
