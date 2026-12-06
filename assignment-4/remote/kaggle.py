"""Run jobs on Kaggle GPU notebooks (2x T4) via the Kaggle API, from a machine whose proxy injects the API token.

    python remote/kaggle.py push NAME --gpu0 "python scripts/run_cv.py --encoder resnet50 --runs abmil" \
                                      --gpu1 "python scripts/run_cv.py --encoder uni --runs abmil"
    python remote/kaggle.py wait NAME        # poll until the session ends
    python remote/kaggle.py pull NAME        # download out.tar.gz, extract into results/, save the log

The code (src/, scripts/, config.yaml, results/folds*.csv) is zipped into the notebook source, so the notebook
needs no internet. Commands for one GPU run sequentially; the two GPUs run in parallel. Everything written to
results/ inside the notebook comes back in out.tar.gz, which is also refreshed every 20 minutes so that a session
stopped at the 12-hour limit keeps the runs finished so far (run_cv writes its files after every seed).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import tarfile
import time
import zipfile
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
API = "https://api.kaggle.com/v1"
USER = os.environ.get("KAGGLE_USERNAME", "dmytrokolisnyk")
COMPETITION = "multi-instance-learning-on-camelyon-16"
# The real token is injected into the Authorization header by the network proxy; a real token in
# KAGGLE_API_TOKEN works as well.
HEADERS = {"Content-Type": "application/json",
           "Authorization": f"Bearer {os.environ.get('KAGGLE_API_TOKEN', 'proxy-injected')}"}

TEMPLATE = r'''
import base64, io, os, shutil, subprocess, sys, tarfile, time, zipfile
CODE = "{code}"
JOBS = {jobs!r}
WORK = "/kaggle/temp/camil"
os.makedirs(WORK, exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall(WORK)
os.chdir(WORK)
env = dict(os.environ, PYTHONUNBUFFERED="1", CAMIL_DATA="/kaggle/input/competitions/{competition}",
           PYTHONPATH=os.path.join(WORK, "src"))
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv; python -c 'import torch; print(torch.__version__)'",
                     shell=True, capture_output=True, text=True).stdout, flush=True)
os.makedirs("results/logs", exist_ok=True)
t0 = time.time()


def save():  # results/ -> /kaggle/working/out.tar.gz (atomic), so a session stopped at the time limit keeps them
    with tarfile.open("/kaggle/working/out.tmp.tar.gz", "w:gz") as tar:
        tar.add("results", arcname="results")
    os.replace("/kaggle/working/out.tmp.tar.gz", "/kaggle/working/out.tar.gz")


def autosave(every=1200):
    while True:
        time.sleep(every)
        try:
            save()
        except Exception as e:  # a file being written while archived; the next round catches it
            print("autosave failed:", e, flush=True)


import threading
threading.Thread(target=autosave, daemon=True).start()
procs = []
for gpu, cmds in enumerate(JOBS):
    if not cmds:
        continue
    log = open(f"results/logs/{name}_gpu{{gpu}}.log", "w")
    script = " && ".join(f"({{c}})" for c in cmds)
    procs.append((gpu, subprocess.Popen(script, shell=True, env=dict(env, CUDA_VISIBLE_DEVICES=str(gpu)),
                                        stdout=log, stderr=subprocess.STDOUT)))
for gpu, p in procs:
    p.wait()
    print(f"gpu{{gpu}} exit code {{p.returncode}} after {{time.time() - t0:.0f}}s", flush=True)
for gpu, _ in procs:
    print(f"===== gpu{{gpu}} log tail =====")
    print("".join(open(f"results/logs/{name}_gpu{{gpu}}.log").readlines()[-60:]), flush=True)
save()
print("done", flush=True)
'''


def call(service: str, method: str, body: dict) -> dict:
    for attempt in range(6):  # back off on rate limiting (HTTP 429)
        r = requests.post(f"{API}/{service}/{method}", headers=HEADERS, json=body, timeout=120)
        if r.status_code != 429:
            break
        time.sleep(60 * 2 ** attempt)
    if r.status_code != 200:
        raise SystemExit(f"{method}: HTTP {r.status_code} {r.text[:500]}")
    return r.json() if r.text.strip() else {}


def bundle() -> str:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in list((ROOT / "src").rglob("*.py")) + list((ROOT / "scripts").rglob("*.py")):
            z.write(p, p.relative_to(ROOT))
        z.write(ROOT / "config.yaml", "config.yaml")
        for f in sorted((ROOT / "results").glob("folds*.csv")):  # folds.csv and folds_loco.csv
            z.write(f, f"results/{f.name}")
    return base64.b64encode(buf.getvalue()).decode()


def push(name: str, gpu0: list[str], gpu1: list[str], internet: bool = False, machine: str | None = None,
         cpu: bool = False, timeout: int | None = None) -> None:
    text = TEMPLATE.format(code=bundle(), jobs=[gpu0, gpu1], competition=COMPETITION, name=name)
    (ROOT / "remote" / "build").mkdir(exist_ok=True)
    (ROOT / "remote" / "build" / f"{name}.py").write_text(text)
    body = {"slug": f"{USER}/camil-{name}", "newTitle": f"camil-{name}", "text": text, "language": "python",
            "kernelType": "script", "isPrivate": True, "enableGpu": not cpu, "enableInternet": internet,
            "competitionDataSources": [COMPETITION]}
    if machine:  # e.g. NvidiaTeslaP100 (one GPU) or NvidiaTeslaT4 (default: 2x T4)
        body["machineShape"] = machine
    if timeout:  # stop the session after this many seconds (below the 12-hour maximum)
        body["sessionTimeoutSeconds"] = timeout
    r = call("kernels.KernelsApiService", "SaveKernel", body)
    if r.get("error"):
        raise SystemExit(r["error"])
    print(f"pushed {r.get('url')} version {r.get('versionNumber')}")


def status(name: str) -> str:
    r = call("kernels.KernelsApiService", "GetKernelSessionStatus", {"userName": USER, "kernelSlug": f"camil-{name}"})
    return r.get("status", "QUEUED") + (f" {r['failureMessage']}" if r.get("failureMessage") else "")


def wait(name: str, every: int = 300) -> str:
    while True:
        s = status(name)
        if not s.startswith(("RUNNING", "QUEUED")):
            return s
        time.sleep(every)


def pull(name: str) -> None:
    r = call("kernels.KernelsApiService", "ListKernelSessionOutput", {"userName": USER, "kernelSlug": f"camil-{name}"})
    logs = ROOT / "results" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    try:
        text = "".join(x.get("data", "") for x in json.loads(r.get("log") or "[]"))
    except json.JSONDecodeError:
        text = r.get("log", "")
    (logs / f"{name}_kernel.log").write_text(text)
    files = {f["fileName"]: f["url"] for f in r.get("files", [])}
    if "out.tar.gz" not in files:
        print(text[-3000:])
        raise SystemExit(f"no out.tar.gz in outputs: {list(files)}")
    data = requests.get(files["out.tar.gz"], timeout=600).content
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(ROOT, filter="data")
    print(f"pulled {len(data) / 1e6:.1f} MB into results/; log tail:\n" + text[-1500:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "status", "wait", "pull"])
    ap.add_argument("name")
    ap.add_argument("--gpu0", nargs="*", default=[])
    ap.add_argument("--gpu1", nargs="*", default=[])
    ap.add_argument("--internet", action="store_true")
    ap.add_argument("--machine", default=None, help="NvidiaTeslaP100 / NvidiaTeslaT4")
    ap.add_argument("--cpu", action="store_true", help="CPU-only notebook (no GPU queue, 4 cores)")
    ap.add_argument("--timeout", type=int, default=None, help="session time limit in seconds")
    ap.add_argument("--delete", action="store_true", help="with status: delete the kernel (cancels a stuck queue)")
    a = ap.parse_args()
    if a.action == "push":
        push(a.name, a.gpu0, a.gpu1, a.internet, a.machine, a.cpu, a.timeout)
    elif a.action == "status":
        print(status(a.name))
        if a.delete:  # the API exposes no session id to cancel a queued session; deleting the kernel does
            call("kernels.KernelsApiService", "DeleteKernel", {"userName": USER, "kernelSlug": f"camil-{a.name}"})
            print("deleted")
    elif a.action == "wait":
        print(wait(a.name))
    else:
        pull(a.name)


if __name__ == "__main__":
    sys.exit(main())
