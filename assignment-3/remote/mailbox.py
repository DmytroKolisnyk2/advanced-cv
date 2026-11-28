import base64
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = "https://console.vast.ai/api/v0"
CHUNK = 940


def call(method, instance, key, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(f"{API}/instances/{instance}/?owner=me", data=data, method=method,
                                     headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


def get_label(instance, key):
    return (call("GET", instance, key)["instances"] or {}).get("label") or ""


def set_label(instance, key, label):
    call("PUT", instance, key, {"label": label})


def receive(instance, key, target, poll=4.0):
    applied, message, chunks = set(), None, []
    while True:
        try:
            label = get_label(instance, key)
            if label.startswith("tx:"):
                _, ident, index, total, chunk = label.split(":", 4)
                index, total = int(index), int(total)
                if ident in applied:
                    set_label(instance, key, f"ok:{ident}")
                else:
                    if ident != message:
                        message, chunks = ident, []
                    if index == len(chunks):
                        chunks.append(chunk)
                    if index < len(chunks):
                        if len(chunks) == total:
                            archive = base64.b64decode("".join(chunks))
                            done = subprocess.run(["tar", "xJ", "--unlink-first", "-C", target], input=archive,
                                                  capture_output=True)
                            status = "ok" if done.returncode == 0 else "err"
                            print(time.strftime("%H:%M:%S"), "message", ident, status, len(archive), "bytes",
                                  done.stderr.decode()[:200], flush=True)
                            applied.add(ident)
                            set_label(instance, key, f"{status}:{ident}")
                        else:
                            set_label(instance, key, f"rx:{ident}:{index}")
        except (urllib.error.URLError, OSError, ValueError, KeyError) as error:
            print(time.strftime("%H:%M:%S"), "mailbox error", repr(error)[:200], flush=True)
            time.sleep(10)
        time.sleep(poll)


def send(instance, key, archive, wait=240, log=print):
    packed = base64.b64encode(archive).decode()
    chunks = [packed[i:i + CHUNK] for i in range(0, len(packed), CHUNK)]
    ident = f"{int(time.time()) % 100000:05d}"
    for index, chunk in enumerate(chunks):
        last = index == len(chunks) - 1
        expected = (f"ok:{ident}", f"err:{ident}") if last else (f"rx:{ident}:{index}",)
        set_label(instance, key, f"tx:{ident}:{index}:{len(chunks)}:{chunk}")
        deadline = time.time() + wait
        while True:
            time.sleep(2)
            label = get_label(instance, key)
            if label in expected:
                break
            if time.time() > deadline:
                raise TimeoutError(f"no answer to chunk {index}/{len(chunks)}; label is {label[:40]!r}")
        if last and label.startswith("err"):
            raise RuntimeError("the machine could not unpack the message")
        if index % 10 == 0 or last:
            log(f"sent {index + 1}/{len(chunks)}")
    return ident


if __name__ == "__main__":
    receive(os.environ["CONTAINER_ID"], os.environ["CONTAINER_API_KEY"], sys.argv[1])
