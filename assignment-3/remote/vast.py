import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

API = "https://console.vast.ai/api/v0"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STATE = HERE / ".instance.json"
IMAGE = "nvidia/cuda:12.6.3-base-ubuntu24.04"
REPO = "DmytroKolisnyk2/advanced-cv"


def api_key():
    key = os.environ.get("VAST_API_KEY")
    env_file = ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            if line.startswith("VAST_API_KEY="):
                key = line.split("=", 1)[1].strip()
    if not key:
        sys.exit("VAST_API_KEY is not set")
    return key


def call(method, path, body=None):
    response = requests.request(method, API + path, json=body, timeout=60,
                                headers={"Authorization": f"Bearer {api_key()}"})
    if not response.ok:
        sys.exit(f"{method} {path}: {response.status_code} {response.text[:500]}")
    return response.json()


def load_state():
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def search(args):
    query = {
        "verified": {"eq": True}, "external": {"eq": False}, "rentable": {"eq": True}, "num_gpus": {"eq": 1},
        "gpu_name": {"in": args.gpu}, "reliability2": {"gte": 0.985}, "inet_down": {"gte": 400},
        "inet_down_cost": {"lte": 0.01}, "inet_up_cost": {"lte": 0.01}, "disk_space": {"gte": args.disk},
        "cpu_cores_effective": {"gte": 8}, "cpu_ram": {"gte": 30000}, "cuda_max_good": {"gte": 12.6},
        "type": "on-demand" if args.on_demand else "bid", "allocated_storage": args.disk,
        "order": [["dph_total", "asc"]], "limit": args.limit,
    }
    return call("POST", "/bundles/", query)["offers"]


def cmd_offers(args):
    for o in search(args):
        print(f"{o['id']:>9} {o['gpu_name']:<10} bid {o.get('min_bid', 0):.3f} total {o['dph_total']:.3f} $/h  "
              f"cpu {o['cpu_cores_effective']:.0f} ram {o['cpu_ram'] / 1024:.0f}G disk {o['disk_space']:.0f}G "
              f"down {o['inet_down']:.0f}Mbps rel {o['reliability2']:.3f} dlperf {o.get('dlperf', 0):.0f} {o.get('geolocation')}")


def onstart_script():
    return (HERE / "onstart.sh").read_text()


SKIP = ["uv.lock", "tests", "HYPOTHESES.md", "README.md", "DEFENSE.uk.md", "configs/debug", "results", "remote/vast.py",
        "remote/onstart.sh", "remote/pull_results.sh", "scripts/report.py", "scripts/compare.py"]


def code_archive(env_budget=27000, chunk=13500):
    paths = ["assignment-3"] + [f":(exclude)assignment-3/{name}" for name in SKIP]
    tar = subprocess.run(["git", "archive", "HEAD", *paths], capture_output=True, check=True, cwd=ROOT.parent)
    packed = base64.b64encode(subprocess.run(["xz", "-9e"], input=tar.stdout, capture_output=True, check=True).stdout).decode()
    head, tail = packed[:env_budget], packed[env_budget:]
    parts = {f"BOOT_{i}": head[start:start + chunk] for i, start in enumerate(range(0, len(head), chunk))}
    return parts, tail


def cmd_create(args):
    if load_state().get("id"):
        sys.exit(f"an instance is already tracked in {STATE}; destroy it first")
    offers = [o for o in search(args) if args.offer in (None, o["id"])]
    if not offers:
        sys.exit("no matching offer")
    parts, tail = code_archive()
    git = lambda key: subprocess.run(["git", "config", key], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    env = {
        "RUNNER_KEY": base64.b64encode(Path(args.key).expanduser().read_bytes()).decode(),
        "RUNNER_REPO": REPO, "RUNNER_BRANCH": args.branch, "RUNNER_RESULTS_BRANCH": args.results_branch,
        "RUNNER_QUEUE": args.queue, **parts,
        "GIT_AUTHOR_NAME": git("user.name"), "GIT_AUTHOR_EMAIL": git("user.email"),
        "GIT_COMMITTER_NAME": git("user.name"), "GIT_COMMITTER_EMAIL": git("user.email"),
    }
    for offer in offers:
        price = None if args.on_demand else round(offer["min_bid"] * args.bid_factor + 0.001, 3)
        body = {"client_id": "me", "image": args.image, "env": env, "price": price, "disk": args.disk,
                "label": args.label, "onstart": onstart_script().replace("BOOT_TAIL=", f"BOOT_TAIL={tail}"),
                "runtype": "ssh", "force": False, "cancel_unavail": True}
        response = requests.put(f"{API}/asks/{offer['id']}/", json=body, timeout=60,
                                headers={"Authorization": f"Bearer {api_key()}"})
        if response.ok and response.json().get("success"):
            break
        print(f"offer {offer['id']}: {response.text[:120]}")
    else:
        sys.exit("no offer could be rented")
    state = {"id": response.json()["new_contract"], "label": args.label, "offer": offer["id"], "gpu": offer["gpu_name"],
             "bid": price, "dph_total": offer["dph_total"], "created": time.time(), "location": offer.get("geolocation")}
    STATE.write_text(json.dumps(state, indent=1))
    print(json.dumps(state, indent=1))


def instance():
    state = load_state()
    if not state.get("id"):
        sys.exit("no tracked instance")
    return state, call("GET", f"/instances/{state['id']}/?owner=me")["instances"]


def cmd_status(_):
    state, info = instance()
    keys = ["actual_status", "intended_status", "cur_state", "status_msg", "is_bid", "min_bid", "dph_total",
            "gpu_name", "gpu_util", "disk_usage", "disk_space", "duration", "start_date", "label"]
    out = {k: info.get(k) for k in keys} if info else {"actual_status": "gone"}
    out["tracked_hours"] = round((time.time() - state["created"]) / 3600, 2)
    print(json.dumps(out, indent=1))


def cmd_logs(args):
    state = load_state()
    body = {"tail": str(args.tail)}
    if args.filter:
        body["filter"] = args.filter
    url = call("PUT", f"/instances/request_logs/{state['id']}/", body).get("result_url")
    for _ in range(40):
        time.sleep(0.5)
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            print(response.text)
            return
    sys.exit("logs are not ready")


def cmd_bid(args):
    state = load_state()
    print(call("PUT", f"/instances/bid_price/{state['id']}/", {"client_id": "me", "price": args.price}))


def cmd_stop(_):
    print(call("PUT", f"/instances/{load_state()['id']}/", {"state": "stopped"}))


def cmd_start(_):
    print(call("PUT", f"/instances/{load_state()['id']}/", {"state": "running"}))


def cmd_destroy(_):
    state = load_state()
    print(call("DELETE", f"/instances/{state['id']}/", {}))
    STATE.unlink()


def cmd_send(args):
    sys.path.insert(0, str(HERE))
    import mailbox as channel
    state = load_state()
    paths = [str(Path("assignment-3") / p) for p in args.paths]
    tar = subprocess.run(["tar", "c", *paths], capture_output=True, check=True, cwd=ROOT.parent)
    archive = subprocess.run(["xz", "-9e"], input=tar.stdout, capture_output=True, check=True).stdout
    label = (call("GET", f"/instances/{state['id']}/?owner=me")["instances"] or {}).get("label")
    print(f"{len(paths)} paths, {len(archive)} bytes")
    channel.send(state["id"], api_key(), archive)
    call("PUT", f"/instances/{state['id']}/", {"label": args.label or state.get("label") or "ai401-a3"})
    print("delivered", "(previous label:", str(label)[:30] + ")")


def cmd_balance(_):
    user = call("GET", "/users/current/")
    print(json.dumps({"credit": user.get("credit"), "balance": user.get("balance")}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    def offer_arguments(p):
        p.add_argument("--gpu", nargs="+", default=["RTX 4090"])
        p.add_argument("--disk", type=int, default=120)
        p.add_argument("--limit", type=int, default=10)
        p.add_argument("--on-demand", action="store_true")

    offers = sub.add_parser("offers")
    offer_arguments(offers)
    offers.set_defaults(func=cmd_offers)

    create = sub.add_parser("create")
    offer_arguments(create)
    create.add_argument("--offer", type=int)
    create.add_argument("--bid-factor", type=float, default=1.25)
    create.add_argument("--image", default=IMAGE)
    create.add_argument("--label", default="ai401-a3")
    create.add_argument("--key", default="~/.ssh/a3_runner")
    create.add_argument("--branch", required=True)
    create.add_argument("--results-branch", default="a3-results")
    create.add_argument("--queue", default="queue.txt")
    create.add_argument("--state", help="file that tracks this instance (default remote/.instance.json)")
    create.set_defaults(func=cmd_create)

    sub.add_parser("status").set_defaults(func=cmd_status)
    logs = sub.add_parser("logs")
    logs.add_argument("--tail", type=int, default=60)
    logs.add_argument("--filter")
    logs.set_defaults(func=cmd_logs)
    bid = sub.add_parser("bid")
    bid.add_argument("price", type=float)
    bid.set_defaults(func=cmd_bid)
    sub.add_parser("stop").set_defaults(func=cmd_stop)
    sub.add_parser("start").set_defaults(func=cmd_start)
    sub.add_parser("destroy").set_defaults(func=cmd_destroy)
    sub.add_parser("balance").set_defaults(func=cmd_balance)
    send = sub.add_parser("send", help="copy files to the running machine through its label")
    send.add_argument("paths", nargs="+", help="paths relative to assignment-3/")
    send.add_argument("--label")
    send.set_defaults(func=cmd_send)

    for command in sub.choices.values():
        if not any(a.dest == "state" for a in command._actions):
            command.add_argument("--state")
    args = parser.parse_args()
    if args.state:
        global STATE
        STATE = Path(args.state)
    args.func(args)


if __name__ == "__main__":
    main()
