"""Pinned DS41 operations. The upstream CLI owns rank launch and guards."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

LOCK = json.loads((Path(__file__).parent/"docker/ds41/release.lock.json").read_text())
ROOT = Path.home() / "projects/spark-ds41f"
HUB = Path.home() / ".cache/huggingface/hub"


def validate_recipe(recipe):
    expected = {"provider": "ds41", "shape": LOCK["shape"], "release": LOCK["release"]}
    if (recipe["runtime"] != expected or recipe.get("model") != LOCK["model"]
            or recipe.get("container") != "spark-ds41f:" + LOCK["release"]
            or recipe.get("cluster_only") is not True
            or set(recipe) - {"runtime", "name", "description", "model", "container", "recipe_version", "cluster_only"}):
        raise SystemExit("Invalid DS41 recipe or unsupported override")


def check_site():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()
    if (git("rev-parse", "HEAD") != LOCK["commit"] or git("status", "--porcelain")
            or git("remote", "get-url", "origin") != LOCK["repository"]):
        raise ValueError("Expected clean pinned DS41 checkout from " + LOCK["repository"])
    for name, digest in LOCK["sha256"].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest() != digest:
            raise ValueError("Release mismatch: " + name)
    nodes = json.loads((ROOT/"config/nodes-ring4.local.json").read_text())["nodes"]
    if len(nodes) != 4 or not nodes[0].get("head"):
        raise ValueError("Expected four nodes with head first")
    for i, node in enumerate(nodes):
        peers = node["roce_peer_hcas"]
        if (node["rank"] != i or set(peers) != {str((i-1)%4), str((i+1)%4)}
                or any(len(v) != 2 for v in peers.values())
                or len(set(sum(peers.values(), []))) != 4):
            raise ValueError(f"Invalid ring at rank {i}")
    return nodes


def plan(action):
    spark = ["bin/spark", "--cluster-config", "config/cluster.json", "--shape", LOCK["shape"]]
    start = spark + ["cluster", "start", "--unqualified-shape", "--apply"]
    sync = spark + ["cluster", "sync", "--revision", LOCK["commit"], "--apply"]
    return {
        "start": [start],
        "setup": [spark + ["doctor"], spark + ["build", "prepare"],
                  spark + ["build", "image", "--apply"],
                  ["uvx", "--from", "huggingface_hub==2.7.0", "hf", "download", LOCK["model"],
                   "--revision", LOCK["revision"]], ["stage-model"], sync, start],
        "sync": [["stage-model"], sync],
        "stop": [spark + ["cluster", "stop", "--parallel", "--remove", "--apply"]],
        "status": [spark + ["status"]],
        "doctor": [spark + ["doctor", "--live"]],
        "bench": [spark + ["bench", "--compare", "none"]],
    }[action]


def snapshot_files():
    snapshot = HUB/("models--"+LOCK["model"].replace("/", "--"))/"snapshots"/LOCK["revision"]
    index = json.loads((snapshot/"model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or not all((snapshot/name).is_file() for name in shards | {"config.json"}):
        raise ValueError("Incomplete DS41 snapshot")
    paths = set()
    for item in snapshot.rglob("*"):
        if item.is_dir():
            continue
        while True:
            paths.add(str(item.relative_to(HUB)))
            if not item.is_symlink():
                break
            item.resolve(strict=True).relative_to(HUB)
            target = item.readlink()
            if target.is_absolute():
                raise ValueError("Expected relative hub links")
            item = Path(os.path.normpath(item.parent/target))
    return sorted(paths)


def stage(nodes):
    files = ("\0".join(snapshot_files())+"\0").encode()
    snapshot = HUB/("models--"+LOCK["model"].replace("/", "--"))/"snapshots"/LOCK["revision"]
    digests = []
    for path in sorted(snapshot.rglob("*")):
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if path.suffix == ".safetensors" and digest != path.readlink().name:
            raise ValueError(f"Invalid shard hash: {path}")
        name = str(path.relative_to(HUB))
        if not re.fullmatch(r"[a-zA-Z0-9._/-]+", name):
            raise ValueError("Unexpected snapshot filename")
        digests.append(f"{digest}  {name}\n")
    for node in nodes[1:]:
        target = node.get("transfer_host", node["name"])
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9.-]*", target):
            raise ValueError("Invalid transfer host")
        if subprocess.check_output(["ssh", "-oBatchMode=yes", target, "hostname"], text=True).strip() != node["name"].split(".")[0]:
            raise ValueError("Unexpected transfer host")
        print("Copying checkpoint to", target, flush=True)
        subprocess.run(["rsync", "-a", "--partial-dir=.ds41-partial", "--mkpath", "--from0",
                        "--files-from=-", str(HUB)+"/", target+":.cache/huggingface/hub/"],
                       input=files, check=True)
        subprocess.run(["ssh", "-oBatchMode=yes", target, "cd .cache/huggingface/hub && sha256sum --quiet -c -"],
                       input="".join(digests).encode(), check=True)


def execute(action, dry_run):
    lock = None
    try:
        print(f"DS41 {LOCK['commit']} in {ROOT}", flush=True)
        if not dry_run:
            nodes = check_site()
            if action not in ("status", "doctor"):
                lock = os.open(ROOT/".git/ds41-operation.lock", os.O_CREAT | os.O_RDWR, 0o600)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for cmd in plan(action):
            print(shlex.join(cmd), flush=True)
            if dry_run:
                continue
            if "build" in cmd and subprocess.run(
                    ["docker", "image", "inspect", "spark-ds41f:" + LOCK["release"]],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0:
                print("Image already present. Sync and launch check its provenance.")
                continue
            if cmd == ["stage-model"]:
                stage(nodes)
            else:
                subprocess.run(cmd, cwd=ROOT, check=True)
        return 0
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"DS41 {action} failed: {exc}", file=sys.stderr)
        return getattr(exc, "returncode", 1)
    finally:
        if lock is not None:
            os.close(lock)
