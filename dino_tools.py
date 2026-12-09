"""Python-side helpers for the Dino DQN project.

The real-time Q-learning/inference stays in the browser (evolution.js).  This
module owns everything that does not need a frame loop: originality checks,
checkpoint migration, seed validation and compact training reports.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GAME = ROOT / "t-rex-runner-develop"
CKPT = ROOT / "checkpoints"

# Hashes of the untouched game files as shipped in the original archive.
ORIGINAL_HASHES = {
    "src/offline.js": "7b0a1edfd5dbc8c66d0536565b8d83b800946ed286ffa2e106beebfa858f31f1",
    "src/styles.css": "cd06cde23cdb047f0009ba25c2cb887c60835d105155797aa608c7285f763e75",
    "src/index.html": "a89db4aa74a2765662bbde77afa643fa12b0a7ba337c94fafc59a66ece96ccc8",
    "src/images/default_100_percent/offline/100-disabled.png": "eaad2cef483bc556e8db0486dfc40d16508d2b41868a358094ff3fb5f41db1b2",
    "src/images/default_100_percent/offline/100-error-offline.png": "0d26708e4a360173db7a6a5e82ec2b5b95631feb886a76b343dbae951ece8565",
    "src/images/default_100_percent/offline/100-offline-sprite.png": "01c3692a6901b3e64b5a297e838cadc207368b096a1491de6373e43ed776c9a5",
    "src/images/default_200_percent/offline/200-disabled.png": "62cc4098387ae2b2edb6b0bbfe74a172913cad43e084f3e5559c9d53ded07a8a",
    "src/images/default_200_percent/offline/200-error-offline.png": "67fe721069e807817d59677589ce034d3ab8fd1f7276872752c0b0990c9140c3",
    "src/images/default_200_percent/offline/200-offline-sprite.png": "016bddc0a087eca7a304a7952bf57f01a0106b4ce64881399db7ea1ef40d1678",
}
CUSTOM_FILES = ("src/index_ai.html", "src/evolution.js", "seed_weights.js")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def originality(verbose: bool = True) -> bool:
    ok = True
    changed = []
    for rel, expected in ORIGINAL_HASHES.items():
        path = GAME / rel
        actual = sha256(path) if path.exists() else "MISSING"
        if actual != expected:
            ok = False
            changed.append(rel)
            if verbose:
                print(f"CHANGED  {rel}")
    if verbose:
        print(f"original game files: {len(ORIGINAL_HASHES) - len(changed)}/{len(ORIGINAL_HASHES)} unchanged")

    offline = (GAME / "src/offline.js").read_text("utf-8")
    banned = ("__dqnHooked", "epsilon", "evolution.js", "replayBuffer")
    leaked = [s for s in banned if s in offline]
    if leaked:
        ok = False
        if verbose:
            print("offline.js contains learning code:", leaked)

    original = (GAME / "src/index.html").read_text("utf-8")
    ai = (GAME / "src/index_ai.html").read_text("utf-8")
    # The AI page may carry its own <style> block (e.g. a wider playfield).
    # It is presentation-only and never touches the original files, so ignore
    # that block when comparing the page with index.html.
    ai_wo_style, in_style = [], False
    for line in ai.splitlines():
        s = line.strip()
        if s == "<style>":
            in_style = True
            continue
        if s == "</style>":
            in_style = False
            continue
        if not in_style:
            ai_wo_style.append(line)
    original_lines = {line.strip() for line in original.splitlines() if line.strip()}
    extra = [line.strip() for line in ai_wo_style
             if line.strip() and line.strip() not in original_lines and line.strip() != "</body>"]
    expected_extra = ['<script src="../seed_weights.js"></script>', '<script src="evolution.js"></script>']
    if sorted(extra) != sorted(expected_extra):
        ok = False
        if verbose:
            print("index_ai.html unexpected additions:", extra)

    if verbose:
        print("custom files:", ", ".join(CUSTOM_FILES))
        print("originality:", "OK (only the AI layer was added)" if ok else "FAILED")
    return ok


def migrate() -> None:
    state_file = CKPT / "latest.json"
    if not state_file.exists():
        print("no checkpoint to migrate")
        return
    data = json.loads(state_file.read_text("utf-8"))
    old = data.get("version")
    if old == 4 and not data.get("replay"):
        print("checkpoint already v4 with clean replay")
        return
    backup = CKPT / "pre_migration.json"
    backup.write_bytes(state_file.read_bytes())
    data["version"] = 4
    data["replay"] = []  # v3 states used the broken distance encoding
    data["epsilon"] = max(0.0, min(1.0, float(data.get("epsilon") or 0)))
    data["migratedFrom"] = old
    data["savedAt"] = data.get("savedAt")
    tmp = CKPT / "latest.tmp"
    tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp, state_file)
    print(f"migrated v{old} -> v4: replay dropped, epsilon={data['epsilon']:.4f}; backup={backup.name}")

    agents = data.get("agents", [])
    stats = {
        "generation": data.get("generation"),
        "epsilon": data["epsilon"],
        "bestEver": data.get("bestEver"),
        "savedAt": data.get("savedAt"),
        "recentWinners": data.get("recentWinners", [])[-50:],
        "agents": [
            {k: a.get(k, 0) for k in ("id", "life", "totalReward", "cactiPassed", "jumpPenalties", "goodCrouchFrames")}
            for a in agents
        ],
    }
    (CKPT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_check() -> bool:
    path = GAME / "seed_weights.js"
    raw = path.read_text("utf-8").strip()
    payload = json.loads(raw.split("=", 1)[1].rstrip(";"))
    expected = {"net.0.weight": (128, 8), "net.0.bias": (128,),
                "net.2.weight": (128, 128), "net.2.bias": (128,),
                "net.4.weight": (3, 128), "net.4.bias": (3,)}
    ok = True
    for key, shape in expected.items():
        v = payload.get(key)
        actual = (len(v), len(v[0])) if v and isinstance(v[0], list) else (len(v),) if isinstance(v, list) else None
        if actual != shape:
            ok = False
        print(f"{key}: {actual} {'OK' if actual == shape else 'EXPECTED ' + str(shape)}")
    print("seed:", "OK (PyTorch [out,in] layout matches forward())" if ok else "FAILED")
    return ok


def stats() -> None:
    path = CKPT / "stats.json"
    if not path.exists():
        print("no stats.json")
        return
    d = json.loads(path.read_text("utf-8"))
    print(f"generation={d.get('generation')} epsilon={d.get('epsilon')} bestEver={d.get('bestEver')}")
    for w in (d.get("recentWinners") or [])[-10:]:
        print(f"  gen {w.get('generation')}: lives {w.get('firstLife')}/{w.get('secondLife')} "
              f"reward {w.get('firstReward', 0):.2f}/{w.get('secondReward', 0):.2f} "
              f"cacti {w.get('firstCacti')}/{w.get('secondCacti')}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("originality", "migrate", "seed", "stats", "check"))
    args = p.parse_args()
    if args.command == "originality":
        originality()
    elif args.command == "migrate":
        migrate()
    elif args.command == "seed":
        seed_check()
    elif args.command == "stats":
        stats()
    else:
        originality()
        seed_check()
        stats()


if __name__ == "__main__":
    main()
