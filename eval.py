"""Run the unmodified kit checker: python3 -B eval.py [--kit ../kit]."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import resource
import shutil
import statistics
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (1024 ** 3, 1024 ** 3))
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})


def verify_kit(kit):
    manifest = json.loads((kit / "kit.json").read_text())
    for entry in manifest["files"]:
        content = (kit / entry["path"]).read_bytes()
        if len(content) != entry["size"] or hashlib.sha256(content).hexdigest() != entry["sha256"]:
            raise RuntimeError("kit integrity failure: " + entry["path"])


def load_cases(kit):
    examples = kit / "examples"
    manifest = json.loads((examples / "reference/manifest.json").read_text())
    return [
        (case, examples / "input" / (case["id"] + ".in"),
         examples / "reference" / (case["id"] + ".out"))
        for case in manifest["cases"]
    ]


def baseline(snapshot, method):
    if method == "empty":
        return []
    games = [g for g in snapshot["games"] if g["visits"] < 25000]

    def key(game):
        daily = game.get("daily_visits", [])
        if method == "recent":
            value = daily[-1] if daily else 0
        else:
            width = min(3, len(daily) // 2)
            value = ((sum(daily[-width:]) + 1) /
                     (sum(daily[-2 * width:-width]) + 1)) if width else 0
        return -value, game["id"]

    return [g["id"] for g in sorted(games, key=key)[:10]]


def score(picks, truth):
    """Exact formula for training; final scores always come from the checker."""
    if not picks:
        return float(not truth)
    weights = [1 / math.log2(i + 2) for i in range(10)]
    return sum(w for w, pick in zip(weights, picks) if pick in truth) / sum(
        weights[:max(len(picks), min(len(truth), 10))]
    )


def official_check(kit, input_path, reference_path, answer_path):
    checker = kit / "examples/reference/checker/pack/main.ts"
    result = subprocess.run(
        ["node", str(checker), str(input_path), str(reference_path), str(answer_path)],
        capture_output=True, text=True, timeout=2.5,
    )
    match = re.fullmatch(r"score ([0-9.]+), bar ([0-9.]+): (pass|fail)\n?", result.stdout)
    if result.returncode not in (0, 1) or not match:
        raise RuntimeError(result.stdout + result.stderr)
    value, bar, verdict = match.groups()
    assert (result.returncode == 0) == (verdict == "pass")
    return float(value), float(bar), verdict == "pass"


def evaluate(kit, methods):
    rows = []
    with tempfile.TemporaryDirectory(prefix=".eval-", dir=ROOT) as temporary:
        work = Path(temporary)
        input_dir, output_dir = work / "input", work / "output"
        input_dir.mkdir()
        output_dir.mkdir()
        for case, input_path, reference_path in load_cases(kit):
            snapshot = json.loads(input_path.read_text())
            expected = json.loads(reference_path.read_text())
            truth = set(expected.get("breakouts", expected["ranked"]))
            row = {"id": case["id"], "truth": len(truth), "points": case["points"]}
            local_input = input_dir / input_path.name
            shutil.copyfile(input_path, local_input)
            answer = output_dir / (case["id"] + ".out")
            for method in methods:
                if method == "model":
                    command = [sys.executable, "-B", str(ROOT / "main.py"),
                               str(input_dir), str(output_dir)]
                    answer.unlink(missing_ok=True)
                    started = time.perf_counter()
                    subprocess.run(command, check=True, timeout=case["time_cap_ms"] / 1000,
                                   stdin=subprocess.DEVNULL, capture_output=True, preexec_fn=limits)
                    row["seconds"] = time.perf_counter() - started
                    first = answer.read_bytes()
                    answer.unlink()
                    subprocess.run(command, check=True, timeout=case["time_cap_ms"] / 1000,
                                   stdin=subprocess.DEVNULL, capture_output=True, preexec_fn=limits)
                    assert first == answer.read_bytes(), "non-deterministic output"
                    picks = json.loads(first)["ranked"]
                else:
                    picks = baseline(snapshot, method)
                    answer.write_text(json.dumps({"ranked": picks}) + "\n", encoding="utf-8")
                value, bar, passed = official_check(kit, input_path, reference_path, answer)
                assert abs(value - score(picks, truth)) <= 0.000051
                row[method] = value
                row[method + "_passed"] = passed
                row[method + "_picks"] = picks
            local_input.unlink()
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=ROOT.parent / "kit")
    parser.add_argument("--method", action="append", choices=["recent", "growth", "empty", "model"])
    args = parser.parse_args()
    verify_kit(args.kit.resolve())
    print("kit file sizes and SHA-256 hashes verified")
    methods = args.method or ["recent", "growth", "empty", "model"]
    rows = evaluate(args.kit.resolve(), methods)
    print("| case | breakouts | " + " | ".join(methods) + " |")
    print("|---|---:|" + "---:|" * len(methods))
    for row in rows:
        print(f"| {row['id']} | {row['truth']} | " +
              " | ".join(f"{row[m]:.4f}" for m in methods) + " |")
    for method in methods:
        practice = [r[method] for r in rows if r["id"] != "ex1"]
        points = sum(r["points"] for r in rows if r[method + "_passed"])
        print(f"{method}: practice mean={statistics.mean(practice):.4f}; "
              f"public points={points}/100")
    if "model" in methods:
        print(f"model: max first-run wall time={max(r['seconds'] for r in rows):.4f}s; "
              "two runs byte-identical on all cases")


if __name__ == "__main__":
    main()
