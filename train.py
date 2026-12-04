"""Inspect public data and reproduce model fitting using only the standard library."""

import argparse
import json
import math
from pathlib import Path
import statistics
import tempfile

from eval import ROOT, load_cases, official_check, score, verify_kit
from main import features, platform_drift, probability, rank


def load_weeks(kit):
    weeks = []
    for case, input_path, reference_path in load_cases(kit):
        if case["id"] == "ex1":
            continue
        snapshot = json.loads(input_path.read_text())
        reference = json.loads(reference_path.read_text())
        truth = set(reference["breakouts"])
        drift = platform_drift(snapshot["games"])
        rows = [(features(g, drift), float(g["id"] in truth))
                for g in snapshot["games"] if g["visits"] < 25000]
        weeks.append({"id": case["id"], "snapshot": snapshot, "truth": truth,
                      "drift": drift, "rows": rows, "input": input_path,
                      "reference": reference_path})
    return weeks


def solve(matrix, target):
    augmented = [row[:] + [value] for row, value in zip(matrix, target)]
    size = len(target)
    for col in range(size):
        pivot = max(range(col, size), key=lambda row: abs(augmented[row][col]))
        augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
        divisor = augmented[col][col]
        if abs(divisor) < 1e-12:
            raise ValueError("singular fitting matrix")
        augmented[col] = [value / divisor for value in augmented[col]]
        for row in range(size):
            if row == col:
                continue
            factor = augmented[row][col]
            augmented[row] = [a - factor * b for a, b in zip(augmented[row], augmented[col])]
    return [row[-1] for row in augmented]


def fit(weeks, ridge):
    rows = [row for week in weeks for row in week["rows"]]
    columns = list(zip(*(values for values, _ in rows)))
    means = [statistics.mean(column) for column in columns]
    scales = [max(1e-6, statistics.pstdev(column)) for column in columns]
    data = [([1.0] + [(value - center) / scale
                     for value, center, scale in zip(values, means, scales)], label)
            for values, label in rows]
    size = len(means) + 1
    positives = sum(label for _, label in data)
    coefficients = [math.log((positives + 0.5) / (len(data) - positives + 0.5))] + [0.0] * (size - 1)
    for _ in range(25):
        gradient = [0.0] + [ridge * value for value in coefficients[1:]]
        hessian = [[0.0] * size for _ in range(size)]
        for i in range(size):
            hessian[i][i] = ridge if i else 1e-8
        for values, label in data:
            logit = sum(a * b for a, b in zip(coefficients, values))
            p = 1 / (1 + math.exp(-max(-40, min(40, logit))))
            variance = p * (1 - p)
            for i, x in enumerate(values):
                gradient[i] += (p - label) * x
                weighted = variance * x
                for j in range(i + 1):
                    hessian[i][j] += weighted * values[j]
        for i in range(size):
            for j in range(i):
                hessian[j][i] = hessian[i][j]
        delta = solve(hessian, gradient)
        step = min(1, 3 / max(1, max(abs(value) for value in delta)))
        coefficients = [value - step * change for value, change in zip(coefficients, delta)]
        if max(abs(value) for value in delta) < 1e-6:
            break
    else:
        raise RuntimeError("logistic fitting did not converge")
    none = [week["drift"] for week in weeks if not week["truth"]]
    active = [week["drift"] for week in weeks if week["truth"]]
    return {"mean": means, "scale": scales, "coef": coefficients,
            "none_below": (max(none) + min(active)) / 2}


def check_week(kit, week, model, answer):
    picks = rank(week["snapshot"], model)
    answer.write_text(json.dumps({"ranked": picks}) + "\n")
    value, _, _ = official_check(kit, week["input"], week["reference"], answer)
    assert abs(value - score(picks, week["truth"])) < 0.000051
    return value, len(picks)


def experiment(kit, ridge):
    weeks = load_weeks(kit)
    model = fit(weeks, ridge)
    full, held = [], []
    with tempfile.TemporaryDirectory(prefix=".train-", dir=ROOT) as temporary:
        answer = Path(temporary) / "answer.out"
        print(f"ridge={ridge}; each fold refits scaling, coefficients and week gate", flush=True)
        print("| case | full | leave-one-week-out | picks full / held |", flush=True)
        print("|---|---:|---:|---:|", flush=True)
        for week in weeks:
            fitted_score, fitted_length = check_week(kit, week, model, answer)
            fold = fit([w for w in weeks if w is not week], ridge)
            held_score, held_length = check_week(kit, week, fold, answer)
            full.append(fitted_score)
            held.append(held_score)
            print(f"| {week['id']} | {fitted_score:.4f} | {held_score:.4f} | "
                  f"{fitted_length} / {held_length} |", flush=True)
    print(f"full mean={statistics.mean(full):.4f}; held mean={statistics.mean(held):.4f}; "
          f"ratio={statistics.mean(held) / statistics.mean(full):.4f}", flush=True)
    (ROOT / "weights.json").write_text(json.dumps(model, indent=2) + "\n")


def diagnose(kit):
    model = json.loads((ROOT / "weights.json").read_text())
    for week in load_weeks(kit):
        reference = json.loads(week["reference"].read_text())
        candidates = sorted(
            ((probability(features(g, week["drift"]), model), g)
             for g in week["snapshot"]["games"] if g["visits"] < 25000),
            key=lambda item: -item[0],
        )
        print(f"{week['id']}: drift={week['drift']:.4f}; picks={len(rank(week['snapshot'], model))}")
        print("  rank hit prob outcome visits age fav% session level slope14 slope7 slope3 drop")
        for index, (p, game) in enumerate(candidates, 1):
            if index > 6 and game["id"] not in week["truth"]:
                continue
            values = features(game, week["drift"])
            print(f"  {index:3d} {int(game['id'] in week['truth'])} {p:.3f} "
                  f"{reference['outcomes'][game['id']]:7d} {game['visits']:5d} "
                  f"{game['days_since_release']:3d} {100 * game['favorites'] / max(1, game['visits']):5.2f} "
                  f"{game['avg_session_min']:5.1f} " + " ".join(f"{v:.2f}" for v in values[:5]))


def inspect(kit):
    for case, input_path, reference_path in load_cases(kit):
        if case["id"] == "ex1":
            continue
        games = json.loads(input_path.read_text())["games"]
        reference = json.loads(reference_path.read_text())
        truth = set(reference["breakouts"])
        established = [g for g in games if g["days_since_release"] >= 28 and g["visits"] >= 25000]
        drift = statistics.median(
            math.log((sum(g["daily_visits"][-7:]) + 1) /
                     (sum(g["daily_visits"][:7]) + 1)) / 7
            for g in established
        )
        total = [sum(g["daily_visits"][i] for g in games) for i in range(14)]
        print(f"{case['id']}: games={len(games)} breakouts={len(truth)} "
              f"established drift={drift:.4f}/day "
              f"platform ratio={sum(total[7:]) / sum(total[:7]):.3f}")
        eligible = [g for g in games if g["visits"] < 25000]
        selected = sorted(eligible, key=lambda g: -reference["outcomes"][g["id"]])[:max(6, len(truth))]
        print("  hit outcome visits age fav% session daily14")
        for game in selected:
            print(f"  {int(game['id'] in truth)} {reference['outcomes'][game['id']]:7d} "
                  f"{game['visits']:5d} {game['days_since_release']:3d} "
                  f"{100 * game['favorites'] / max(1, game['visits']):5.2f} "
                  f"{game['avg_session_min']:5.1f} {game['daily_visits']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, default=ROOT.parent / "kit")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--ridge", type=float, default=1)
    args = parser.parse_args()
    if not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--ridge must be finite and positive")
    verify_kit(args.kit.resolve())
    if args.inspect:
        inspect(args.kit.resolve())
    elif args.diagnose:
        diagnose(args.kit.resolve())
    else:
        experiment(args.kit.resolve(), args.ridge)


if __name__ == "__main__":
    main()
