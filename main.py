"""Deterministic, offline Roblox breakout ranking; Python 3.13 standard library."""

import json
import math
from pathlib import Path
import statistics
import sys


def history(game):
    daily = game.get("daily_visits", [])[-14:]
    age = max(1, game.get("days_since_release", len(daily)))
    return daily[-min(age, len(daily)):]


def trend(daily):
    if len(daily) < 2:
        return 0.0
    logs = [math.log1p(value) for value in daily]
    center = (len(logs) - 1) / 2
    return sum((i - center) * value for i, value in enumerate(logs)) / sum(
        (i - center) ** 2 for i in range(len(logs))
    )


def platform_drift(games):
    established = [g for g in games if g.get("days_since_release", 0) >= 28
                   and g.get("visits", 0) >= 25000 and len(history(g)) == 14]
    changes = [math.log((sum(g["daily_visits"][-7:]) + 1) /
                        (sum(g["daily_visits"][-14:-7]) + 1)) / 7 for g in established]
    return statistics.median(changes) if changes else 0.0


def features(game, drift):
    daily = history(game)
    rate = statistics.mean(daily[-3:]) if daily else 0
    raw_slope = trend(daily)
    confidence = min(1, max(0, len(daily) - 1) / 6)
    slope = max(-0.3, min(0.3, raw_slope)) * 10 * confidence
    logs = [math.log1p(value) for value in daily]
    center = (len(logs) - 1) / 2
    mean_log = statistics.mean(logs) if logs else 0
    residual = math.sqrt(statistics.mean(
        (value - mean_log - raw_slope * (i - center)) ** 2
        for i, value in enumerate(logs)
    )) if logs else 0
    jump = max((b - a for a, b in zip(logs, logs[1:])), default=0) if len(logs) >= 4 else 0
    favorite = min(1, game.get("favorites", 0) / max(1, game["visits"])) * 20
    session = game.get("avg_session_min", 0) / 15
    level = math.log((30 * rate + 1) / max(1, 100000 - game["visits"]))
    return [
        level,
        slope,
        max(-0.3, min(0.3, trend(daily[-7:]))) * 10 * confidence,
        max(-0.3, min(0.3, trend(daily[-3:]))) * 10 * confidence,
        math.log((rate + 1) / (max(daily, default=0) + 1)),
        favorite,
        session,
        math.log1p(len(daily)),
        math.log1p(game.get("days_since_release", len(daily))),
        drift * 50,
        1 / max(1, len(daily)),
        slope * (favorite + session) / 2,
        level * slope,
        residual,
        jump,
    ]


def probability(values, model):
    logit = model["coef"][0] + sum(
        coefficient * (value - center) / scale
        for value, center, scale, coefficient in zip(
            values, model["mean"], model["scale"], model["coef"][1:]
        )
    )
    return 1 / (1 + math.exp(-max(-40, min(40, logit))))


def best_prefix(probabilities, allow_empty=True):
    """Expected official score under independent, fitted breakout probabilities."""
    weights = [1 / math.log2(i + 2) for i in range(10)]
    ideal = [0]
    for weight in weights:
        ideal.append(ideal[-1] + weight)
    conditional = []
    for excluded in range(min(10, len(probabilities))):
        counts = [1.0] + [0.0] * 10
        for index, p in enumerate(probabilities):
            if index == excluded:
                continue
            counts = ([counts[0] * (1 - p)] +
                      [counts[n] * (1 - p) + counts[n - 1] * p for n in range(1, 10)] +
                      [counts[10] + counts[9] * p])
        conditional.append(counts)
    best_score = math.prod(1 - p for p in probabilities) if allow_empty else -1.0
    best_length = 0
    for length in range(1, len(conditional) + 1):
        expected = sum(
            weights[i] * probabilities[i] * sum(
                mass / ideal[max(length, min(10, count + 1))]
                for count, mass in enumerate(conditional[i])
            ) for i in range(length)
        )
        if expected > best_score + 1e-12:
            best_score, best_length = expected, length
    return best_length


def rank(snapshot, model=None):
    games = snapshot.get("games", [])
    eligible = [g for g in games if isinstance(g.get("id"), str)
                and 0 <= g.get("visits", 25000) < 25000 and history(g)]
    if not eligible:
        return []
    if all(len(g.get("daily_visits", [])) <= 7 for g in games):
        # Short snapshots lack the cohort history needed by the fitted week prior.
        forecasts = sorted(
            ((g["visits"] + 30 * statistics.mean(history(g)[-3:]) *
              math.exp(max(-2, min(2.5, 14 * trend(history(g))))), g["id"])
             for g in eligible), key=lambda item: (-item[0], item[1]),
        )
        return [forecasts[0][1]] if forecasts[0][0] >= 100000 else []
    if model is None:
        model = json.loads(Path(__file__).with_name("weights.json").read_text())
    drift = platform_drift(games)
    if drift < model["none_below"]:
        return []
    candidates = sorted(
        ((probability(features(g, drift), model), g["id"]) for g in eligible),
        key=lambda item: (-item[0], item[1]),
    )
    length = best_prefix([p for p, _ in candidates], allow_empty=False)
    return [game_id for _, game_id in candidates[:length]]


def run(input_dir, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    for input_path in sorted(input_dir.glob("*.in")):
        snapshot = json.loads(input_path.read_text(encoding="utf-8-sig"))
        answer = {"ranked": rank(snapshot)}
        (output_dir / (input_path.stem + ".out")).write_text(
            json.dumps(answer, separators=(",", ":"), ensure_ascii=True) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    if len(sys.argv) not in (1, 3):
        raise SystemExit("usage: main.py [input_directory output_directory]")
    run(Path(sys.argv[1]) if len(sys.argv) == 3 else Path("/input"),
        Path(sys.argv[2]) if len(sys.argv) == 3 else Path("/output"))
