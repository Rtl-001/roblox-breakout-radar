import json
from math import exp, log, log1p, log2, prod, sqrt
from pathlib import Path
from statistics import mean, median
import sys


DCG = [1 / log2(i + 2) for i in range(10)]
IDEAL = [sum(DCG[:i]) for i in range(11)]


def history(g):
    days = g.get("daily_visits", [])[-14:]
    return days[-min(max(1, g.get("days_since_release", len(days))), len(days)):]


def trend(days):
    if len(days) < 2:
        return 0.0
    logs = [log1p(x) for x in days]
    c = (len(logs) - 1) / 2
    return sum((i - c) * x for i, x in enumerate(logs)) / sum(
        (i - c) ** 2 for i in range(len(logs)))


def drift(games):
    rates = [log((sum(g["daily_visits"][-7:]) + 1) /
                 (sum(g["daily_visits"][-14:-7]) + 1)) / 7 for g in games
             if g.get("days_since_release", 0) >= 28
             and g.get("visits", 0) >= 25000 and len(history(g)) == 14]
    return median(rates) if rates else 0.0


def features(g, drift):
    days = history(g)
    n = len(days)
    rate = mean(days[-3:]) if days else 0
    raw = trend(days)
    conf = min(1, max(0, n - 1) / 13)
    slope = max(-0.3, min(0.3, raw)) * 10 * conf
    logs = [log1p(x) for x in days]
    c = (n - 1) / 2
    avg = mean(logs) if logs else 0
    noise = sqrt(mean((x - avg - raw * (i - c)) ** 2
                      for i, x in enumerate(logs))) if logs else 0
    jump = max((b - a for a, b in zip(logs, logs[1:])), default=0) if len(logs) >= 4 else 0
    fav = min(0.1, g.get("favorites", 0) / max(1, g["visits"])) * 20
    session = min(25, g.get("avg_session_min", 0)) / 15
    level = log((30 * rate + 1) / max(1, 100000 - g["visits"]))
    x = [level, slope,
         max(-0.3, min(0.3, trend(days[-7:]))) * 10 * conf,
         max(-0.3, min(0.3, trend(days[-3:]))) * 10 * conf,
         log((rate + 1) / (max(days, default=0) + 1)), fav, session,
         log1p(n), log1p(g.get("days_since_release", n)),
         drift * 50, 1 / max(1, n), slope * (fav + session) / 2,
         level * slope, max(0, noise - 0.2), max(0, jump - 0.8)]
    return x + [x[9] * x[i] for i in (0, 1, 5, 6, 10)]


def prob(x, model):
    means, scales, coef, _ = model
    z = coef[0] + sum(w * (v - m) / s for v, m, s, w in zip(x, means, scales, coef[1:]))
    return 1 / (1 + exp(-max(-40, min(40, z))))


def counts(ps):
    c = [1.0] + [0.0] * 10
    for p in ps:
        c = ([c[0] * (1 - p)] + [c[n] * (1 - p) + c[n - 1] * p for n in range(1, 10)] +
             [c[10] + c[9] * p])
    return c


def best(scores):
    k = 0
    for i in range(1, len(scores)):
        if scores[i] > scores[k] + 1e-12:
            k = i
    return k


def prefix(ps, allow_empty=True, count_bounds=(1, 10)):
    tails = [counts(ps[:i] + ps[i + 1:]) for i in range(min(10, len(ps)))]
    scores = [prod(1 - p for p in ps) if allow_empty else -1.0]
    for k in range(1, len(tails) + 1):
        scores.append(sum(DCG[i] * ps[i] * sum(
            mass / IDEAL[max(k, min(10, n + 1))]
            for n, mass in enumerate(tails[i])
            if count_bounds[0] <= min(10, n + 1) <= count_bounds[1]) for i in range(k)))
    return best(scores)


def sparse(ps):
    width = min(3, len(ps))
    if not width:
        return 0
    tail = counts(ps[width:])
    scores = [0.0] * width
    for mask in range(1 << width):
        bits = [(mask >> i) & 1 for i in range(width)]
        mass = prod(p if bit else 1 - p for bit, p in zip(bits, ps))
        hits, earned = sum(bits), 0.0
        for i, bit in enumerate(bits):
            earned += bit * DCG[i]
            for n, p in enumerate(tail):
                ideal = IDEAL[max(i + 1, min(10, hits + n))]
                scores[i] += mass * p * sum(earned + 1e-12 >= bar * ideal for bar in (0.4, 0.6))
    return best(scores) + 1


def rank(data, model=None):
    games = data.get("games", [])
    pool = [g for g in games if isinstance(g.get("id"), str)
            and 0 <= g.get("visits", 25000) < 25000 and history(g)]
    if not pool:
        return []
    if all(len(g.get("daily_visits", [])) <= 7 for g in games):
        cost, gid = min(
            (-(g["visits"] + 30 * mean(history(g)[-3:]) *
               exp(max(-2, min(2.5, 14 * trend(history(g)))))), g["id"])
            for g in pool)
        return [gid] if cost <= -100000 else []
    if model is None:
        model = json.loads(Path(__file__).with_name("weights.json").read_text())
    d = drift(games)
    if d < model[3]:
        return []
    ranked = sorted((-prob(features(g, d), model), g["id"]) for g in pool)
    ps = [-cost for cost, _ in ranked]
    n = sum(ps)
    k = sparse(ps) if n <= 3 else prefix(ps, False, (4, 8) if n < 8 else (1, 10))
    return [gid for _, gid in ranked[:k]]


def run(src, dst):
    dst.mkdir(parents=True, exist_ok=True)
    for path in sorted(src.glob("*.in")):
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        (dst / (path.stem + ".out")).write_text(
            json.dumps({"ranked": rank(data)}, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) not in (1, 3):
        raise SystemExit("usage: main.py [input_directory output_directory]")
    run(*map(Path, sys.argv[1:] or ("/input", "/output")))
