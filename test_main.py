"""Small contract checks: python3 -B -m unittest -v."""

import ast
import copy
import itertools
import json
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
import unittest

from eval import ROOT, limits, score
from main import best_prefix, features, rank


class RankingContract(unittest.TestCase):
    def test_prefix_length_uses_expected_score(self):
        self.assertEqual(best_prefix([]), 0)
        self.assertEqual(best_prefix([0.95, 0.9, 0.01]), 2)
        self.assertEqual(best_prefix([0.01, 0.01, 0.01]), 0)
        self.assertEqual(best_prefix([0.95] * 15), 10)
        self.assertEqual(best_prefix([0.01, 0.009], allow_empty=False), 1)

    def test_prerelease_zeros_are_not_growth(self):
        game = {"id": "new", "visits": 1800, "favorites": 90,
                "avg_session_min": 10, "days_since_release": 3,
                "daily_visits": [600, 600, 600]}
        padded = dict(game, daily_visits=[0] * 11 + game["daily_visits"])
        self.assertEqual(features(game, 0), features(padded, 0))

    def test_empty_and_ineligible_snapshots(self):
        self.assertEqual(rank({"games": []}), [])
        self.assertEqual(rank({"games": [{"id": "large", "visits": 25000}]}), [])
        boundary = {"id": "boundary", "visits": 25000, "favorites": 1500,
                    "avg_session_min": 15, "days_since_release": 30,
                    "daily_visits": [500] * 14}
        self.assertEqual(rank({"games": [boundary]}), [])

    def test_expected_score_matches_exhaustive_outcomes(self):
        probabilities = [0.8, 0.45, 0.2, 0.03]
        expected = [0.0] * 5
        for bits in itertools.product((0, 1), repeat=4):
            likelihood = 1.0
            for bit, p in zip(bits, probabilities):
                likelihood *= p if bit else 1 - p
            truth = {str(i) for i, bit in enumerate(bits) if bit}
            for length in range(5):
                expected[length] += likelihood * score([str(i) for i in range(length)], truth)
        self.assertEqual(best_prefix(probabilities), max(range(5), key=expected.__getitem__))

    def test_file_protocol_with_closed_stdin_and_bom(self):
        snapshot = {"games": [{"id": "rise", "visits": 9000,
                               "daily_visits": [160, 250, 350, 500, 700, 1100, 1600]}]}
        with tempfile.TemporaryDirectory(prefix=".test-", dir=ROOT) as temporary:
            work = Path(temporary)
            inputs, outputs = work / "input", work / "output"
            inputs.mkdir()
            (inputs / "a.in").write_text("\ufeff" + json.dumps(snapshot), encoding="utf-8")
            (inputs / "b.in").write_text('{"games":[]}', encoding="utf-8")
            result = subprocess.run([sys.executable, "-B", str(ROOT / "main.py"),
                                     str(inputs), str(outputs)], stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=2, check=True, preexec_fn=limits)
            self.assertEqual(result.stdout, b"")
            self.assertEqual(json.loads((outputs / "a.out").read_text()), {"ranked": ["rise"]})
            self.assertEqual(json.loads((outputs / "b.out").read_text()), {"ranked": []})

    def test_largest_snapshot_under_resource_limits(self):
        game = {"name": "Synthetic game", "creator": "Synthetic creator",
                "visits": 14000, "favorites": 1000, "avg_session_min": 18,
                "days_since_release": 30, "daily_visits": [100 + 40 * i for i in range(14)]}
        games = [dict(game, id=f"g{90000000 + i}") for i in range(340)]
        with tempfile.TemporaryDirectory(prefix=".test-", dir=ROOT) as temporary:
            work = Path(temporary)
            inputs, outputs = work / "input", work / "output"
            inputs.mkdir()
            (inputs / "max.in").write_text(json.dumps({"snapshot_date": "2000-01-01", "games": games}))
            started = time.perf_counter()
            subprocess.run([sys.executable, "-B", str(ROOT / "main.py"),
                            str(inputs), str(outputs)], stdin=subprocess.DEVNULL,
                           capture_output=True, timeout=2, check=True, preexec_fn=limits)
            elapsed = time.perf_counter() - started
            picks = json.loads((outputs / "max.out").read_text())["ranked"]
            self.assertLessEqual(len(picks), 10)
            self.assertEqual(len(set(picks)), len(picks))
            self.assertTrue(set(picks) <= {g["id"] for g in games})
            peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            print(f"340-candidate probe: {elapsed:.4f}s, child peak <= {peak} KiB", flush=True)

    def test_ties_and_input_order_preserve_legal_top_ten(self):
        game = {"visits": 14000, "favorites": 1000, "avg_session_min": 18,
                "days_since_release": 30, "daily_visits": [500] * 14}
        games = [dict(game, id=f"candidate{i:02d}") for i in range(15)]
        size = len(features(games[0], 0))
        certain = {"mean": [0] * size, "scale": [1] * size,
                   "coef": [20] + [0] * size, "none_below": -1}
        expected = [g["id"] for g in games[:10]]
        self.assertEqual(rank({"games": games}, certain), expected)
        self.assertEqual(rank({"games": list(reversed(games))}, certain), expected)

    def test_python_313_syntax(self):
        for path in ROOT.glob("*.py"):
            ast.parse(path.read_text(), filename=str(path), feature_version=(3, 13))

    def test_short_history_missing_creator_and_no_id_signal(self):
        growing = {"id": "small", "visits": 9000, "favorites": 800,
                   "avg_session_min": 12, "days_since_release": 12,
                   "daily_visits": [160, 250, 350, 500, 700, 1100, 1600]}
        snapshot = {"games": [growing, {"id": "large", "visits": 50000}]}
        self.assertEqual(rank(snapshot), ["small"])
        renamed = copy.deepcopy(snapshot)
        renamed["games"][0]["id"] = "unseen"
        renamed["games"][0]["name"] = "Arbitrary"
        renamed["snapshot_date"] = "1900-01-01"
        self.assertEqual(rank(renamed), ["unseen"])

    def test_weak_short_history_abstains(self):
        snapshot = {"games": [{"id": "flat", "visits": 9000, "favorites": 10,
                               "avg_session_min": 2, "days_since_release": 20,
                               "daily_visits": [50] * 7}]}
        self.assertEqual(rank(snapshot), [])


def mutation_check():
    source = (ROOT / "main.py").read_text()
    original = '0 <= g.get("visits", 25000) < 25000'
    assert source.count(original) == 1
    namespace = {"__name__": "mutant", "__file__": str(ROOT / "main.py")}
    exec(compile(source.replace(original, original.replace("< 25000", "<= 25000")),
                 "<in-memory boundary mutation>", "exec"), namespace)
    globals()["rank"] = namespace["rank"]
    result = unittest.TestResult()
    RankingContract("test_empty_and_ineligible_snapshots").run(result)
    assert len(result.failures) == 1 and not result.errors, "boundary mutation survived"
    print("in-memory visits-threshold mutation killed by boundary contract")


if __name__ == "__main__":
    if sys.argv[1:] == ["--mutation-check"]:
        mutation_check()
    else:
        unittest.main()
