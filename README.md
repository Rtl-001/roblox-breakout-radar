# Undervisited Radar

An offline Python 3.13 program using only the standard library. It reads Roblox
game snapshots from `/input/*.in` and writes ranked breakout predictions to
corresponding `/output/*.out` files.

Run from the repository directory:

```sh
python3 main.py [input_dir output_dir]
```

Omit both directory arguments to use `/input` and `/output`.

The model uses L2-regularized logistic regression over 15 features, fitted on
the public practice snapshots. A platform-drift gate returns an empty shortlist
for predicted no-breakout weeks. Adaptive shortlist length maximizes expected
score over ranked candidate prefixes, selecting at most ten games.

Repository files:

- `main.py`: prediction logic and snapshot file input/output.
- `weights.json`: fitted model parameters and platform-drift threshold.
- `train.py`: model fitting and leave-one-week-out validation.
- `eval.py`: baseline and model evaluation with the official checker.
- `test_main.py`: protocol, prediction, determinism, and resource tests.
- `REPORT.md`: detailed approach, evaluation results, and known limitations.
