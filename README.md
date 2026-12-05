# Undervisited Radar

An offline Python 3.13 program using only the standard library. It reads Roblox
game snapshots from `/input/*.in` and writes ranked breakout predictions to
corresponding `/output/*.out` files.

Run from the repository directory:

```sh
python3 main.py [input_dir output_dir]
```

Omit both directory arguments to use `/input` and `/output`.

The model uses L2-regularized logistic regression over 20 features, fitted on
the public practice snapshots. A platform-drift gate returns an empty shortlist
for predicted no-breakout weeks. Sparse shortlists maximize the probability of
clearing score bars; other shortlists use expected score with a week-count prior,
selecting at most ten games.

The repository contains only `main.py`, `weights.json`, `LICENSE`, and `README.md`.
