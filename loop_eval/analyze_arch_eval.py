"""Paired held-out analysis for architecture-eval reports.

Reads ``{arm}_s{rng}.json`` reports produced by
``blue.training.architecture_compare eval`` and reports paired native-return
differences by Red regime with a paired bootstrap interval.

It is deliberately honest about the training-RNG count: with one training RNG
this is a *single-RNG descriptive* screen, not confirmation of a robust win. It
does not pool independent evaluation seeds as independent trained models.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ARMS = ("set", "fixed", "hybrid")
REDS = ("discovery", "finite")
COMPARISONS = {
    "fixed_minus_lancer": ("fixed", "learned", "fixed", "strict_lancer"),
    "set_minus_lancer": ("set", "learned", "set", "strict_lancer"),
    "hybrid_minus_lancer": ("hybrid", "learned", "hybrid", "strict_lancer"),
    "fixed_minus_untrained": ("fixed", "learned", "fixed", "untrained"),
    "set_minus_untrained": ("set", "learned", "set", "untrained"),
    "hybrid_minus_untrained": ("hybrid", "learned", "hybrid", "untrained"),
    "hybrid_minus_fixed": ("hybrid", "learned", "fixed", "learned"),
    "fixed_minus_set": ("fixed", "learned", "set", "learned"),
    "hybrid_minus_set": ("hybrid", "learned", "set", "learned"),
}


def discover(base: Path) -> dict[tuple[str, int], dict]:
    cells = {}
    for path in sorted((base / "evaluations").glob("*_s*.json")):
        stem = path.stem
        arm, _, rng = stem.rpartition("_s")
        if arm not in ARMS or not rng.isdigit():
            continue
        report = json.loads(path.read_text())
        if report.get("claim") != "pilot descriptive only":
            raise ValueError(f"unexpected report claim in {path}")
        cells[(arm, int(rng))] = report
    if not cells:
        raise FileNotFoundError(f"no architecture-eval reports under {base}/evaluations")
    return cells


def _seeds(report: dict) -> list[int]:
    return [int(s) for s in report["eval_seeds"]]


def _deltas(cells, aa, pa, ab, pb, red, rngs, seeds):
    out = []
    for rng in rngs:
        ra = cells[(aa, rng)]["results"][red][pa]
        rb = cells[(ab, rng)]["results"][red][pb]
        out.extend(ra[str(s)]["return"] - rb[str(s)]["return"] for s in seeds)
    return np.asarray(out, dtype=np.float64)


def summarize(x: np.ndarray) -> dict:
    sx = np.sort(x)
    trim = int(len(sx) * 0.25)
    iqm = sx[trim:len(sx) - trim].mean() if trim else sx.mean()
    return {"n": int(len(x)), "mean": float(x.mean()),
            "median": float(np.median(x)), "iqm": float(iqm),
            "win_fraction": float((x > 0).mean()),
            "p10": float(np.quantile(x, 0.10)),
            "p90": float(np.quantile(x, 0.90))}


def bootstrap(x: np.ndarray, reps: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(x), size=(reps, len(x)))
    means = x[ix].mean(axis=1)
    return [float(v) for v in np.quantile(means, [0.025, 0.975])]


def analyze(base: Path, reps: int = 10000, seed: int = 20261025) -> dict:
    cells = discover(base)
    rngs = sorted({rng for _, rng in cells})
    seeds = _seeds(next(iter(cells.values())))
    for key, report in cells.items():
        if _seeds(report) != seeds:
            raise ValueError(f"evaluation seed mismatch in {key}")
    report = {
        "claim": ("single-training-RNG descriptive screen; not confirmation"
                  if len(rngs) == 1 else
                  "multi-training-RNG descriptive screen; not confirmation"),
        "training_rngs": rngs,
        "evaluation_seeds": seeds,
        "bootstrap": {"reps": reps, "seed": seed,
                      "unit": "paired evaluation seed within Red"},
        "comparisons": {},
    }
    for name, (aa, pa, ab, pb) in COMPARISONS.items():
        if not all((aa, rng) in cells and (ab, rng) in cells for rng in rngs):
            continue
        item = {"by_red": {}, "macro_by_red": None}
        macro = []
        for red in REDS:
            d = _deltas(cells, aa, pa, ab, pb, red, rngs, seeds)
            item["by_red"][red] = {**summarize(d),
                                   "bootstrap_95": bootstrap(d, reps, seed)}
            macro.append(float(d.mean()))
        item["macro_mean"] = float(np.mean(macro))
        report["comparisons"][name] = item
    return report


def _fmt(name: str, item: dict) -> str:
    d = item["by_red"]["discovery"]
    f = item["by_red"]["finite"]
    return (f"{name:24s} macro={item['macro_mean']:+7.2f} | "
            f"disc {d['mean']:+7.2f} [{d['bootstrap_95'][0]:+.1f},"
            f"{d['bootstrap_95'][1]:+.1f}] win {d['win_fraction']:.2f} | "
            f"finite {f['mean']:+7.2f} [{f['bootstrap_95'][0]:+.1f},"
            f"{f['bootstrap_95'][1]:+.1f}] win {f['win_fraction']:.2f}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="blue/results/architecture_gate_ablation_v1")
    p.add_argument("--out", default=None)
    p.add_argument("--bootstrap-reps", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20261025)
    args = p.parse_args(argv)
    base = Path(args.base)
    report = analyze(base, args.bootstrap_reps, args.seed)
    out = Path(args.out) if args.out else base / "analysis_heldout.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"{report['claim']} (training RNGs: {report['training_rngs']})")
    print(out)
    for name, item in report["comparisons"].items():
        print(_fmt(name, item))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
