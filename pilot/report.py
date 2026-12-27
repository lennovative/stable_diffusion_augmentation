"""
Summarise the pilot and compare it with the go / no-go thresholds.

    python -m pilot.report --out pilot_output
"""

import argparse
import random
from pathlib import Path

from .common import CONDITIONS, read_csv

MIN_PROBLEM_RATE = 0.10     # inpaint_named must show at least this rate
MAX_RATIO = 0.5             # step2_combined / step2_inversion must be at most this


def rates(rows, ids, positive):
    """Share of images with an extra animal, per condition, over the given source images."""
    hits, totals = dict.fromkeys(CONDITIONS, 0), dict.fromkeys(CONDITIONS, 0)
    for i in ids:
        for r in rows.get(i, ()):
            totals[r["condition"]] += 1
            hits[r["condition"]] += positive(r)
    return {c: hits[c] / totals[c] if totals[c] else None for c in CONDITIONS}


def percentile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


def interval(samples):
    samples = [s for s in samples if s is not None]
    return (percentile(samples, 0.025), percentile(samples, 0.975)) if samples else None


def ratio(r):
    a, b = r["step2_combined"], r["step2_inversion"]
    return None if a is None or not b else a / b


def summarise(counts, n_boot=2000, seed=0, positive=lambda r: int(r["extra"]) > 0):
    """Rates with 95% intervals. Source images are resampled whole, as their edits are not independent."""
    grouped = {}
    for r in counts:
        if r["condition"] in CONDITIONS:
            grouped.setdefault(r["image_id"], []).append(r)
    ids = sorted(grouped)
    rng = random.Random(seed)
    boots = [rates(grouped, rng.choices(ids, k=len(ids)), positive) for _ in range(n_boot)]
    point = rates(grouped, ids, positive)
    return {
        "rates": point,
        "intervals": {c: interval([b[c] for b in boots]) for c in CONDITIONS},
        "ratio": ratio(point),
        "ratio_interval": interval([ratio(b) for b in boots]),
    }


def hand_check(labels, key, counts):
    """Compare the detector with the labels filled in by hand. None if nothing is filled in."""
    by_file = {r["file"]: r for r in counts if r["file"]}
    file_of = {k["name"]: k["file"] for k in key}
    checked = [(int(l["extra_animals"]) > 0, by_file[file_of[l["name"]]]) for l in labels if l["extra_animals"].strip()]
    if not checked:
        return None
    tp = sum(h and int(r["extra"]) > 0 for h, r in checked)
    fp = sum(not h and int(r["extra"]) > 0 for h, r in checked)
    fn = sum(h and int(r["extra"]) == 0 for h, r in checked)
    # Judging "reject" with the detector that does the rejecting would give 0% by construction.
    accepted = [h for h, r in checked if r["condition"] == "inpaint_named" and int(r["extra"]) == 0]
    return {
        "n": len(checked),
        "precision": tp / (tp + fp) if tp + fp else None,
        "recall": tp / (tp + fn) if tp + fn else None,
        "rates": {c: (sum(h for h, r in checked if r["condition"] == c), sum(r["condition"] == c for _, r in checked))
                  for c in CONDITIONS},
        "reject": (sum(accepted), len(accepted)),
    }


def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="pilot_output")
    args = parser.parse_args()
    out = Path(args.out)

    counts = read_csv(out / "counts.csv")
    edits = read_csv(out / "edits.csv")
    s = summarise(counts)

    print("Images with at least one extra animal, by the detector\n")
    print(f"{'condition':18s}{'rate':>8s}{'95% interval':>18s}{'labelled found':>16s}{'s/edit':>8s}")
    for c in CONDITIONS:
        group = [r for r in counts if r["condition"] == c]
        if not group:
            continue
        lo, hi = s["intervals"][c]
        kept = sum(int(r["kept"]) for r in group) / len(group)
        seconds = [float(e["seconds"]) for e in edits if e["condition"] == c]
        print(f"{c:18s}{pct(s['rates'][c]):>8s}{pct(lo) + ' - ' + pct(hi):>18s}{pct(kept):>16s}"
              f"{sum(seconds) / len(seconds):8.1f}")

    original = [int(r["extra"]) > 0 for r in counts if r["condition"] == "original"]
    if original:
        print(f"\nFalse alarms on unedited crops: {sum(original)} of {len(original)}")

    problem = s["rates"]["inpaint_named"]
    if problem is not None:
        cost = "no image passes" if problem == 1 else f"{1 / (1 - problem):.2f} edits per accepted image"
        print(f"Reject images with extra detections: {cost}")

    labels = out / "hand_check" / "labels.csv"
    h = hand_check(read_csv(labels), read_csv(out / "hand_check" / "key.csv"), counts) if labels.exists() else None
    if h is None:
        print("\nHand check: not filled in yet. The rates above depend on an unverified detector.")
    else:
        print(f"\nHand check on {h['n']} images: detector precision {pct(h['precision'])}, recall {pct(h['recall'])}")
        for c, (k, n) in h["rates"].items():
            if n:
                print(f"  {c:18s}{k} of {n} have an extra animal")
        k, n = h["reject"]
        if n:
            print(f"  {'reject':18s}{k} of {n} accepted images still have one")

    print("\nGo / no-go, by the detector")
    if problem is None or s["ratio"] is None:
        print("  Not decidable: a condition is missing, or step2_inversion shows no extra animals.")
        return
    lo, hi = s["ratio_interval"]
    print(f"  Extra animals in inpaint_named: {pct(problem)} (need at least {pct(MIN_PROBLEM_RATE)})"
          f" -> {'pass' if problem >= MIN_PROBLEM_RATE else 'fail'}")
    print(f"  step2_combined / step2_inversion: {s['ratio']:.2f}, 95% interval {lo:.2f} - {hi:.2f}"
          f" (need at most {MAX_RATIO}) -> {'pass' if s['ratio'] <= MAX_RATIO else 'fail'}")


if __name__ == "__main__":
    main()
