"""Starling demo: prints the key results. Run from the Starling/ folder:  python demo.py"""
from pathlib import Path

import pandas as pd

pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 100)
R = Path("results")


def head(title):
    print("\n" + "=" * 6, title, "=" * 6)


# 1. live run on the P-2 channel (about a second)
head("P-2, static baseline (live run)")
try:
    from starling.pipeline import run_channel

    rows = []
    for method in ["rolling_median", "linear"]:
        r = run_channel("P-2", method=method)
        p = r["point"]
        n = p["tp"] + p["fp"] + p["fn"] + p["tn"]
        rows.append({"scorer": method, "precision": p["precision"], "recall": p["recall"], "f1": p["f1"],
                     "fpr": p["fpr"], "auc": r["auc"], "accuracy": (p["tp"] + p["tn"]) / n,
                     "acc_if_never_flagging": (p["tn"] + p["fp"]) / n,
                     "events": f'{sum(e["detected"] for e in r["events"])}/{len(r["events"])}'})
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("(accuracy is shown only to illustrate it: a detector that never flags still scores acc_if_never_flagging)")
except Exception as e:
    print("skipped:", e)

# 2. baseline over all 81 labeled channels
head("Baseline on 81 labeled channels (per-channel results, static)")
try:
    b = pd.read_csv(R / "baseline_20261124-115708.csv")
    print(b.groupby("method")[["auc", "f1"]].agg(["median", "mean"]).round(3).to_string())
    wide = b.pivot(index="chan_id", columns="method", values="auc")
    print(f"linear AUC higher on {(wide.linear > wide.rolling_median).sum()} of {len(wide)} channels")
except Exception as e:
    print("skipped (results/baseline_20261124-115708.csv not found):", e)

# 3. retraining experiment on the 41 held-out channels
head("Retraining experiment, held-out channels: summary per scorer and arm")
print(pd.read_csv(R / "heldout_summary.csv").to_string(index=False))

head("Paired F1 differences, main comparisons, all channels (arm minus reference)")
p = pd.read_csv(R / "heldout_paired.csv")
cols = ["method", "comparison", "n", "median_dF1", "ci95", "mean_dF1", "improved", "worsened", "p_wilcoxon", "p_holm"]
print(p[(p.family == "main") & (p["subset"] == "all")][cols].to_string(index=False))

head("Conclusion")
print("No measurable benefit of drift-aware retraining over static training or periodic retraining on the 41 held-out\n"
      "channels (smallest Holm-adjusted p = 0.128). Drift-aware needed a median of 5 refits against 30 for periodic.")