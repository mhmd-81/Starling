import argparse
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

# comparison families, as fixed in PROTOCOL.md: (arm, reference arm)
FAMILIES = {
    "main": [("drift", "static"), ("periodic", "static"), ("drift", "periodic")],
    "guard": [("drift_guard", "static"), ("periodic_guard", "static"), ("drift_guard", "periodic_guard")],
    "ablation": [("periodic_guard", "periodic"), ("drift_guard", "drift")],
}
RENAME = {"tags.arm": "arm", "params.method": "method", "params.chan_id": "chan", "metrics.f1": "f1",
          "metrics.fpr": "fpr", "metrics.recall": "recall", "metrics.precision": "precision",
          "metrics.threshold": "threshold", "metrics.mean_event_coverage": "coverage", "metrics.n_refits": "n_refits"}


def load_runs(experiment, channel_set, tracking_uri="sqlite:///mlflow.db"):
    """Finished runs of the most recent complete batch of one channel set."""
    if channel_set == "both":     # pooled replication: development + held-out (secondary analysis)
        return pd.concat([load_runs(experiment, c, tracking_uri) for c in ("dev", "heldout")], ignore_index=True)
    mlflow.set_tracking_uri(tracking_uri)
    df = mlflow.search_runs(experiment_names=[experiment])
    df = df[(df["status"] == "FINISHED") & (df["tags.channel_set"] == channel_set)]
    if df.empty:
        raise SystemExit(f"no finished runs for channel set '{channel_set}' in '{experiment}'")
    sizes = df.groupby("tags.batch_id").size()
    chosen = sorted(b for b, n in sizes.items() if n == sizes.max())[-1]
    print("batches (runs):", sizes.to_dict(), "-> using", chosen)
    d = df[df["tags.batch_id"] == chosen].rename(columns=RENAME)
    d = d[list(RENAME.values())].copy()
    n_arm, n_meth, n_chan = d["arm"].nunique(), d["method"].nunique(), d["chan"].nunique()
    print(f"arms={n_arm} methods={n_meth} channels={n_chan} runs={len(d)} (full grid would be {n_arm * n_meth * n_chan})")
    return d


def summary(d):
    g = d.groupby(["method", "arm"])
    return g.agg(channels=("chan", "nunique"), median_f1=("f1", "median"), mean_f1=("f1", "mean"),
                 median_recall=("recall", "median"), median_fpr=("fpr", "median"),
                 share_fpr_over_5pct=("fpr", lambda s: (s > 0.05).mean()),
                 median_coverage=("coverage", "median"), median_refits=("n_refits", "median")).round(3)


def holm(ps):
    ps = np.asarray(ps, float)
    adj = np.full(len(ps), np.nan)
    ok = np.where(~np.isnan(ps))[0]
    running = 0.0
    for rank, i in enumerate(sorted(ok, key=lambda j: ps[j])):
        running = max(running, (len(ok) - rank) * ps[i])
        adj[i] = min(1.0, running)
    return adj


def paired(d, method, arm, ref, subset, n_boot=2000, seed=0):
    wide = d[d["method"] == method].pivot(index="chan", columns="arm", values="f1")
    if subset == "threshold>0":
        thr = d[(d["method"] == method) & (d["arm"] == "static")].set_index("chan")["threshold"]
        wide = wide[wide.index.isin(thr[thr > 0].index)]
    x = (wide[arm] - wide[ref]).dropna()
    if len(x) == 0:
        return None
    nz = x[x != 0]
    p = wilcoxon(nz).pvalue if len(nz) > 0 else np.nan
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    lo, hi = np.percentile(np.median(x.to_numpy()[idx], axis=1), [2.5, 97.5])
    return {"method": method, "subset": subset, "comparison": f"{arm} vs {ref}", "n": len(x),
            "median_dF1": round(float(x.median()), 3), "ci95": f"[{lo:.3f}, {hi:.3f}]",
            "mean_dF1": round(float(x.mean()), 3), "improved": int((x > 0).sum()), "worsened": int((x < 0).sum()),
            "p_wilcoxon": p}


def paired_table(d):
    rows = []
    for family, pairs in FAMILIES.items():
        for method in sorted(d["method"].unique()):
            for subset in ["all", "threshold>0"]:
                block = [paired(d, method, a, r, subset) for a, r in pairs
                         if a in d["arm"].values and r in d["arm"].values]
                block = [b for b in block if b]
                adj = holm([b["p_wilcoxon"] for b in block])
                for b, pa in zip(block, adj):
                    b["family"], b["p_holm"] = family, pa
                    rows.append(b)
    out = pd.DataFrame(rows)
    for c in ["p_wilcoxon", "p_holm"]:
        out[c] = out[c].round(4)
    return out[["family", "method", "subset", "comparison", "n", "median_dF1", "ci95", "mean_dF1",
                "improved", "worsened", "p_wilcoxon", "p_holm"]]


def main(argv=None):
    ap = argparse.ArgumentParser(description="Paired analysis of the retraining experiment.")
    ap.add_argument("--channel-set", choices=["dev", "heldout", "both"], required=True)
    ap.add_argument("--experiment", default="starling-retraining")
    ap.add_argument("--tracking-uri", default="sqlite:///mlflow.db")
    ap.add_argument("--out", default="results")
    args = ap.parse_args(argv)

    d = load_runs(args.experiment, args.channel_set, args.tracking_uri)
    s, p = summary(d), paired_table(d)
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.max_rows", 200)
    print("\n=== Summary per method and arm ===\n", s.to_string())
    print("\n=== Paired differences in F1 (arm minus reference) ===\n", p.to_string(index=False))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    s.to_csv(out / f"{args.channel_set}_summary.csv")
    p.to_csv(out / f"{args.channel_set}_paired.csv", index=False)
    print(f"\nsaved to {out}/{args.channel_set}_summary.csv and {args.channel_set}_paired.csv")


if __name__ == "__main__":
    main()
