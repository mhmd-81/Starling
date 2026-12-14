import argparse
import subprocess
import sys
from datetime import datetime

import pandas as pd

from starling.splits import dev_heldout
from starling.strategies import run_strategy
from starling.tracking import log_run

# arm name -> (strategy, contamination guard: skip a refit if more than this share of recent points was flagged)
ARMS = {
    "static": ("static", None),
    "periodic": ("periodic", None),
    "drift": ("drift", None),
    "periodic_guard": ("periodic", 0.10),
    "drift_guard": ("drift", 0.10),
}


def labeled_channels(data_dir="data"):
    labels = pd.read_csv(f"{data_dir}/labeled_anomalies.csv")
    return sorted(labels["chan_id"].unique())


def git_commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or "unknown"
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Retraining-strategy experiment, logged to MLflow.")
    ap.add_argument("--channel-set", choices=["dev", "heldout", "all"], default="dev")
    ap.add_argument("--channels", nargs="*", default=None, help="explicit channels instead of a set")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--methods", nargs="+", choices=["rolling_median", "linear"],
                    default=["rolling_median", "linear"])
    ap.add_argument("--q", type=float, default=0.99)
    ap.add_argument("--W", type=int, default=500)
    ap.add_argument("--K", type=int, default=250)
    ap.add_argument("--window", type=int, default=101)
    ap.add_argument("--lag", type=int, default=32)
    ap.add_argument("--fit-frac", type=float, default=0.8)
    ap.add_argument("--experiment", default="starling-retraining")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--confirm-frozen", action="store_true",
                    help="required for held-out channels: the configuration must be frozen first (PROTOCOL.md)")
    args = ap.parse_args(argv)

    everything = labeled_channels(args.data_dir)
    dev, heldout = dev_heldout(everything)
    if args.channels:
        channels, set_name = args.channels, "custom"
    else:
        channels = {"dev": dev, "heldout": heldout, "all": everything}[args.channel_set]
        set_name = args.channel_set
    if any(c in heldout for c in channels) and not args.confirm_frozen:
        sys.exit("refusing to run held-out channels without --confirm-frozen (see PROTOCOL.md)")

    batch_id = datetime.now().strftime("%Y%m%d-%H%M%S")
    commit = git_commit()
    total = len(args.arms) * len(args.methods) * len(channels)
    print(f"batch {batch_id} | commit {commit} | set {set_name} | {total} runs")

    failed, n = {}, 0
    for arm in args.arms:
        strategy, guard = ARMS[arm]
        for method in args.methods:
            for chan in channels:
                n += 1
                try:
                    r = run_strategy(chan, method=method, strategy=strategy, q=args.q,
                                     fit_frac=args.fit_frac, window=args.window, lag=args.lag,
                                     W=args.W, K=args.K, max_flag_frac=guard, data_dir=args.data_dir)
                    log_run(r, experiment=args.experiment, run_name=f"{arm}-{method}-{chan}",
                            tags={"batch_id": batch_id, "channel_set": set_name, "arm": arm, "git_commit": commit})
                    print(f"[{n}/{total}] {arm:14s} {method:15s} {chan:5s} f1={r['point']['f1']:.3f} refits={r['n_refits']}")
                except Exception as e:
                    failed[(arm, method, chan)] = str(e)[:80]
                    print(f"[{n}/{total}] {arm:14s} {method:15s} {chan:5s} FAILED: {failed[(arm, method, chan)]}")

    print(f"done. batch_id={batch_id} | failed: {len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
