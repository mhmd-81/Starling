import argparse
from datetime import datetime
from uuid import uuid4
import pandas as pd
from starling.data_load import load_channel
from starling.model_factory import METHODS
from starling.adaptive_strategy import STRATEGIES
from starling.strategy_tracking import tracked_strategy


def main():
    p = argparse.ArgumentParser(description='Extended Starling experiments')
    p.add_argument('--methods', nargs='+', choices=METHODS, default=list(METHODS))
    p.add_argument('--strategies', nargs='+', choices=STRATEGIES, default=list(STRATEGIES))
    p.add_argument('--channels', nargs='*')
    p.add_argument('--data-dir', default='data')
    p.add_argument('--tracking-uri', default='sqlite:///mlflow.db')
    p.add_argument('--experiment', default='starling-strategies')
    p.add_argument('--registry', choices=['none','initial_final','all'], default='initial_final')
    for name, default in [('q',.99),('fit-frac',.8),('bank-limit',.15),('bank-flag-frac',.2)]:
        p.add_argument('--'+name, type=float, default=default)
    for name, default in [('window',101),('lag',32),('W',500),('K',250),('mask-size',4),
                          ('forest-window',64),('mlp-max-iter',100),('persistence',2)]:
        p.add_argument('--'+name, type=int, default=default)
    p.add_argument('--delta', type=float)
    p.add_argument('--max-flag-frac', type=float)
    a = vars(p.parse_args()); methods=a.pop('methods'); strategies=a.pop('strategies')
    channels=a.pop('channels'); data=a.pop('data_dir')
    if not channels or channels==['all']:
        channels=sorted(pd.read_csv(f'{data}/labeled_anomalies.csv').chan_id.unique())
    batch=datetime.now().strftime('%Y%m%d-%H%M%S')+'-'+uuid4().hex[:8]
    print(f'batch {batch}: {len(channels)} channels x {len(methods)} methods x {len(strategies)} strategies', flush=True)
    failed=0
    for ch in channels:
        for method in methods:
            for strategy in strategies:
                try:
                    train,test,intervals=load_channel(ch,data)
                    m=tracked_strategy(train,test,intervals,ch,method,strategy,batch,**a)
                    print(f'{ch} {method} {strategy} f1={m["f1"]:.3f} refits={m["n_refits"]} reuses={m["n_reuses"]}',flush=True)
                except Exception as e:
                    failed+=1; print(f'{ch} {method} {strategy} FAILED: {e}',flush=True)
    print(f'done. batch_id={batch} | failed: {failed}',flush=True)
    return int(failed>0)


if __name__=='__main__':
    raise SystemExit(main())
