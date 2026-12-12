import numpy as np
from starling.evaluation import point_metrics, auc_score, event_metrics, count_segments


def evaluate_stream(out, intervals):
    truth = np.zeros(len(out['pred']), bool)
    for s, e in intervals:
        truth[s:e+1] = True
    valid = np.isfinite(out['scores'])
    events = event_metrics(out['pred'], intervals)
    for event in events:
        if event['delay'] is not None:
            event['delay'] += out['delay']
    return dict(point=point_metrics(out['pred'], truth, valid),
                auc=auc_score(out['scores'], truth, valid), events=events,
                false_alarm_segments=count_segments(out['pred'] & ~truth),
                coverage=float(valid.mean()))
