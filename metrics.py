"""TGB evaluator with a separate midrank implementation."""
import json
from pathlib import Path
import numpy as np
from tgb.linkproppred.evaluate import Evaluator

W = Path('work')
EV = Evaluator('thgl-github')


def metric(scores):
    assert scores.shape[1] == 21 and np.isfinite(scores).all()
    p, n = scores[:, 0], scores[:, 1:]
    raw = EV.eval(dict(y_pred_pos=p, y_pred_neg=n, eval_metric=['mrr']))['mrr']
    ranks = 1 + (n > p[:, None]).sum(1) + .5 * (n == p[:, None]).sum(1)
    rr = 1. / ranks
    assert abs(rr.mean()-raw) < 2e-6
    return dict(mrr=float(raw), parity=float(rr.mean()), count=len(scores)), rr


def sizes():
    return json.loads((W/'split.json').read_text())['sizes']


if __name__ == '__main__':
    train, val, _ = sizes()
    x = np.fromfile(W/'baseline.bin', dtype='u1').reshape(val, 21)
    edges = np.memmap(W/'edges.bin', mode='r', dtype='<u4', shape=(train+val, 4))
    rel = edges[train:, 3]
    out, rr = metric(x)
    out['by_rel'] = (np.bincount(rel,rr)/np.bincount(rel)).tolist()
    print(json.dumps(out))
