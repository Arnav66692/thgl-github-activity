"""Score one or more frozen candidate functions, using the original double scores."""
import argparse
import json
import statistics
from pathlib import Path

import numpy as np

from metrics import W, metric, sizes


def summarize(path, runs, split):
    n = {'val': sizes()[1], 'test': sizes()[2]}.get(split)
    x = np.memmap(path, dtype='<f8', mode='r').reshape(-1, 21, runs)
    assert n is None or n == len(x)
    summaries = []
    for i in range(runs):
        col = np.ascontiguousarray(x[:, :, i])
        result, rr = metric(col)
        if split != 'test':
            result['blocks'] = [float(q.mean()) for q in np.array_split(rr, 4)]
        summaries.append(result)
    scores = [r['mrr'] for r in summaries]
    output = dict(split=split, results=summaries, mean=statistics.mean(scores),
                  sd=statistics.stdev(scores) if runs>1 else None)
    print(json.dumps(output), flush=True)
    return output


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['sample', 'val', 'test'])
    p.add_argument('runs', type=int)
    args = p.parse_args()
    if args.split == 'test':
        assert args.runs == 5 and Path('FREEZE.sha256').exists()
    summarize(W/'scores.f64', args.runs, args.split)
