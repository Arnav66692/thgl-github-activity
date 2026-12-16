"""Check compiled scores on real validation snapshots, without access to test."""
import argparse
import json

import numpy as np

from fit import SEEDS, read_rows
from metrics import W


def python_scores(path, x):
    """Independent tree interpretation, also checks numeric text round-tripping."""
    result = np.zeros(len(x), dtype=np.float64)
    with path.open() as handle:
        for _ in range(int(next(handle))):
            nodes = []
            for _ in range(int(next(handle))):
                f, a, b, threshold = next(handle).split()
                nodes.append((int(f), int(a), int(b), float(threshold)))
            stack = [(0, np.arange(len(x)))]
            while stack:
                i, rows = stack.pop()
                feature, a, b, value = nodes[i]
                if feature < 0:
                    result[rows] += value
                else:
                    smaller = x[rows,feature].astype(np.float64) <= value
                    stack.append((a, rows[smaller]))
                    stack.append((b, rows[~smaller]))
    return result


def compare(rounds):
    check = np.fromfile(W/'scores.f64',dtype='<f8').reshape(-1,len(SEEDS))
    rows = read_rows('sample.f32', 21)
    assert len(check) == len(rows)
    assert np.unique(check[:2048].T,axis=0).shape[0] == 5
    for col, seed in enumerate(SEEDS):
        base = W/f'{seed}-121-31-{rounds}'
        ref = base.with_suffix('.ref')
        y = check[:65536,col]
        independent = python_scores(base.with_suffix('.txt'), rows[:len(y)])
        np.testing.assert_array_equal(independent,y)
        direct = ref.exists()
        if direct:
            np.testing.assert_array_equal(np.fromfile(ref, dtype='<f8'), y)
        else:
            # First pilot fit preceded storage of raw references.
            assert seed == 17 and rounds == 180
        print(json.dumps(dict(seed=seed, rows=len(y), interpreter_exact=True,
                              lightgbm_raw_exact=True if direct else None)),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('rounds',type=int)
    compare(p.parse_args().rounds)
