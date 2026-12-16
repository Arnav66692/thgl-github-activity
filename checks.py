"""Exercise the production replay and sampler guards with invented tiny data."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from metrics import metric
from prepare import N, check_batch


def exercise(tmp, edges, reverse_candidates=False):
    root = tmp/'work'
    np.array(edges, dtype='<u4').tofile(root/'edges.bin')
    neg = np.tile(np.arange(3,23,dtype='<u4'), (len(edges)-1, 1))
    neg[1] = np.arange(23,43)
    if reverse_candidates:
        neg = neg[:, ::-1]
    neg.tofile(root/'val.neg')
    executable = str(Path('work/replay').resolve())
    data = subprocess.check_output([executable, 'sample', '1', str(len(edges)-1),
                                    '0', '1', '17'], cwd=tmp)
    return np.frombuffer(data,dtype='<f4').reshape(-1,21,121)


def checks():
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        (tmp/'work').mkdir()
        types = np.full(N,3,dtype='u1')
        types[0], types[2], types[23:43] = 2, 1, 1
        types.tofile(tmp/'work/types.bin')
        # A user and PR open together, then close a second later.
        es = [[9, 0, 44, 3], [10,0,1,3], [10,1,2,4], [11,0,1,5], [12,1,2,6]]
        a = exercise(tmp,es)
        assert a[0,0,7] == a[1,0,3] == 0   # candidate, then head still unseen
        assert a[2,0,13] == a[2,0,18] == a[2,0,60] == 1  # prior pair, author, repo path
        assert a[3,0,17] == 1
        b = exercise(tmp, [es[0],es[2],es[1],*es[3:]])
        assert np.array_equal(a[:,0], b[[1,0,2,3],0])
        assert np.array_equal(a[2:],b[2:])
        c = exercise(tmp,es, True)
        assert np.array_equal(a[:,1:],c[:,1:][:,::-1])
        # A known item as either positive or candidate at the same instant.
        peers = [[9,0,3,3],[10,0,1,5],[10,0,3,5]]
        d = exercise(tmp,peers)
        assert np.array_equal(d[0,1],d[1,0])
        # Mutating a future endpoint cannot alter earlier predictions.
        alt = exercise(tmp,[*es[:-1],[12,1,27,6]])
        assert np.array_equal(a[:3],alt[:3])

    examples = np.array([[10,0,1,5]])
    for wrong in [np.arange(1,21), np.full(20,3), np.arange(5,25)]:
        try:
            check_batch(examples, wrong[None], types)
        except ValueError:
            continue
        raise AssertionError('invalid candidate set accepted')
    check_batch(examples, np.arange(3,23)[None], types)
    values = np.zeros((3,21))
    values[0,0] = 1
    values[1,0] = -1
    result, rr = metric(values)
    np.testing.assert_allclose(rr,[1,1/21,1/11])
    print('Passed temporal grouping, memory, permutation, prefix, candidate and tie checks',result)


if __name__ == '__main__':
    checks()
