"""Convert official v1 data and materialize the released THG sampler's responses."""
import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from tgb.linkproppred.dataset import LinkPropPredDataset
from tgb.linkproppred.thg_negative_sampler import THGNegativeEdgeSampler

ROOT = Path('work')
ARCHIVE = ROOT / 'thgl-github.zip'
SHA = 'ddf6b00b011782df1dbe1285e310664aa457e03ff9ee57dd770ec3c14eb39e69'
N = 5856765
E = 17499577
K = 20


def require(condition, description):
    if not condition:
        raise ValueError(description)


def convert(z, split):
    """No test endpoints in the development output. Timestamps determine masks."""
    with z.open('thgl-github_edgelist.csv') as f:
        ts = pd.read_csv(f, usecols=['timestamp'], dtype=np.uint32).timestamp.to_numpy()
    require(len(ts) == E and np.all(ts[1:] >= ts[:-1]), 'edge count or time order')
    masks = LinkPropPredDataset.generate_splits(None, {'timestamps': ts})
    sizes = [int(x.sum()) for x in masks]
    train, val, test = sizes
    cuts = [int(ts[train-1]), int(ts[train+val-1])]
    require(sum(sizes) == E and ts[train] > cuts[0] and ts[train+val] > cuts[1],
            'timestamp boundary')
    print('Split sizes and inclusive cutoffs', sizes, cuts, flush=True)
    (ROOT / 'split.json').write_text(json.dumps(dict(sizes=sizes, cutoffs=cuts))+'\n')
    limit = train + val if split == 'val' else E
    with z.open('thgl-github_edgelist.csv') as f:
        edges = pd.read_csv(f, nrows=limit, dtype=np.uint32).to_numpy()
    require(np.array_equal(edges[:, 0], ts[:limit]), 'timestamp mismatch')
    require(edges[:, 3].max() < 14, 'unknown relation')
    # csv_to_thg_data maps endpoints consecutively in source-before-destination order.
    # Verify identity instead of assuming the raw IDs are already consecutive.
    ids = pd.unique(edges[:, 1:3].ravel())
    require(np.array_equal(ids, np.arange(len(ids))), 'first occurrence ID mapping')
    if split == 'test':
        require(len(ids) == N, 'full mapping size')
    with z.open('thgl-github_nodetype.csv') as f:
        mapping = pd.read_csv(f, dtype=np.uint32).to_numpy()
    require(len(mapping) == N and mapping[:, 0].max() < N and mapping[:, 1].max() < 4,
            'node type bounds')
    types = np.full(N, 255, dtype=np.uint8)
    types[mapping[:, 0]] = mapping[:, 1]
    require(types.max() < 4, 'incomplete types')
    if split == 'test':
        earlier = np.memmap(ROOT/'edges.bin', mode='r', dtype='<u4').reshape(-1,4)
        require(np.array_equal(earlier, edges[:train+val]), 'changed prefix')
        require(np.array_equal(types, np.fromfile(ROOT/'types.bin',dtype='u1')), 'changed types')
    else:
        types.tofile(ROOT / 'types.bin')
    edges.tofile(ROOT / ('edges.bin' if split == 'val' else 'test_edges.bin'))
    start = train if split == 'val' else train + val
    return edges[start:].copy(), types


def check_batch(batch, neg, types):
    require(neg.shape == (len(batch), K) and neg.min() >= 0 and neg.max() < N, 'shape/bounds')
    require(np.all(types[neg] == types[batch[:, 2], None]), 'negative type mismatch')
    require(np.all(neg != batch[:, 2, None]), 'positive in negatives')
    require(np.all(np.diff(np.sort(neg, axis=1), axis=1) > 0), 'duplicate negatives')


def negatives(z, split, edges, types):
    # Load one official dictionary at a time, directly from the authenticated archive.
    import pickle
    sampler = THGNegativeEdgeSampler('thgl-github', 0, N-1, types)
    with z.open(f'thgl-github_{split}_ns.pkl') as f:
        sampler.eval_set[split] = pickle.load(f)
    print(split, 'official keys', len(sampler.eval_set[split]), flush=True)
    # All simultaneous positives with the same query share this lookup. Checking
    # every positive against it therefore verifies the entire conflict set.
    with (ROOT / (split + '.neg')).open('wb') as output:
        for i in range(0, len(edges), 32768):
            batch = edges[i:i+32768].astype(np.int64)
            t, s, d, r = batch.T
            neg = np.asarray(sampler.query_batch(s, d, t, r, split_mode=split))
            check_batch(batch, neg, types)
            neg.astype('<u4').tofile(output)
    print(split, 'official queries verified', len(edges), flush=True)


def prepare(split):
    with ARCHIVE.open('rb') as f:
        require(hashlib.file_digest(f, 'sha256').hexdigest() == SHA, 'archive digest')
    with ZipFile(ARCHIVE) as z:
        edges, types = convert(z, split)
        negatives(z, split, edges, types)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('split', choices=['val', 'test'])
    args = p.parse_args()
    if args.split == 'test':
        require(Path('FREEZE.sha256').exists(), 'freeze before test')
    prepare(args.split)
