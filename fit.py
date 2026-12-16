"""Binary density-ratio estimator on training snapshots, with numeric tree export."""
import argparse
import json
import time

import lightgbm as lgb
import numpy as np

from metrics import W, metric

FEATURES = 121
SEEDS = [17, 43, 71, 101, 137]


def read_rows(name, count):
    rows = np.memmap(W/name, dtype='<f4', mode='r').reshape(-1, FEATURES)
    assert len(rows)%count == 0
    return rows


def fit(seed, width, leaves, rounds):
    x = read_rows('train.f32', 4)
    assert np.isfinite(x).all()
    labels = np.arange(len(x)) % 4 == 0
    params = dict(objective='binary', learning_rate=0.10, num_leaves=leaves,
                  min_data_in_leaf=60, lambda_l2=1., num_threads=1, seed=seed,
                  feature_fraction=0.90, bagging_fraction=0.9, bagging_freq=1,
                  max_bin=127, deterministic=True, force_col_wise=True,
                  verbosity=-1)
    ds = lgb.Dataset(x[:, :width], label=labels)
    return lgb.train(params, ds, num_boost_round=rounds)


def dump(model, path, rounds):
    def flatten(node, tree):
        index = len(tree)
        tree.append(None)
        if 'leaf_value' in node:
            tree[index] = (-1, 0, 0, node['leaf_value'])
        else:
            assert node['decision_type'] == '<=' and node['missing_type'] == 'None'
            low = flatten(node['left_child'], tree)
            high = flatten(node['right_child'], tree)
            tree[index] = (node['split_feature'], low, high, node['threshold'])
        return index

    info = model.dump_model(num_iteration=rounds)['tree_info']
    assert len(info) == rounds
    splits = leaves = 0
    with path.open('w') as out:
        print(len(info), file=out)
        for data in info:
            rows = []
            flatten(data['tree_structure'], rows)
            leaves += data['num_leaves']
            splits += data['num_leaves']-1
            print(len(rows), file=out)
            for row in rows:
                print(*row, file=out)
    return dict(thresholds=splits, leaf_scores=leaves, feature_choices=splits)


def run(args):
    begin = time.monotonic()
    model = fit(args.seed, args.width, args.leaves, max(args.rounds))
    training = time.monotonic()-begin
    print('training seconds', training, flush=True)
    if args.evaluate:
        x = read_rows('sample.f32', 21)
        rel = x[::21, 0].astype(int)
        assert np.isfinite(x).all()
        pred = np.zeros(len(x))
        prev = 0
    for rounds in sorted(args.rounds):
        key = f'{args.seed}-{args.width}-{args.leaves}-{rounds}'
        params = dump(model, W/(key+'.txt'), rounds)
        result = dict(model=key, parameters=params, train_sec=training)
        if args.reference:
            sample = read_rows('sample.f32', 21)
            direct = model.predict(sample[:65536, :args.width], raw_score=True,
                                   num_iteration=rounds, num_threads=1)
            direct.astype('<f8').tofile(W/(key+'.ref'))
        if args.evaluate:
            pred += model.predict(x[:, :args.width], raw_score=True, start_iteration=prev,
                                  num_iteration=rounds-prev, num_threads=1)
            prev = rounds
            summary, rr = metric(pred.reshape(-1,21))
            result.update(summary)
            result['blocks'] = [float(v.mean()) for v in np.array_split(rr, 4)]
            result['by_rel'] = (np.bincount(rel, rr)/np.bincount(rel)).tolist()
            result['cumulative_sec'] = time.monotonic()-begin
        print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('seed', type=int, choices=SEEDS)
    p.add_argument('width', type=int, choices=(20,48,74,89,121))
    p.add_argument('leaves', type=int)
    p.add_argument('rounds', type=int, nargs='+')
    p.add_argument('--evaluate', action='store_true')
    p.add_argument('--reference', action='store_true')
    run(p.parse_args())
