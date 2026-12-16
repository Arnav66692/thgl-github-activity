"""Check the frozen public source, reported per-run aggregates and optional reproductions."""
import argparse
from hashlib import sha256
import json
from math import fsum, isclose, isfinite, sqrt
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FREEZE = 'ef5faa4931d5f98b870f1d08d24a5db314dbddd6ee9d40cad287406b97a96d1d'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_integrity():
    original = (ROOT / 'ORIGINAL.sha256').read_bytes()
    require(sha256(original).hexdigest() == FREEZE, 'Unexpected original manifest')
    verified = 0
    for line in original.decode().splitlines():
        digest, name = line.split('  ', 1)
        if name.startswith('work/'):
            continue  # Inputs, fitted models and platform-dependent builds stay local.
        require(sha256((ROOT / name).read_bytes()).hexdigest() == digest, name)
        verified += 1
    print(f'{verified} public files match the pre-test manifest.')


def aggregate(obj, split, count):
    runs = obj['results']
    require(obj['split'] == split and len(runs) == 5, 'Unexpected split or run count')
    for r in runs:
        require(r['count'] == count, 'Wrong number of queries')
        require(isfinite(r['mrr']) and 1 / 21 <= r['mrr'] <= 1, 'Invalid MRR')
        require(abs(r['mrr'] - r['parity']) < 2e-6, 'Rank check disagrees')
    scores = [r['mrr'] for r in runs]
    mean = fsum(scores) / 5
    sd = sqrt(fsum((s - mean) ** 2 for s in scores) / 4)
    for actual, field in [(mean, 'mean'), (sd, 'sd')]:
        require(isclose(actual, obj[field], abs_tol=1e-15, rel_tol=0), 'Bad ' + field)
    print(f'{split} MRR {mean:.12f}  sample SD {sd:.12f}  queries per model {count:,}')
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare', type=Path, help='Reproduction output directory')
    args = parser.parse_args()
    source_integrity()
    data = json.loads((ROOT/'RESULTS.json').read_text())
    require(data['seeds'] == [17, 43, 71, 101, 137], 'Unexpected seed order')
    for name, split, count in [('validation', 'val', 2624934), ('test', 'test', 2624932)]:
        original = aggregate(data[name], split, count)
        if args.compare:
            other = json.loads((args.compare / (name+'.json')).read_text())
            scores = aggregate(other, split, count)
            delta = max(abs(x-y) for x,y in zip(original, scores))
            print(f'Maximum absolute run difference {delta:.12g}')
            require(delta == 0., 'Per-run MRR differs from reference')


if __name__ == '__main__':
    main()
