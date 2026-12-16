#!/bin/sh
# Pass a round count followed by the seeds still requiring a fit.
set -eu
rounds=$1
shift
make work/replay
train=$(python -c "import json;print(json.load(open('work/split.json'))['sizes'][0])")
for seed in "$@"; do
  python bench.py work/replay train "$train" 0 0 32 "$seed" > work/train.f32
  python bench.py python fit.py "$seed" 121 31 "$rounds" --reference
done
python generate.py work/17-121-31-"$rounds".txt work/43-121-31-"$rounds".txt \
    work/71-121-31-"$rounds".txt work/101-121-31-"$rounds".txt work/137-121-31-"$rounds".txt
python bench.py make work/score
python bench.py work/score confirm < work/sample.f32 > work/scores.f64
python bench.py python parity.py "$rounds"
python bench.py python validation.py sample 5
