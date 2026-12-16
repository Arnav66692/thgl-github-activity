#!/bin/sh
set -eu
make work/replay
set -- $(python -c "import json;print(*json.load(open('work/split.json'))['sizes'][:2])")
python bench.py work/replay train "$1" "$2" 0 32 17 > work/train.f32
python bench.py work/replay sample "$1" "$2" 0 71 17 > work/sample.f32
for width in 89 20 48 74; do
  python bench.py python fit.py 17 "$width" 31 32 96 180 --evaluate
done
