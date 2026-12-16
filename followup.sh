#!/bin/sh
set -eu
make work/replay
set -- $(python -c "import json;print(*json.load(open('work/split.json'))['sizes'][:2])")
python bench.py work/replay train "$1" "$2" 0 32 43 > work/train.f32
python bench.py python fit.py 43 121 31 96 180 280 --evaluate --reference
