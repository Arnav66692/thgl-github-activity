#!/bin/sh
set -eu
make work/baseline
set -- $(python -c "import json;print(*json.load(open('work/split.json'))['sizes'][:2])")
for batch in 200 1; do
  python bench.py work/baseline "$1" "$2" "$batch" > work/baseline.bin
  python bench.py python metrics.py
done
