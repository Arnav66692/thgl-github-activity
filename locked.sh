#!/bin/sh
# Run once after confirming the frozen source and fitted model hashes.
set -eu
shasum -a 256 -c FREEZE.sha256
test ! -e work/locked.started
date -u >work/locked.started
set -- $(python -c "import json;print(*json.load(open('work/split.json'))['sizes'])")
python bench.py work/score score "$1" "$2" 0 1 17 >work/scores.f64
python bench.py python validation.py val 5 >work/validation.json
cat work/validation.json
rm work/scores.f64
shasum -a 256 -c FREEZE.sha256
python bench.py python prepare.py test
shasum -a 256 -c FREEZE.sha256
python bench.py work/score score "$1" "$2" "$3" 1 17 >work/scores.f64
python bench.py python validation.py test 5 >work/test.json
cat work/test.json
rm work/scores.f64
date -u >work/locked.finished
