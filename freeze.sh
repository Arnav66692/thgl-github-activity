#!/bin/sh
# Local pre-test integrity manifest. Refuse to replace an existing freeze.
set -eu
test ! -e FREEZE.sha256
test ! -e work/locked.started
rounds=$(cat rounds.txt)
shasum -a 256 Makefile env.sh requirements.txt baseline.cpp common.hpp history.hpp replay.cpp scoring.hpp \
  bench.py prepare.py metrics.py stats.py checks.py fit.py parity.py generate.py validation.py \
  baseline.sh pilot.sh extend.sh followup.sh finalists.sh locked.sh freeze.sh rounds.txt DECISION.md \
  work/split.json work/forest.inc work/score work/edges.bin work/types.bin work/val.neg \
  work/17-121-31-"$rounds".txt work/43-121-31-"$rounds".txt work/71-121-31-"$rounds".txt \
  work/101-121-31-"$rounds".txt work/137-121-31-"$rounds".txt >FREEZE.sha256
date -u >work/frozen.utc
