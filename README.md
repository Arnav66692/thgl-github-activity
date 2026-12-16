# RepoPulse-THG

A causal, typed activity model for the TGB 2.0 **thgl-github v1** link prediction task. The [technical report](REPORT.md) describes the model and the measured runs. [Selection record](DECISION.md) documents validation trials and the pre-test decision. [Machine-readable results](RESULTS.json) contain aggregate metrics only.

| Split | Mean MRR | Sample SD | Queries per model |
|---|---:|---:|---:|
| Validation | 0.775719488 | 0.000239511 | 2,624,934 |
| Test | 0.863967681 | 0.000312574 | 2,624,932 |

The five fits use seeds 17, 43, 71, 101 and 137. The interrupted original scoring pass, recovery and byte comparison are documented in [the report](REPORT.md#checks-cost-and-limits).

## Verify the published results without the dataset

From this directory run `python3 verify.py` with Python 3.12. It checks the SHA-256 hashes of the 26 public files covered by the pre-test manifest and recalculates both means and sample standard deviations from the five recorded scores. It also checks the query counts and agreement with a second ranking implementation. This is an integrity check on the reported aggregates. To independently regenerate the predictions and metrics, follow the steps below.

## Environment

The reference implementation uses a little-endian 64-bit host, Python 3.12.13, py-tgb 2.3.0 with NumPy, LightGBM 4.7.0, Apple Clang 17 with C++17, Make, curl, shasum and uv 0.11.23. Tested on an Apple M5 Max under macOS 27.2.1 with one CPU thread. The macOS LightGBM wheel needs the OpenMP runtime, available through Homebrew as libomp. No GPU, pretrained model, external feature data or remote compute is needed. Allow about 6 GB of free disk for intermediate files and at least 5 GB of available memory plus system overhead. Use an empty working directory containing this source. Run the commands below in the same shell from that directory.

```sh
set -eu
mkdir -p work .tmp
export TMPDIR="$PWD/.tmp"
UV_NO_CACHE=1 uv venv --python 3.12 .venv
UV_NO_CACHE=1 uv pip install --python .venv/bin/python -r requirements.txt
. ./env.sh
curl -fL --retry 3 --silent --show-error -C - \
  https://object-arbutus.alliancecan.ca/swift/v1/14c95234f6cd4a21a47deafe20cce2a7/tgb/thgl-github.zip \
  -o work/thgl-github.zip
python bench.py python prepare.py val
make work/replay
python bench.py python checks.py
```

The download should be 589,665,629 bytes with SHA-256 `ddf6b00b011782df1dbe1285e310664aa457e03ff9ee57dd770ec3c14eb39e69`. The URL is the official dataset URL in [py-tgb](https://pypi.org/project/py-tgb/2.3.0/). The ZIP must match the SHA-256 recorded in prepare.py before the official pickle files are loaded. Use the original trusted archive only. Preparation streams a timestamp column to derive the package splits and reads development endpoints only through validation. Do not run Python with assertions disabled.

## Reproduce the selected fits

```sh
set -- $(python -c "import json;print(*json.load(open('work/split.json'))['sizes'][:2])")
python bench.py work/replay sample "$1" "$2" 0 71 17 >work/sample.f32
sh finalists.sh 180 17 43 71 101 137
```

Each training run regenerates its own sampled queries and corruptions. The scoring compiler emits a bounded numerical kernel from tree dumps. The last step compares its raw outputs on 65,536 candidate rows with independent Python tree interpretation and direct LightGBM, then prints sampled validation MRR. The original run reused the first two models from the selection sequence described below. Seed 17 preceded the raw LightGBM capture, so for that seed we compared the Python tree outputs directly with compiled scores and verified the official sample MRR against the LightGBM run. With deterministic ordinary boosting, fitting 180 iterations yields the 180-tree prefix of the longer fit.

## Reproduce the search and baselines

If reproducing the full selection sequence, substitute this block for the selected fits block. The baseline is evaluated on full validation. The remaining trials use the fixed validation sample. The original pilot used 89 columns and the subsequent experiment extended the format to 121. Here all files have 121 columns and earlier variants use their corresponding column prefixes.

```sh
python bench.py python stats.py
sh baseline.sh
sh pilot.sh
python bench.py python fit.py 17 121 31 32 96 180 --evaluate --reference
sh followup.sh
sh finalists.sh 180 71 101 137
```

The original extension command was `sh extend.sh` after the 89-column pilot. It regenerates the same snapshots and fits the 121-column variant. The block above avoids regenerating them. Timing is logged on standard error. Training statistics and sampled validation results are development diagnostics.

## Locked evaluation

Use one of the two fit paths above, then freeze and run exactly once.

```sh
sh freeze.sh
sh locked.sh
shasum -a 256 -c FREEZE.sha256
python verify.py --compare work
```

The optional comparison command checks for exact equality with the reference run and prints the maximum absolute difference. The local freeze covers source, fixed settings, candidate models, active scoring binary, generated kernel and development inputs. [Original hashes](ORIGINAL.sha256) document the reference run. Compiler, architecture, dependency and floating-point differences can affect binary hashes or exact predictions. The local manifest verifies stability across the evaluation. The scoring program first processes validation, then reconstructs the same chronological history and processes test. Each split has a separate raw score file that is removed after evaluation. The scores across the five independent models are never averaged before computing MRR. See `work/validation.json` and `work/test.json` for aggregate outputs. A start marker prevents accidental repeated evaluation.

## Scope and attribution

Data are from [Temporal Graph Benchmark, thgl-github](https://tgb.complexdatalab.com/docs/thg/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Local conversion changes the storage layout, preserves official IDs after verifying first-occurrence order, and materializes the released sampler responses. This directory includes no dataset, trained model, per-query output or user identifiers. See the report for references, limitations and AI assistance.
