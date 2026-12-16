# RepoPulse-THG selection record

Decision made on 2026-12-15 UTC using training and validation only. The task is tail prediction on thgl-github v1. The targets, directions, timestamps and sampled negatives follow py-tgb 2.3.0. All scores below are validation MRR.

## Reference and model selection

On 2,624,934 queries the 200-event delayed pair-memory reference scored 0.402550. Immediate updates after a complete timestamp gave 0.463888. Either reference enforces strictly earlier history. The latter is the more demanding local baseline.

For selection, replay the complete history but evaluate only query indices where the fixed 64-bit mixing function in common.hpp, applied to the absolute zero-based edge index plus 17 × 2³², is divisible by 71. This retains 37,312 queries with all 20 official negatives each. The validation sample stays fixed even when the fit seed changes. Raw evaluator MRR is shown to six decimal places.

| Fit seed | Feature prefix | 32 trees | 96 trees | 180 trees | 280 trees |
|---|---:|---:|---:|---:|---:|
| 17 | 20 | 0.752103 | 0.756561 | 0.757563 | — |
| 17 | 48 | 0.753715 | 0.757375 | 0.758657 | — |
| 17 | 74 | 0.763972 | 0.766882 | 0.767651 | — |
| 17 | 89 | 0.768296 | 0.771829 | 0.772690 | — |
| 17 | 121 | 0.770268 | 0.774283 | **0.775543** | — |
| 43 | 121 | — | 0.774041 | **0.775846** | 0.776254 |

The initial 89-column design improved as pair, activity, work-item context and periodicity blocks accumulated. Adding contributor and lifecycle features brought the total to 121 and improved all three tree budgets. At seed 17 the 180-tree model beat the 96-tree fit in every chronological quarter of the sample. Before the follow-up at seed 43, the criterion for extending to 280 was an increase above 0.001 with improvements in at least three quarters to justify 56% more trees. The increase was 0.000408. Select 121 features and **180 trees**. Seed 43 uses the first 180 trees of the 280-tree fit. Each shorter evaluation uses a prefix of its corresponding fit.

## Locked settings

Train one binary LightGBM model per seed, in order 17, 43, 71, 101 and 137. Use a new hash-based sample at rate 1/32 in the second half of training and three distinct sampled same-type training negatives per retained positive. Set learning rate 0.10, up to 31 leaves, minimum 60 rows per leaf, L2 1, 127 bins, row and feature fractions 0.90, resample rows every round, force column-wise deterministic training on one CPU thread. All other LightGBM options use the pinned defaults. No early stopping, model averaging, or refitting on validation. Rank by the raw sum of leaf outputs.

Run all five scorers on every validation and test query. Each scorer sees only its own learned parameters and a common deterministic read-only snapshot of strictly earlier positive events. Replay the same prefix to initialize test memory. Use the official evaluator once per split per run, collect unrounded MRR, and report the arithmetic mean and sample standard deviation with denominator four. No parameter, feature, seed or protocol changes after the freeze.

## Pre-freeze confirmation

On the same fixed sample, the five selected fits scored 0.7755426168441772, 0.7758459448814392, 0.7753036022186279, 0.775615930557251 and 0.7766239047050476 in seed order. Their mean was 0.7757863998413086, sample SD 0.0005065924100187005. Every chronological quarter of every run exceeded 0.760. The compiled predictions matched the independent tree interpreter on 65,536 held-out candidate rows per model. Direct LightGBM output was retained for the last four fits and matched exactly. The first fit predated that capture and matched the original official evaluator result on the complete selection sample. Proceed without any further tuning.
