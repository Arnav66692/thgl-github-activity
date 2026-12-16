# RepoPulse-THG
## Predicting GitHub activity from prior work items and contributors

Technical report · 16 December 2026 · TGB 2.0, thgl-github v1

### Summary

A temporal GitHub graph often records a pull request twice at one instant. An actor opens the request and the request links to its repository. An online predictor cannot use either edge to predict the other. At a later instant, the two observations jointly identify a contributor and a repository. RepoPulse-THG stores that connection and combines it with item state, recent work and patterns in repository activity. It scores each proposed tail independently using a small boosted tree model.

Across five independently sampled fits, RepoPulse-THG achieved **0.863968 ± 0.000313 test MRR** and **0.775719 ± 0.000240 validation MRR**. The test mean exceeds the displayed EdgeBank unlimited result of 0.413 by 0.450968 MRR on the [thgl-github leaderboard](https://tgb.complexdatalab.com/docs/leader_thg/#leaderboard-for-thgl-github), checked 16 December 2026. This comparison uses a rounded published baseline. Our validation gain against a local pair-memory baseline with the same timestamp updates was 0.311832 MRR. All error terms here are sample standard deviations across fits.

### Benchmark and protocol

The [official dataset](https://tgb.complexdatalab.com/docs/thg/) contains 17,499,577 directed events from March 2024 and 5,856,765 nodes. Its four types are issue, repository, user and pull request. The query gives a source, a relation among 14 types and a timestamp. Each observed destination is ranked against 20 supplied same-type negatives. This is a sampled ranking task. Accuracy at selecting a tail from the entire GitHub catalog would require a different evaluation.

We used [py-tgb 2.3.0](https://pypi.org/project/py-tgb/2.3.0/). The official timestamp quantiles and inclusive boundaries give the following partition.

| Partition | Events | Time range in Unix seconds |
|---|---:|---|
| Training | 12,249,711 | through 1,711,075,986 |
| Validation | 2,624,934 | after 1,711,075,986 through 1,711,482,873 |
| Test | 2,624,932 | after 1,711,482,873 |

The loader calls the released split function. Its development path reads the timestamp column for the split and limits endpoints to the training and validation prefix. It verifies the source-before-destination first-occurrence ID assignment used by the TGB reader, then uses compact unsigned integer arrays. No inverse events are added for THG. For each split, the supplied dictionary is read from the checksum-verified ZIP and queried by the official THG sampler. Each lookup uses timestamp, head and relation. Thus multiple positives with that key share the same candidate negatives. We check that every positive is absent from its negative set, that the negatives are distinct, and that they have the correct type. We retain the provided candidates without further filtering or resampling.

For a query at time *t*, the state contains only positive events at times below *t*. The replay computes features for the entire timestamp group before incorporating any event in that group. Stored rows are immutable, so inference can finish in batches after feature extraction. Within a completed timestamp, updates use a deterministic ordering by source, relation and destination. This resolves simultaneous writes to last-neighbor fields. The model does not receive numeric endpoint IDs, record positions, other candidates, the actual tail of a different query in the group or future activity counts. The features use the query time and relation, official node types and strictly earlier event history.

### Model

The state has three parts.

1. **Item and actor memory.** For every node, record incident counts and times, relation-specific counts and times, recent neighbors and activity traces. For issues and pull requests, opening relations identify the observed author and item-to-repository events identify the repository. Missing roles remain unknown. The author is an observed opener and need not own or maintain the repository.
2. **Collaboration.** Once a timestamp closes, record item–repository and opening user–item assignments, then process the group's observations using those assignments. For example, a user who closes a previously observed request contributes a new user–repository interaction and, if different from the author, a directed interaction with the opener. Store count and most recent time for directed endpoint pairs, derived user–repository pairs, closing-user–repository pairs and user–author pairs. Distinct namespaces prevent a derived contact from counting as an observed direct edge.
3. **Repository activity.** Store the last 16 incoming event times, hour and weekday histograms, four most recent distinct observed work-item openers, counts of closures and closures within one hour of a work item's first observed event. These counts approximate work patterns. The graph does not provide verified service times. A contributor's activity elsewhere is available only after its timestamp has passed.

The feature layout is defined in [history.hpp](history.hpp). A row contains 121 single-precision numbers. Ages are seconds since the stored event with 100,000,000 for missing times. Ratios divide by a denominator floored at one. Activity traces at the latest incident event are updated as one plus their previous value times exp(−Δt/τ), with τ in 60, 3,600, 86,400 and 604,800 seconds. The model also receives recency, so it can distinguish an old burst from a new one.

| Columns, zero-based | Information added |
|---|---|
| 0–19 | Relation, types, source and candidate activity, pair recurrence, last-neighbor and role matches |
| 20–47 | Candidate interarrival times, activity traces and rates, relation mix and open or reopened state |
| 48–73 | Associated repository and author histories, recent shared context, directed collaboration counts and ages |
| 74–88 | Query clock, offsets from previous daily or hourly phases, repository calendar and recent cyclic proximity |
| 89–120 | Repository lifecycle, recent contributors and their other activity, relation ratios and clock features |

Each fit uses a separate seed for query selection, corruption sampling and tree learning. We replay all training events to build state. In the second half of training, a fixed 64-bit mix of edge position and seed retains approximately one query in 32. For training only, we sample three distinct alternatives uniformly from same-type nodes observed somewhere in training, excluding all positive destinations for that timestamp, source and relation. This allows an as-yet unseen training node to be a cold negative. A candidate's historical features still use only earlier events. One positive and three negatives form four binary classification rows. The learner minimizes binary log loss on these rows. Its sum of tree leaf values is the candidate score. The training ratio is a computational choice and these scores are not calibrated probabilities.

The implementation uses LightGBM with 180 boosting rounds, 31 leaves per tree, learning rate 0.10, minimum leaf size 60, L2 penalty 1, up to 127 bins, and 90% feature and row sampling with per-round bagging. The remaining settings, including deterministic column-wise CPU training, are in [fit.py](fit.py). There is no learning on validation or test. The only changes to the state during evaluation are deterministic positive-history updates.

### Selection and controls

The [pre-test record](DECISION.md) gives all searched settings. A fixed sample of 37,312 validation events retained all official negatives per event and replayed every preceding positive. Each successive group of features was compared at three boosting budgets. A second fit tested a longer budget. The validation selection criterion also considered time-block consistency and the marginal cost of additional trees.

With seed 17 at 180 trees the initial pair and role features scored 0.757563. Additional activity features reached 0.758657. Including item context and collaboration raised this to 0.767651. Clock features reached 0.772690 and repository contributor and lifecycle features reached 0.775543. These are cumulative comparisons on the selection sample. They do not isolate the causal effect of any single feature. The extra tree budget at seed 43 improved by only 0.000408, below the prespecified 0.001 threshold for accepting the larger model.

On full validation, our unlimited directed pair-memory implementation scored **0.402550** with the [example's 200-event delay](https://github.com/shenyangHuang/TGB/blob/main/examples/linkproppred/thgl-github/edgebank.py) and a strict guard against same-time reads. This agrees to displayed precision with the published 0.403. Updating after every complete timestamp raised the same baseline to **0.463888**. The more responsive control matters because immediate memory can explain part of the apparent gain over a batched baseline.

### Locked evaluation

| Seed | Sampled train positives | Validation MRR | Test MRR |
|---:|---:|---:|---:|
| 17 | 191,415 | 0.775455951691 | 0.863643109798 |
| 43 | 191,458 | 0.775766909122 | 0.864358663559 |
| 71 | 191,205 | 0.775491476059 | 0.863666355610 |
| 101 | 191,960 | 0.775881767273 | 0.864000856876 |
| 137 | 191,177 | 0.776001334190 | 0.864169418812 |
| **Mean** | | **0.775719487667** | **0.863967680931** |
| Sample SD | | 0.000239510664 | 0.000312573831 |

For each split and each model, the NumPy [official evaluator](https://github.com/shenyangHuang/TGB/blob/main/tgb/linkproppred/evaluate.py) receives every positive score and its 20 negative scores in a single call. A separate implementation computes one plus the number of greater negative scores plus half the number tied, then averages the reciprocals in double precision. The table reports the TGB values, including its float32 averaging. Standard deviations are across the five raw scores with denominator four. The five models use different training samples and learned parameters. Batching them together shares only deterministic input features. No scores are averaged across models before ranking.

### Checks, cost and limits

Each scorer contains 5,580 leaf values and 5,400 split thresholds, or 10,980 learned numeric values. The 5,400 split feature indices are discrete choices. The history tables hold event-derived state. These counts apply separately to each of the five fits.

**Integrity.** We froze the [source and model hashes](ORIGINAL.sha256) on 15 December 2026 at 11:54:55 UTC before scoring test. The initial test replay stopped at the user's request after writing 111,349,760 bytes. No test metric was computed from those bytes. Memory state was not checkpointed. On 16 December we replayed the identical frozen binary in a separate working directory, using the same model and input files. All 2,204,942,880 bytes of the resulting file were accounted for by the expected dimensions. The entire interrupted prefix matched the corresponding bytes of the recovered file. We verified the frozen hashes, then evaluated the complete test predictions once per model. There was no post-test tuning. The [reproduction procedure](README.md) runs this evaluation in one uninterrupted pass.

**Checks.** The official sampler returned 2,600,166 validation and 2,609,566 test keys. Every query was checked against its full set of negatives. Synthetic controls exercise simultaneous edges, order invariance, invalid negative sets, a change to a future endpoint, and ties. The compiled scorer matched an independent Python interpretation of each fitted model on 65,536 validation candidate rows. Direct LightGBM score references were also available for seeds 43, 71, 101 and 137 and matched exactly. For seed 17, which preceded the raw reference capture, the compiled scorer reproduced the LightGBM run's sampled MRR. Online replay and stored snapshots agreed byte for byte on all 3,917,760 selection-sample scores. The largest absolute difference between the official MRR and double-precision midrank checks over the ten full-split results was 4.06e-08.

**Cost.** We used one CPU thread on an Apple M5 Max with 64 GiB unified memory, running macOS 27.2.1. No GPU was used. Training feature generation took 7.1–12.2 seconds per fit. Model fitting took 66.5–105.4 seconds, including the longer 280-tree search fit for seed 43. That run supplied its 180-tree prefix. The table gives wall time and peak resident memory of the measured processes. Scoring times cover all five models together. Timing varied with shared machine load. The interrupted attempt and time spent paused are excluded.

| Operation | Wall seconds | Peak GB, decimal |
|---|---:|---:|
| Validation input preparation | 33.882 | 4.750 |
| Validation replay | 1299.444 | 1.984 |
| Validation evaluator and rank check | 24.717 | 3.438 |
| Test input preparation | 36.886 | 4.578 |
| Recovered test replay | 464.639 | 2.136 |
| Test evaluator and rank check | 21.414 | 3.372 |

The [machine-readable results](RESULTS.json) give the full-precision metrics, sampled comparisons and timing records. The [pre-test decision](DECISION.md) lists the choices made before the full evaluation.

The large gains have a structural limit. In training, more than 99.9% of the targets of user–open–pull-request events were new at the query time. All unseen candidates of the same type can have identical features. We retain midrank ties and accept that ambiguity. Conversely, a close can often be related to an earlier opening through a specific work item, making recurrence and collaboration particularly useful. The graph's activity filter and single-month time span limit extrapolation to other months, different candidate sets and production GitHub traffic. Seed dispersion describes the fit variation on one benchmark split and does not estimate uncertainty on other graphs.

### Sources, attribution and assistance

* Huang et al., [Temporal Graph Benchmark for Machine Learning on Temporal Graphs](https://proceedings.neurips.cc/paper_files/paper/2023/hash/066b98e63313162f6562b35962671288-Abstract-Datasets_and_Benchmarks.html), NeurIPS 2023. Gastinger et al., [TGB 2.0](https://openreview.net/forum?id=EADRzNJFn1), NeurIPS 2024. We follow the [leaderboard rules](https://tgb.complexdatalab.com/docs/leader_rules/).
* TGB team, [thgl-github v1](https://tgb.complexdatalab.com/docs/thg/), from GitHub events collected via GH Archive. Distributed by the provider under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Our local transformation converts the CSV and sampler output to compact arrays and derives causal features. No raw or transformed dataset is redistributed. The dataset documentation cites Ahrabian et al., [Software Engineering Event Modeling Using Relative Time in Temporal Knowledge Graphs](https://arxiv.org/abs/2007.01231).
* The unlimited memory control follows the EdgeBank approach as implemented in the [TGB example](https://github.com/shenyangHuang/TGB/tree/main/examples/linkproppred/thgl-github). Tree fitting uses [LightGBM](https://github.com/microsoft/LightGBM). The original contribution here is the particular causal memory, feature construction and training procedure for this task.
* Under user-specified constraints, OpenAI Codex researched and designed the method, wrote the implementation, ran and checked the local experiments, and drafted this report. No generative model, pretrained embedding or external data is used for training features or inference. All reported scores come from local experiments. This document makes no claim of organizer verification or official rank.
