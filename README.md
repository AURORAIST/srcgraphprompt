# srcgraphprompt

`srcgraphprompt` is the current USP-SAMGPT research implementation. It keeps the
original SAMGPT-style modules, plus USP node-subgraph and subgraph-subgraph
pretraining, ego-subgraph caching, timing profiles, and SAMGPT-standard
few-shot evaluation.

## Main Entry

From the repository root:

```bash
bash run.sh
```

`run.sh` calls:

```bash
/home/ustc1958/miniconda3/envs/graph/bin/python -u ./srcgraphprompt/execute.py
```

Common overrides:

```bash
DATASET=Cora USP_EPOCHS=5 NUM_SPLITS=20 USP_PROBE_SPLITS=10 bash run.sh
```

The default `run.sh` parameters are set to the best currently verified Cora
configuration in this workspace:

- `SUBGRAPH_HOP=2`
- `MAX_NEIGHBORS=32`
- `READOUT=attention`
- `QUERY_MODE=subgraph`
- `NEG_EXCLUDE_SCOPE=ego`
- `NUM_NEGATIVES=32`
- `NEG_RELIABILITY_MODE=cosine`
- `USP_EPOCHS=8`
- `USP_LAMBDA_NS=0.1`
- `USP_LAMBDA_NS_WARMUP_EPOCHS=5`
- `USP_PROBE_INTERVAL=8`

In the recorded `result/usp_samgpt_standard_eval.csv`, this family of runs is
around `54.5%` Cora 1-shot accuracy over 100 splits. It is the strongest
verified default so far, not a globally tuned optimum.

## Smoke Test

Use this before long runs after code changes:

```bash
/home/ustc1958/miniconda3/envs/graph/bin/python -u ./srcgraphprompt/execute.py \
  --pretrain_method USP \
  --pretrain_datasets Cora Citeseer \
  --dataset Cora \
  --downstream_task node \
  --device cpu \
  --usp_epochs 1 \
  --num_splits 1 \
  --usp_probe_splits 1 \
  --usp_down_epochs 1 \
  --source_batch_size 2 \
  --negative_sampling domain_balanced \
  --neg_exclude_scope ego \
  --num_negatives 8 \
  --ss_num_negatives 8 \
  --subgraph_hop 1 \
  --max_neighbors 16 \
  --hid_units 32 \
  --csr_readout True \
  --time_profile True
```

## Directory Map

- `execute.py`: CLI entry and dispatcher.
- `usp_sam.py`: USP pretraining head, subgraph readouts, negative sampling, and prototype classifier.
- `trainers/usp_minimal_impl.py`: main USP training/evaluation loop.
- `utils/usp_shared.py`: graph loading, ego cache, CSV writers, downstream helpers.
- `preprompt.py`, `downprompt.py`: SAMGPT prompt modules used by pretraining/downstream variants.
- `models/`, `layers/`: GNN backbones and supporting layers.
- `experiments/`, `evaluators/`: formal batch and sanity/calibration runners.

## Important Runtime Switches

- `LOW_MEMORY=True`: keep source graphs on CPU and move active batches to GPU.
- `CSR_READOUT=True`: use CSR ego lists to avoid dense `N x N` masks during readout.
- `SOURCE_BATCH_SIZE=2`: keeps inter-domain negatives available while limiting memory.
- `NEG_EXCLUDE_SCOPE=ego`: strict ego exclusion, slower but closer to the intended setting.
- `NEG_EXCLUDE_SCOPE=self`: faster vectorized path, useful for speed checks but not identical to ego exclusion.
- `USP_EVAL_LOG_EVERY_SPLITS=0`: disables split-level downstream logs; final CSV rows are still written.

## Outputs

- `result/usp_samgpt_standard_eval.csv`: main downstream evaluation table.
- `result/usp_time_profile.csv` and `result/usp_time_profile_live.csv`: timing and memory profiles.
- `result/usp_ego_cache_profile.csv`: ego cache hit/build profile.
- `checkpoints/usp_*.pkl`: selected USP checkpoints.

## Current Notes

- The stable CSR readout path intentionally uses low-memory per-row aggregation. Earlier fully vectorized readout was faster but caused CUDA OOM near memory saturation.
- The dominant speed bottleneck for the strict setting is `domain_balanced + neg_exclude_scope=ego` negative sampling.
- The original SAMGPT code remains in `src/`; use `runsrc.sh` only for legacy comparison.
