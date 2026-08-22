# Reproducibility Protocol

## Scope

DisasterEO uses ten labeled historical events as the source domain and holds out
Hawaii, Derna, and Boulder as unlabeled target events during adaptation. Target
annotations are reserved for post-training evaluation.

## Training Protocol

- **Stage I:** DamageNet learns building localization and damage grading from
  labeled source-event samples.
- **Stage II:** ReliaDA adapts DamageNet with unlabeled target imagery through
  class-specific pseudo-label generation, localization-space adversarial
  alignment, and an EMA teacher.
- **Optimization:** experiments use 640 x 640 crops, batch size 4, AdamW with an
  initial learning rate of `1e-4`, cosine annealing, and 105 training epochs.
- **Checkpoints:** the two stages export `damagenet_final.pth` and
  `disastereo_final.pth`.
- **Evaluation:** the separate inference command computes target OA, mF1, and
  mIoU after training.
- **Experiment matrices:** Tables III-VI and the key ablations are defined by
  versioned configurations under `configs/experiments/`.

## Run Records

Every `train_disastereo.sh` run writes the following files beside its
checkpoints:

```text
resolved_config.yaml
protocol.json
source_labeled_samples.txt
target_unlabeled_samples.txt
DisasterEO-*/version_*/metrics.csv
damagenet_final.pth
disastereo_final.pth
```

The post-training evaluator writes predictions and `metrics.json` to a new
timestamped output directory.

## Experiment Matrices

The following declarations cover the DisasterEO rows and key ablations:

| File | Scope |
|:---|:---|
| `configs/experiments/table_iii.yaml` | Source-only baselines, traditional UDA baselines, and DisasterEO backbone configurations for Table III. |
| `configs/experiments/table_iv_damagenet.yaml` | Baseline and all seven SIE/TDD/CRLA combinations with one fixed backbone topology. |
| `configs/experiments/table_iv_reliada.yaml` | CPG, DAD, CPG+DAD, CPG+EMA, and complete ReliaDA. |
| `configs/experiments/table_v_modalities.yaml` | Post-disaster SAR only, optical only, and optical+SAR. |
| `configs/experiments/table_vi_timing.yaml` | Later-clear and early-timely optical packages with SAR fixed. |

Each generated run preserves its input configuration as `resolved_config.yaml`.
The modality settings feed the selected post-disaster modality to both
post-disaster branches, while retaining pre-disaster optical imagery in every
condition.

`script/run_table_iii.py` records the source/target partition, child commands,
return codes, and logs for the launched Table III experiments.

## Commands

Train both stages:

```bash
bash train_disastereo.sh configs/disastereo_resnet18.yaml
```

Evaluate the completed final checkpoint:

```bash
python script/infer_disastereo.py \
  --dataset-root /path/to/DisasterEO \
  --train-list /path/to/DisasterEO/DisasterSet/train.txt \
  --val-list /path/to/DisasterEO/DisasterSet/val.txt \
  --checkpoint /path/to/disastereo_final.pth \
  --config /path/to/resolved_config.yaml \
  --output-dir ./inference_results
```

Run the protocol regression tests:

```bash
python -m unittest discover -s tests -v
```

Run one experiment matrix:

```bash
python script/run_experiment_matrix.py \
  --matrix configs/experiments/table_iv_damagenet.yaml \
  --root-dir /path/to/DisasterEO \
  --gpu-ids 0
```

Run the Table III baselines:

```bash
python script/run_table_iii.py \
  --root-dir /path/to/DisasterEO \
  --gpu-id 0 \
  --model-param-path ./saved_weights/table_iii \
  --artifact-dir ./run_records/table_iii \
  --damagenet-init-checkpoint /path/to/damagenet_final.pth
```

Run ReliaDA ablations from a shared Stage-I checkpoint:

```bash
python script/run_experiment_matrix.py \
  --matrix configs/experiments/table_iv_reliada.yaml \
  --root-dir /path/to/DisasterEO \
  --gpu-ids 0 \
  --damagenet-init-checkpoint /path/to/damagenet_final.pth
```
