# Reproducibility and Target-Label Isolation

## Scope

The DisasterEO benchmark treats Hawaii, Derna, and Boulder as unlabeled target
events during adaptation. Their annotations may be opened only by an explicit
post-training evaluation command.

## Correction to the Earlier Public Pipeline

The earlier experiment pipeline evaluated the target set after every epoch and
selected the checkpoint with the highest target mIoU. The released historical
checkpoints reproduce the manuscript's reported evaluation values, but this
selection procedure does not satisfy the label-withheld protocol described in
the manuscript. Those checkpoints therefore cannot serve as evidence for a
strict target-label-free training reproduction.

Two additional differences were found while recovering the historical
ablation sources:

- In the historical Table IV code, rows Baseline-I-VI share an optical
  backbone between pre- and post-disaster optical imagery and use a separate
  SAR backbone. The historical complete row instead uses one pre-disaster
  backbone and shares another backbone between post-disaster optical and SAR
  imagery. The complete row therefore changes both SIE and backbone sharing;
  it is not a controlled one-factor comparison with row VI.
- The historical later-clear Table VI configuration uses a crop size of 512
  and batch size of 6, whereas the manuscript declares a common crop size of
  640 and batch size of 4 for all experiments.

The pre-correction ReliaDA trainer also differed from the manuscript objective.
It generated pseudo-labels for both localization and damage, added auxiliary
source regression and target distillation losses, moved target localization
outputs toward the source domain instead of reversing the unchanged domain
classification objective, used a varying EMA decay, and scheduled learning
rates with warm restarts. These operations are not defined by Eqs. (20)-(25).

The clean rerun resolves both discrepancies in favor of the manuscript's
declared protocol: every Table IV row keeps the same optical/SAR backbone
sharing topology, and both Table VI conditions use 640-pixel crops and batch
size 4. Stage I now minimizes only source localization plus source damage loss;
Stage II applies pseudo-label cross-entropy only to target damage predictions,
reverses the localization-domain objective with labels 1/0 unchanged, and uses
the fixed EMA momentum of 0.999. Historical values remain reported results, not
expected exact outputs of the corrected experiment.

The current code removes that leakage from DisasterEO and the public comparison
training scripts:

- Source-only methods train on labeled source-event samples and save the
  pre-registered final epoch.
- Adaptation methods load target samples with `load_labels=False`; no target
  label path is constructed or opened.
- DamageNet and ReliaDA both run for the configured 105 epochs and save
  `damagenet_final.pth` and `disastereo_final.pth`, respectively.
- Target OA, mF1, and mIoU are computed only by the separate inference/evaluation
  command after training has finished.
- The executable Table III rows, Table IV component switches, Table V modality
  interventions, and Table VI observation packages are declared as versioned
  configuration matrices.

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

## Result Status

| Evidence | Status | Interpretation |
|:---:|:---:|:---|
| Historical released checkpoints | Available | Reproduce the reported target metrics, but were selected with target-label feedback. |
| Corrected label-withheld training code | Available | Implements Eqs. (20)-(25), fixed-epoch training, and no target-label access. |
| Clean executable Table III rows | In progress | Uses one 105-epoch, 640-pixel, batch-size-4 runner and records every command. |
| Six unsupported Table III rows | Not publicly available | SAM-CD, BGPLL, and four method-specific ReliaDA adapters are absent from the full public Git history. |
| Clean Tables IV-VI rerun | In progress | Must replace historical values before claiming strict training reproduction. |
| Clean key-ablation rerun | In progress | Must use the same fixed-epoch rule and publish configs and logs. |

Exact equality with a target-selected historical checkpoint is not a valid
acceptance criterion for the corrected protocol. The clean rerun should instead
report every final-epoch result, including any deviation from the manuscript.

An exact guarantee of the historical numbers would require retaining both the
target-label checkpoint selection and the undocumented loss terms that caused
the protocol and implementation mismatch. The corrected code deliberately does
not provide that option.

## Experiment Matrices

The following declarations cover the DisasterEO rows and key ablations:

| File | Scope |
|:---|:---|
| `configs/experiments/table_iii.yaml` | Thirteen available source-only baselines, three traditional UDA baselines, three DisasterEO backbone configs, and an explicit list of six unavailable rows. |
| `configs/experiments/table_iv_damagenet.yaml` | Baseline and all seven SIE/TDD/CRLA combinations with one fixed backbone topology. |
| `configs/experiments/table_iv_reliada.yaml` | CPG, DAD, CPG+DAD, CPG+EMA, and complete ReliaDA. |
| `configs/experiments/table_v_modalities.yaml` | Post-disaster SAR only, optical only, and optical+SAR. |
| `configs/experiments/table_vi_timing.yaml` | Later-clear and early-timely optical packages with SAR fixed. |

Each generated run preserves its input configuration as `resolved_config.yaml`.
The modality-only settings reproduce the historical intervention by feeding the
selected post-disaster modality to both post-disaster branches; pre-disaster
optical imagery is retained in every condition.

`script/run_table_iii.py` records the exact source/target partition, every child
command, return code, and log. It cannot execute the six rows named under
`unavailable_rows`; reproducing those claims requires the actual method-specific
code used for the manuscript rather than a newly invented substitute.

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

Run the label-isolation regression tests:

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

Run the currently executable Table III baselines:

```bash
python script/run_table_iii.py \
  --root-dir /path/to/DisasterEO \
  --gpu-id 0 \
  --model-param-path ./saved_weights/table_iii \
  --artifact-dir ./run_records/table_iii \
  --damagenet-init-checkpoint /path/to/damagenet_final.pth
```

Run ReliaDA ablations from one pre-locked Stage-I checkpoint:

```bash
python script/run_experiment_matrix.py \
  --matrix configs/experiments/table_iv_reliada.yaml \
  --root-dir /path/to/DisasterEO \
  --gpu-ids 0 \
  --damagenet-init-checkpoint /path/to/damagenet_final.pth
```
