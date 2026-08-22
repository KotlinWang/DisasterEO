<p align="center">
  <img src="./assets/disastereo_banner_4k.jpg" width="100%" alt="DisasterEO: early multimodal Earth observation for building damage assessment">
</p>

<h1 align="center">DisasterEO</h1>

<p align="center">
  <strong>Before Clear Imagery Arrives: DisasterEO for Cross-Disaster Building Damage Assessment</strong>
</p>

<p align="center">
  <a href="https://zenodo.org/records/18918459"><img src="https://img.shields.io/badge/Zenodo-Dataset-1682D4?logo=zenodo&logoColor=white" alt="Zenodo dataset"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8">
  <img src="https://img.shields.io/badge/Global%20Events-13-F4B942" alt="13 global disaster events">
  <img src="https://img.shields.io/badge/Earlier%20Availability-4.3%20days-E55B3C" alt="4.3 days earlier availability">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=KotlinWang.DisasterEO&left_color=%23181D24&right_color=%2300A6A6" alt="Visitors">
</p>

> **TL;DR:** DisasterEO starts assessment from pre-disaster optical geometry and the earliest usable post-disaster optical-SAR evidence. **DamageNet** separates localization from damage grading; **ReliaDA** transfers knowledge to unseen events with class-specific pseudo-label filtering, localization-space alignment, and an EMA teacher. The manuscript reports **67.18% mIoU** with PVTv2-B3 and a **4.3-day** earlier mean observation window with ResNet-18.

> ⭐ If DisasterEO supports your research, please star the repository and cite the manuscript.

## 🔥 News

- **2026-08-22:** Aligned the public trainer with manuscript Eqs. (20)-(25) and replaced target-metric checkpoint selection with fixed-epoch, target-label-withheld training.
- **2026-08-07:** Aligned model, module, configuration, training, and inference names with DisasterEO.
- **2025-03-09:** Released the initial code, dataset, and model weights.

## 🎬 Qualitative Results

<p align="center">
  <a href="https://github.com/user-attachments/assets/3f40842c-b0d3-4548-a405-930d1b0bf18b">
    <img src="./assets/disastereo_demo.gif" width="1000" alt="Automatically looping DisasterEO building damage assessment results">
  </a>
</p>

## 👀 Overview

DisasterEO targets the interval before clear post-disaster optical imagery or target-event annotations are available. DamageNet anchors building localization in stable pre-disaster geometry and routes degraded optical-SAR evidence to damage grading. ReliaDA then adapts across disasters using only unlabeled target imagery: confident class-specific pseudo-labels transfer damage semantics, localization-space adversarial alignment reduces geometric shift, and EMA stabilizes supervision.

<p align="center">
  <img src="./assets/disastereo_framework.png" width="100%" alt="Reliability-aware DisasterEO damage assessment framework">
</p>

<table align="center">
  <thead>
    <tr><th>Module</th><th>Role</th><th>Key operation</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>SIE</strong></td><td>Cross-scale context</td><td>Bidirectional interaction across feature levels</td></tr>
    <tr><td><strong>TDD</strong></td><td>Task separation</td><td>Geometry-only localization and multimodal grading</td></tr>
    <tr><td><strong>CRLA</strong></td><td>Damage representation</td><td>Multiscale, change-routed linear attention</td></tr>
    <tr><td><strong>ReliaDA</strong></td><td>Cross-event transfer</td><td>CPG + localization DAD + EMA</td></tr>
  </tbody>
</table>

## 📊 Results

> **Reproducibility notice:** The values below are the results reported in the manuscript. Historical released checkpoints reproduce these evaluation values, but the earlier pipeline used target-set mIoU for checkpoint selection and included losses not defined by Eqs. (20)-(25). They are therefore **not evidence of strict manuscript-protocol reproduction**. The corrected code withholds target labels, locks both stages to the final epoch, and matches the stated objectives; clean Tables III-VI and ablation reruns are in progress. See [Reproducibility and Target-Label Isolation](./docs/REPRODUCIBILITY.md).

The public-history audit also found no executable implementation for the SAM-CD and BGPLL rows or the four “ReliaDA on other methods” rows in Table III. They are listed explicitly in `configs/experiments/table_iii.yaml` and are not presented as rerunnable until the original experiment code is supplied.

### Global Cross-Disaster Benchmark

<table align="center">
  <thead>
    <tr><th>Method</th><th>Backbone</th><th>OA</th><th>mF1</th><th>mIoU</th></tr>
  </thead>
  <tbody>
    <tr><td>DamageNet</td><td>MobileNetV4</td><td>92.59</td><td>67.22</td><td>54.41</td></tr>
    <tr><td>DamageNet</td><td>ResNet-18</td><td>92.60</td><td>68.02</td><td>55.10</td></tr>
    <tr><td>DamageNet</td><td>PVTv2-B3</td><td>93.90</td><td>71.62</td><td>59.00</td></tr>
    <tr><td>DisasterEO</td><td>MobileNetV4</td><td>92.23</td><td>70.08</td><td>56.71</td></tr>
    <tr><td>DisasterEO</td><td>ResNet-18</td><td>93.38</td><td>73.28</td><td>60.15</td></tr>
    <tr><td><strong>DisasterEO</strong></td><td><strong>PVTv2-B3</strong></td><td><strong>94.95</strong></td><td><strong>79.08</strong></td><td><strong>67.18</strong></td></tr>
  </tbody>
</table>

All values are percentages. DamageNet is source-only; DisasterEO applies ReliaDA to a DamageNet initialization.

### What Drives the Gain?

<table align="center">
  <thead>
    <tr><th>ResNet-18 configuration</th><th>mIoU</th><th>Change</th></tr>
  </thead>
  <tbody>
    <tr><td>Baseline</td><td>41.94</td><td>-</td></tr>
    <tr><td>DamageNet: SIE + TDD + CRLA</td><td>55.10</td><td>+13.16</td></tr>
    <tr><td>DamageNet + CPG</td><td>57.34</td><td>+2.24</td></tr>
    <tr><td>DamageNet + DAD</td><td>55.59</td><td>+0.49</td></tr>
    <tr><td>DamageNet + CPG + DAD</td><td>58.37</td><td>+3.27</td></tr>
    <tr><td>DamageNet + CPG + EMA</td><td>58.28</td><td>+3.18</td></tr>
    <tr><td><strong>DisasterEO: CPG + DAD + EMA</strong></td><td><strong>60.15</strong></td><td><strong>+5.05</strong></td></tr>
  </tbody>
</table>

### Observation Evidence and Timeliness

<table align="center">
  <thead>
    <tr><th>Post-disaster evidence</th><th>DisasterEO mIoU</th></tr>
  </thead>
  <tbody>
    <tr><td>SAR only</td><td>45.52</td></tr>
    <tr><td>Optical only</td><td>55.93</td></tr>
    <tr><td><strong>Optical + SAR</strong></td><td><strong>60.15</strong></td></tr>
  </tbody>
</table>

<table align="center">
  <thead>
    <tr><th>Optical observation package</th><th>Mean availability</th><th>DisasterEO mIoU</th></tr>
  </thead>
  <tbody>
    <tr><td>Later, clearer imagery</td><td>6.3 days</td><td>64.91</td></tr>
    <tr><td><strong>Early, timely imagery</strong></td><td><strong>2.0 days</strong></td><td><strong>60.15</strong></td></tr>
  </tbody>
</table>

The early package advances mean optical availability by **4.3 days**. In the manuscript comparison, it still exceeds the later-image results of the evaluated UrbanSSF, DamageCAT, and DamageNet baselines.

### Independent Southern California Case

The manuscript reports that a **source-trained PVTv2-B3 DamageNet**, applied directly to Palisades and Eaton without local adaptation, reaches **94.69% OA**, **63.14% mF1**, and **53.70% mIoU**. This claim remains part of the clean rerun audit and will be marked reproduced only after evaluation of the fixed-epoch source checkpoint with no Southern California training, adaptation, selection, or tuning.

## 🌍 Dataset

The benchmark spans **13 global disaster events**, **282,574 buildings**, **seven disaster categories**, and **four continents**. Ten historical events form the labeled source set; the Hawaii and Boulder wildfires and the Derna flood are held out as unlabeled target events during adaptation. Palisades and Eaton from the 2025 Southern California wildfires form a strictly external case.

Each sample provides four co-registered layers:

1. Pre-disaster optical imagery
2. Earliest usable post-disaster optical imagery
3. Response-phase post-disaster SAR imagery
4. Dense four-class building-damage reference

<p align="center">
  <img src="./assets/area.jpg" width="820" alt="Global DisasterEO benchmark and Southern California external case">
</p>

Download the study dataset from [Zenodo](https://zenodo.org/records/18918459). The benchmark extends [BRIGHT](https://essd.copernicus.org/articles/17/6217/2025/essd-17-6217-2025.html) with timely post-disaster optical observations.

<details>
<summary><strong>Expected directory structure</strong></summary>

```text
${DATASET_ROOT}
|-- DisasterSet
|   |-- pre-event
|   |-- post-event-opt
|   |-- post-event-sar
|   |-- target
|   |-- train.txt
|   `-- val.txt
`-- LA_WildFire
    |-- pre-event
    |-- post-event-opt
    |-- post-event-sar
    |-- target
    `-- target_domain.txt
```

File stems follow this pattern:

```text
{sample}_pre_disaster.tif
{sample}_post_disaster_opt.tif
{sample}_post_disaster_sar.tif
{sample}_building_damage.tif
```

</details>

## 🔒 Label-Withheld Protocol

- **Event-level split:** the three target events never enter source supervision.
- **Physical label isolation:** target adaptation uses `load_labels=False`; training does not construct or open target label paths.
- **Pre-registered selection:** DamageNet and ReliaDA each run for **105 epochs** and use the final checkpoint, never target mIoU.
- **Objective fidelity:** target pseudo-labels supervise damage grading only; localization alignment uses the unchanged 1/0 domain labels with reversed student gradients; EMA momentum is fixed at 0.999.
- **Separated evaluation:** target labels are read only by the explicit post-training evaluation command.
- **Auditable outputs:** every run records the resolved configuration, protocol, exact source/target sample lists, loss log, and final checkpoints.

Run the regression checks with:

```bash
python -m unittest discover -s tests -v
```

The audited experiment declarations for Tables III-VI are under
`configs/experiments/`. For example:

```bash
python script/run_experiment_matrix.py \
  --matrix configs/experiments/table_v_modalities.yaml \
  --root-dir /path/to/DisasterEO \
  --gpu-ids 0
```

ReliaDA-only ablations additionally require the already completed, fixed-epoch
DamageNet initialization via `--damagenet-init-checkpoint`.

Run all currently executable Table III baselines with one recorded protocol:

```bash
python script/run_table_iii.py \
  --root-dir /path/to/DisasterEO \
  --gpu-id 0 \
  --model-param-path ./saved_weights/table_iii \
  --artifact-dir ./run_records/table_iii \
  --damagenet-init-checkpoint /path/to/damagenet_final.pth
```

## 🛠️ Preparation

```bash
git clone https://github.com/KotlinWang/DisasterEO.git
cd DisasterEO

conda create -n disastereo python=3.12 -y
conda activate disastereo

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 \
  --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

Use the PyTorch build that matches your CUDA runtime when CUDA 12.9 is unavailable.

## 🎯 Usage

### Training

Set `root_dir` and `gpu_ids` in a YAML configuration, then run both fixed-epoch stages:

```bash
bash train_disastereo.sh configs/disastereo_resnet18.yaml
```

Alternative backbones:

```bash
bash train_disastereo.sh configs/disastereo_mobilenetv4.yaml
bash train_disastereo.sh configs/disastereo_pvtv2_b3.yaml
```

The principal checkpoints are:

```text
damagenet_final.pth
disastereo_final.pth
```

If pretrained backbone downloads are blocked in your region:

```bash
HF_ENDPOINT=https://hf-mirror.com \
  bash train_disastereo.sh configs/disastereo_resnet18.yaml
```

### Post-Training Evaluation

Target labels are accessed here, after the final checkpoint has been fixed:

```bash
python script/infer_disastereo.py \
  --dataset-root /path/to/DisasterEO \
  --train-list /path/to/DisasterEO/DisasterSet/train.txt \
  --val-list /path/to/DisasterEO/DisasterSet/val.txt \
  --checkpoint /path/to/disastereo_final.pth \
  --config /path/to/resolved_config.yaml \
  --output-dir ./inference_results
```

The default event prefixes are Hawaii, Derna, and Boulder. Override them with `--target-events`, for example `--target-events hawaii`.

For the strictly external Southern California evaluation, use the source-only checkpoint:

```bash
python script/infer_local_case.py \
  --dataset-root /path/to/DisasterEO \
  --sample-list /path/to/DisasterEO/LA_WildFire/target_domain.txt \
  --checkpoint /path/to/damagenet_final.pth \
  --backbone pvt_v2_b3.in1k \
  --output-dir ./inference_results/local_case
```

Each evaluation writes raw class maps, colorized predictions, and `metrics.json` to a timestamped directory.

## 🗂️ Code Structure

```text
configs/                       # Audited backbone configurations
configs/experiments/           # Tables III-VI experiment declarations
dataset/                       # Labeled source and image-only target loading
docs/REPRODUCIBILITY.md        # Protocol, correction, and rerun status
model/disastereo/
|-- ablation.py
|-- damagenet.py
|-- structure_decoder.py
|-- damage_decoder.py
|-- domain_discriminator.py
`-- _module/
    |-- spatial_interaction_encoder.py
    `-- change_routed_linear_attention.py
script/disastereo/
|-- experiment.py
|-- train_damagenet.py
|-- train_reliada.py
`-- inference.py
script/
|-- train_disastereo.py
|-- run_experiment_matrix.py
|-- run_table_iii.py
|-- infer_disastereo.py
`-- infer_local_case.py
tests/test_label_withholding.py
```

## 🤝 Acknowledgements

We thank [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT), Capella Space Open Data, Umbra Open Data, the Vantor Open Data Program, Google Earth, and Los Angeles County for the data resources used to construct and validate the benchmark.

## 📄 Citation

```bibtex
@misc{wang2026disastereo,
  title  = {Before Clear Imagery Arrives: DisasterEO for Cross-Disaster Building Damage Assessment},
  author = {Wang, Zijie and He, Wei and Chen, Hongruixuan and Li, Jiepan and Zhang, Liangpei},
  year   = {2026},
  note   = {Manuscript GRSM-2026-00203},
  url    = {https://github.com/KotlinWang/DisasterEO}
}
```
