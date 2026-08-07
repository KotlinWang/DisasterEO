<p align="center">
  <img src="./assets/disastereo_banner_4k.jpg" width="100%" alt="DisasterEO: early multimodal Earth observation for building damage assessment">
</p>

<h1 align="center">DisasterEO</h1>

<p align="center">
  <strong>Reliable Early Building Damage Assessment From Degraded Multimodal Earth Observations</strong>
</p>

<p align="center">
  <a href="https://zenodo.org/records/18918459"><img src="https://img.shields.io/badge/Zenodo-Dataset-1682D4?logo=zenodo&logoColor=white" alt="Zenodo dataset"></a>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-2.8-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch 2.8">
  <img src="https://img.shields.io/badge/Global%20Events-13-F4B942" alt="13 global disaster events">
  <img src="https://img.shields.io/badge/Earlier%20Availability-4.3%20days-E55B3C" alt="4.3 days earlier availability">
  <img src="https://visitor-badge.laobi.icu/badge?page_id=KotlinWang.DisasterEO&left_color=%23181D24&right_color=%2300A6A6" alt="Visitors">
</p>

> **TL;DR:** DisasterEO combines pre-disaster optical imagery with the earliest available post-disaster optical and SAR observations. DamageNet models heterogeneous damage evidence, while ReliaDA adapts historical knowledge using reliability-filtered target supervision. With ResNet-18, DisasterEO reaches **60.15% mIoU** using observations available **4.3 days earlier on average** than clearer optical imagery.

> ⭐ If DisasterEO supports your research, consider starring this repository and citing the manuscript.

## ✨ Key Highlights

- ⚡ **Earlier damage intelligence:** uses optical observations available in **2.0 days on average**, advancing assessment by **4.3 days**.
- 🛰️ **Degraded multimodal evidence:** combines pre-disaster optical imagery with early post-disaster optical and SAR observations.
- 🌍 **Reliable cross-disaster transfer:** couples DamageNet with ReliaDA to adapt labeled historical knowledge to unseen events.
- 🏆 **Strong accuracy:** reaches **67.18% mIoU** with PVTv2-b3 and **60.15% mIoU** with ResNet-18.

## 🔥 News

- **2026-08-07:** Renamed and aligned the public codebase with the DisasterEO manuscript, including model modules, training stages, configurations, inference commands, and documentation.
- **2025-03-09:** Released the initial code, dataset, and model weights.

## 🎬 Qualitative Results

<p align="center">
  <a href="https://github.com/user-attachments/assets/3f40842c-b0d3-4548-a405-930d1b0bf18b">
    <img src="./assets/disastereo_demo.gif" width="1000" alt="Automatically looping DisasterEO building damage assessment results">
  </a>
</p>

## 👀 Overview

DisasterEO assesses building damage from the first usable observations: pre-disaster optical imagery plus early, potentially degraded post-disaster optical and SAR data. **DamageNet** separates stable structure from damage evidence, while **ReliaDA** transfers that knowledge to unlabeled events through confidence-filtered pseudo-labels, domain alignment, and EMA stabilization.

```mermaid
flowchart LR
    A["Pre-disaster optical"] --> D["DamageNet<br/>SIE · TDD · CRLA"]
    B["Early post-disaster optical"] --> D
    C["Early post-disaster SAR"] --> D
    D --> R["ReliaDA<br/>CPG · DAD · EMA"]
    R --> O["Background · Intact · Damaged · Destroyed"]
```

## 📊 Results

### Global cross-disaster benchmark

| Method | Backbone | OA | mF1 | mIoU | Weights |
|:---:|:---:|:---:|:---:|:---:|:---:|
| DamageNet | MobileNetv4 | 92.59 | 67.22 | 54.41 | [Download](https://drive.google.com/file/d/1nA4hW5w-32yXguO21BsJpyzk9gA5N7Nq/view?usp=sharing) |
| DamageNet | ResNet-18 | 92.60 | 68.02 | 55.10 | [Download](https://drive.google.com/file/d/13zMy3p1qwd8eWNJCoLhmX_Op5zUw5SpX/view?usp=drive_link) |
| DamageNet | PVTv2-b3 | 93.90 | 71.62 | 59.00 | [Download](https://drive.google.com/file/d/1jbhKC7sTcDCaHPbHx38j6b53C0HwpEex/view?usp=sharing) |
| DisasterEO | MobileNetv4 | 92.23 | 70.08 | 56.71 | [Download](https://drive.google.com/file/d/1zhX2R8poxp2z9Gd5s8AOCon41Dzt-JfX/view?usp=sharing) |
| DisasterEO | ResNet-18 | 93.38 | 73.28 | 60.15 | [Download](https://drive.google.com/file/d/1gTMxqo1-yAZsJgUjV3X44uAyaKo7nsgm/view?usp=sharing) |
| **DisasterEO** | **PVTv2-b3** | **94.95** | **79.08** | **67.18** | [Download](https://drive.google.com/file/d/1LRNwDuC1ixcnL7aiRrIwpD-3QoLlXi4K/view?usp=drive_link) |

All values are percentages. DamageNet is the source-trained model; DisasterEO combines DamageNet with ReliaDA.

### Timeliness

| Observation setting | Mean optical availability | DisasterEO mIoU |
|:---:|:---:|:---:|
| Later, clearer post-disaster optical imagery | 6.3 days | 64.91 |
| **Early, timely post-disaster optical imagery** | **2.0 days** | **60.15** |

The early setting advances mean data availability by **4.3 days** while retaining stronger performance than the evaluated late-image baselines.

### Independent local case

The 2025 Southern California wildfires are excluded from source training, target adaptation, model selection, and hyperparameter tuning. DisasterEO with PVTv2-b3 achieves **94.69% OA**, **63.14% mF1**, and **53.70% mIoU** in this independent evaluation. [Download weights](https://drive.google.com/file/d/1Wly0jafTLFumS5n3ZD8OZPGlXPudx7jB/view?usp=sharing).

## 🌍 Dataset

The benchmark contains **13 global disaster events from 2020 to 2024**, representing approximately **282,574 buildings** across five natural hazards and two human-induced disaster types. Ten events form the labeled source domains; the Hawaii and Boulder wildfires and the Derna flood form the unlabeled target domains. The 2025 Southern California wildfires are reserved as an independent local case.

Each sample contains:

1. Pre-disaster optical imagery
2. Timely post-disaster optical imagery
3. Timely post-disaster SAR imagery
4. Building damage labels

<p align="center">
  <img src="./assets/area.jpg" width="820" alt="Global DisasterEO benchmark and Southern California local case">
</p>

Download the study dataset from [Zenodo](https://zenodo.org/records/18918459). The global benchmark extends [BRIGHT](https://essd.copernicus.org/articles/17/6217/2025/essd-17-6217-2025.html) with timely post-disaster optical observations.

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

Set `root_dir` and `gpu_ids` in the selected YAML file, then run both training stages:

```bash
bash train_disastereo.sh configs/disastereo_resnet18.yaml
```

Alternative backbones:

```bash
bash train_disastereo.sh configs/disastereo_mobilenetv4.yaml
bash train_disastereo.sh configs/disastereo_pvtv2_b3.yaml
```

Each run first trains **DamageNet** on labeled source events, then applies **ReliaDA** to the unlabeled target events. The principal checkpoints are:

```text
best_damagenet.pth
best_disastereo.pth
```

If pretrained backbone downloads are blocked in your region:

```bash
HF_ENDPOINT=https://hf-mirror.com \
  bash train_disastereo.sh configs/disastereo_resnet18.yaml
```

### Inference

#### Global target events

```bash
python script/infer_disastereo.py \
  --dataset-root /path/to/DisasterEO \
  --train-list /path/to/DisasterEO/DisasterSet/train.txt \
  --val-list /path/to/DisasterEO/DisasterSet/val.txt \
  --checkpoint /path/to/best_disastereo.pth \
  --backbone resnet18.fb_swsl_ig1b_ft_in1k \
  --output-dir ./inference_results
```

The default event prefixes evaluate Hawaii, Derna, and Boulder. Override them with `--target-events`, for example `--target-events hawaii`.

#### Independent Southern California case

```bash
python script/infer_local_case.py \
  --dataset-root /path/to/DisasterEO \
  --sample-list /path/to/DisasterEO/LA_WildFire/target_domain.txt \
  --checkpoint /path/to/best_disastereo.pth \
  --backbone pvt_v2_b3.in1k \
  --output-dir ./inference_results/local_case
```

Raw class maps and colorized predictions are saved in timestamped `raw/` and `color/` directories.

## 🗂️ Code Structure

```text
configs/
|-- disastereo_resnet18.yaml
|-- disastereo_mobilenetv4.yaml
`-- disastereo_pvtv2_b3.yaml
model/disastereo/
|-- damagenet.py
|-- structure_decoder.py
|-- damage_decoder.py
|-- domain_discriminator.py
`-- _module/
    |-- spatial_interaction_encoder.py
    `-- change_routed_linear_attention.py
script/disastereo/
|-- train_damagenet.py
|-- train_reliada.py
`-- inference.py
script/
|-- train_disastereo.py
|-- infer_disastereo.py
`-- infer_local_case.py
```

## 🤝 Acknowledgements

We thank [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT), Capella Space Open Data, Umbra Open Data, the Vantor Open Data Program, Google Earth, and Los Angeles County for the data resources used to construct and validate the benchmark.

## 📄 Citation

If DisasterEO supports your research, please cite the manuscript:

```bibtex
@misc{wang2026disastereo,
  title  = {DisasterEO: Reliable Early Building Damage Assessment From Degraded Multimodal Earth Observations},
  author = {Wang, Zijie and He, Wei and Chen, Hongruixuan and Li, Jiepan and Zhang, Liangpei},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/KotlinWang/DisasterEO}
}
```

## 📬 Contact

For questions, contact **Zijie Wang** (`zijie.wang@whu.edu.cn`) or **Wei He** (`weihe1990@whu.edu.cn`).
