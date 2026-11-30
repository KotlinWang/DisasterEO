<h1 align="center">🛰️ Before Clear Imagery Arrives: DisasterEO<br>for Cross-Disaster Building Damage Assessment</h1>

<p align="center">
  <b>Zijie Wang</b><sup>1</sup>,
  <b>Wei He</b><sup>1,†</sup>,
  <b>Hongruixuan Chen</b><sup>2,3</sup>,
  <b>Jiepan Li</b><sup>1</sup>, and
  <b>Liangpei Zhang</b><sup>1</sup>
</p>

<p align="center">
  <b><sup>1</sup> The State Key Laboratory of Information Engineering in Surveying, Mapping and Remote Sensing, Wuhan University</b><br>
  <b><sup>2</sup> Graduate School of Frontier Sciences, The University of Tokyo</b><br>
  <b><sup>3</sup> RIKEN Center for Advanced Intelligence Project (AIP), RIKEN</b><br>
  <sup>†</sup> Corresponding author: Wei He
</p>

<p align="center">
  <a href="#test-on-main"><img src="https://img.shields.io/badge/Python-3.13-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.13"></a>
  <a href="requirements.txt"><img src="https://img.shields.io/badge/PyTorch-2.13.0-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.13.0"></a>
  <a href="https://github.com/KotlinWang/DisasterEO/blob/7271ea492307716ab56fd5d67176b8b66b14e96a/disastereo/__main__.py#L37-L48"><img src="https://img.shields.io/badge/CUDA-optional-76B900?style=flat&amp;logo=nvidia&amp;logoColor=white" alt="CUDA optional"></a>
  <a href="#project-overview"><img src="https://img.shields.io/badge/Benchmark-13%20events-2563EB?style=flat" alt="Benchmark 13 events"></a>
  <a href="https://zenodo.org/records/18918459"><img src="https://img.shields.io/badge/Dataset-Zenodo-B31B1B?style=flat&amp;logo=zenodo&amp;logoColor=white" alt="Dataset Zenodo"></a>
</p>

<table align="center">
  <tr>
    <td width="50%" align="center"><a href="https://kotlinwang.github.io/DisasterEO/gyirong-damage-map.html"><img src="assets/gyirong_damage_assessment_demo.gif" width="100%" alt="Compare building damage along the Gyirong–Rasuwa border corridor on the interactive map"></a></td>
    <td width="50%" align="center"><a href="https://github.com/user-attachments/assets/3f40842c-b0d3-4548-a405-930d1b0bf18b"><img src="assets/disastereo_demo.gif" width="100%" alt="Open the original video of building damage from the Eaton and Palisades fires in Los Angeles County"></a></td>
  </tr>
  <tr>
    <td align="center"><sub><b>Nepal Debris Avalanche and Flash Flood</b> · <a href="https://kotlinwang.github.io/DisasterEO/gyirong-damage-map.html">Map</a> / <a href="assets/gyirong_damage_assessment_demo.gif">Full GIF</a></sub></td>
    <td align="center"><sub><b>Eaton Fire and Palisades Fire</b> · <a href="https://github.com/user-attachments/assets/3f40842c-b0d3-4548-a405-930d1b0bf18b">Original video</a></sub></td>
  </tr>
</table>

## 🗞️ News

- 🧪 **2026-11-29** — Released [command-line tools](disastereo/__main__.py) for damage prediction and benchmark evaluation.
- 🗺️ **2026-08-30** — Published an [interactive damage map](https://kotlinwang.github.io/DisasterEO/gyirong-damage-map.html) for five settlements affected by the Nepal debris avalanche and flash flood.
- 💾 **2026-03-09** — Added the [training scripts](https://github.com/KotlinWang/DisasterEO/tree/4790b8ffa224311ec05ed584de55c736d8322126/script) and linked the [Zenodo dataset record](https://zenodo.org/records/18918459).

<a name="project-overview"></a>

## 🌍 Overview

**Dataset.** The DisasterEO benchmark covers 13 events across seven disaster types. Each tile pairs pre-event optical, early post-event optical, and post-event synthetic aperture radar (SAR) imagery with a pixel mask for background and three building states: intact, damaged, or destroyed.

<p align="center">
  <a href="assets/area.jpg"><img src="assets/area.jpg" width="650" alt="World map separating source and target disaster sites, with a Southern California inset and optical and SAR views of Eaton and Palisades"></a><br>
  <sub>The map distinguishes ten source events from three target events. The California fires below are a separate external test.</sub>
</p>

**Method.** **DisasterEO** maps damage before clear post-event optical imagery arrives: pre-event optical imagery shows where buildings stood, while early post-event optical and SAR observations reveal changes. **DamageNet** locates buildings in the pre-event image and grades their damage using all three inputs. **ReliaDA** adapts DamageNet across events by aligning building-location predictions and filtering its teacher’s damage predictions with class-specific confidence thresholds.

<p align="center">
  <a href="assets/disastereo_framework.png"><img src="assets/disastereo_framework.png" width="820" alt="Two-stage framework: DamageNet learns from historical events above; ReliaDA adds unlabeled target imagery below"></a><br>
  <sub>Stage I uses labeled source events. Stage II uses target imagery for pseudo-labeling and alignment.</sub>
</p>

## 🧪 Training & Testing

### Data and weights

- **Dataset:** See the [DisasterEO dataset record on Zenodo](https://zenodo.org/records/18918459) for file access. Use the imagery, masks, and matching `train.txt` and `val.txt` files.
- **Weights:** Choose the checkpoint for your backbone: [ResNet-18](https://drive.google.com/file/d/1_zq5aq4I1gXPyoCJ2Sgzl7oWChCj0nHQ/view?usp=drive_link), [PVTv2-B3](https://drive.google.com/file/d/14AK0jmqklRk9HC0CRvnGu_VyDuESWBu3/view?usp=drive_link), or [MobileNetV4](https://drive.google.com/file/d/1sPydBuUx6wLTkCO-N0llKF-cvXbytidE/view?usp=drive_link). Save the `.pth` file in `weights/` at the repository root without renaming it. [Checkpoint protocol and provenance](https://github.com/KotlinWang/DisasterEO/blob/4cf43ee05236992ea081124871f95cfff8720631/README.md?plain=1#L126-L154)

### Train at the pinned revision

From the root of a full clone, create a separate training checkout:

```bash
git worktree add --detach ../DisasterEO-train fa0a890eea075d59f5e0fca502bfe40a099e9c34
cd ../DisasterEO-train
```

In this directory, follow the [Python 3.12 / PyTorch 2.8 setup](https://github.com/KotlinWang/DisasterEO/blob/fa0a890eea075d59f5e0fca502bfe40a099e9c34/README.md?plain=1#L225-L233) using the [training requirements](https://github.com/KotlinWang/DisasterEO/blob/fa0a890eea075d59f5e0fca502bfe40a099e9c34/requirements.txt). Set `root_dir` to the parent of `DisasterSet/` and `gpu_ids` to your GPU ID in the [ResNet-18 config](https://github.com/KotlinWang/DisasterEO/blob/fa0a890eea075d59f5e0fca502bfe40a099e9c34/configs/disastereo_resnet18.yaml), then run:

```bash
bash train_disastereo.sh configs/disastereo_resnet18.yaml
```

### Test on main

To evaluate the released checkpoints, run these commands from the root of the `main` checkout.

```bash
python3.13 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements.txt
python -m disastereo evaluate --backbone MobileNetV4 \
  --dataset-root /path/to/DisasterSet --output results/MobileNetV4.json
```

## 📜 Acknowledgements

We thank the following data providers for making this benchmark and its validation possible:

- **[BRIGHT](https://github.com/ChenHongruixuan/BRIGHT)**, the benchmark we extend with early post-disaster optical imagery.
- **Capella Space Open Data**, **Umbra Open Data**, and the **Vantor Open Data Program**.
- **Google Earth:** We thank Google and the imagery providers credited in Google Earth for the high-resolution imagery we used to interpret building damage.
- **Los Angeles County** for reference data used in the Southern California wildfire case study.

> When using Google Earth imagery, keep the on-image attribution to Google and the imagery providers listed for that view. See the [Google Maps/Earth Additional Terms](https://www.google.com/help/terms_maps-earth/) and [Google Geo Guidelines: required attribution](https://about.google/brand-resource-center/products-and-services/geo-guidelines/#required-attribution).

<a name="cite-disastereo"></a>

## 📌 Citation

If you use DisasterEO or its benchmark, please cite the manuscript:

```bibtex
@misc{wang2026disastereo,
  title  = {Before Clear Imagery Arrives: DisasterEO for Cross-Disaster Building Damage Assessment},
  author = {Wang, Zijie and He, Wei and Chen, Hongruixuan and Li, Jiepan and Zhang, Liangpei},
  year   = {2026},
  note   = {Manuscript GRSM-2026-00203},
  url    = {https://github.com/KotlinWang/DisasterEO}
}
```

## 🏛️ License

Zenodo lists the [DisasterEO benchmark dataset](https://zenodo.org/records/18918459) under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.
