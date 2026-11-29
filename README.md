<h1 align="center">Before Clear Imagery Arrives: DisasterEO for Cross-Disaster Building Damage Assessment</h1>

<p align="center">Zijie Wang · Wei He · Hongruixuan Chen · Jiepan Li · Liangpei Zhang</p>

<table>
  <tr>
    <td width="50%" valign="top">
      <strong>Nepal Debris Avalanche and Flash Flood</strong><br>
      <a href="https://kotlinwang.github.io/DisasterEO/gyirong-damage-map.html">
        <img src="./assets/gyirong_damage_assessment_demo.gif" width="100%" alt="Animated comparison of imagery and building damage along the Gyirong-Rasuwa border corridor; open the interactive map">
      </a><br>
      <sub>Gyirong-Rasuwa border corridor · August 26, 2026. Select the preview to compare pre- and post-flood imagery on the map, or <a href="./assets/gyirong_damage_assessment_demo.gif">open the full-size animation</a>.</sub>
    </td>
    <td width="50%" valign="top">
      <strong>Eaton Fire and Palisades Fire</strong><br>
      <a href="https://github.com/user-attachments/assets/3f40842c-b0d3-4548-a405-930d1b0bf18b">
        <img src="./assets/disastereo_demo.gif" width="100%" alt="Open the original video showing building damage from the Eaton and Palisades fires">
      </a><br>
      <sub>Los Angeles County, California, USA · January 7, 2025. Select the preview for the original video of the damage assessment.</sub>
    </td>
  </tr>
</table>

<p align="center">
  <a href="https://zenodo.org/records/18918459">Request dataset access (Zenodo)</a> ·
  <a href="#inference-and-evaluation">Inference and evaluation</a> ·
  <a href="https://kotlinwang.github.io/DisasterEO/gyirong-damage-map.html">Explore the Gyirong–Rasuwa damage map</a>
</p>

**DisasterEO** maps building damage before clear post-disaster optical imagery arrives. It pairs pre-event optical imagery with the earliest usable post-event optical observations and synthetic aperture radar (SAR) imagery from the response period.

**Release scope.** This repository runs and evaluates three adapted **DamageNet student** checkpoints. Training either stage, source-only checkpoints, and separate per-event adapted checkpoints are outside this release. The two demonstrations show research examples.

## Overview

**DamageNet** locates buildings from the pre-event optical image. A separate decoder uses all three inputs to distinguish intact, damaged, and destroyed buildings. **ReliaDA** adapts the model to new events without target labels: it filters a moving-average teacher's damage predictions using a confidence threshold for each class and aligns building-localization predictions across events.

![DisasterEO framework showing event imagery at left, DamageNet training above ReliaDA adaptation in the center, and example damage maps at right.](assets/disastereo_framework.png)

*Read the center panels from top to bottom: Stage I uses labeled historical events; Stage II adds imagery, not labels, from the target events. The maps at right show a separate test on the Palisades and Eaton fires, using the source-trained model without local adaptation.*

## Get the data

Each DisasterEO sample includes three co-registered images (pre-event optical, early post-event optical, and post-event SAR) and a pixel-level building-damage mask. The sites span natural and human-caused disasters, including earthquakes, wildfires, explosions, and armed conflict. The benchmark tests whether a model trained on labeled historical events can map damage in a new event from early imagery, without using that event’s labels during adaptation.

![World map of disaster sites above a Los Angeles area map and paired optical and SAR images of the Eaton and Palisades fires.](assets/area.jpg)

*The world-map legend separates source and target events and identifies each disaster type. The lower panels zoom in on the Eaton and Palisades fires, a Southern California test case evaluated separately from the global benchmark.*

The benchmark extends BRIGHT with early post-disaster optical imagery and covers 282,574 buildings across 13 events, seven disaster categories, and four continents. Obtain an authorized copy with matching split files and imagery through the authors. File access is restricted. The source archive contains code and illustration media. Google Earth imagery remains subject to the provider's terms. [Zenodo record](https://zenodo.org/records/18918459) · [BRIGHT](https://essd.copernicus.org/articles/17/6217/2025/essd-17-6217-2025.html) · [Google Earth Additional Terms](https://www.google.com/help/terms_maps-earth/) · [Google Geo Guidelines](https://about.google/brand-resource-center/products-and-services/geo-guidelines/)

Pass `--dataset-root` the `DisasterSet/` directory or its parent. The two UTF-8 split files list one sample stem per line. This is the layout for a stem called `sample`. [Data loader](disastereo/data.py)

```text
DisasterSet/
  train.txt
  val.txt
  pre-event/sample_pre_disaster.tif
  post-event-opt/sample_post_disaster_opt.tif
  post-event-sar/sample_post_disaster_sar.tif
  target/sample_building_damage.tif
```

Use a single-band mask of integer IDs: Background (0), Intact (1), Damaged (2), and Destroyed (3). Integer IDs outside 0–3 are ignored and counted separately. Full evaluation selects 250 tiles from both split files by event prefix: Hawaii wildfire (`hawaii`, 65), Derna flood (`libya`, 111), and Boulder wildfire (`marshall`, 74).

## Inference and evaluation

### Install

Run from the repository root. The CPU commands were checked on Apple silicon with Python 3.13. On Linux, select a CPU or CUDA wheel for the PyTorch/torchvision pair specified in the requirements before installing the remaining packages. [Requirements](requirements.txt) · [PyTorch wheel selector](https://pytorch.org/get-started/previous-versions/)

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Checkpoints

The weights are provided separately as `DisasterEO-weights.zip`. Unzip it into the repository root to create the following three files. Alternatively, point `--weights-dir` at the directory containing the extracted `.pth` files. Obtain the archive from the authors. [Expected SHA-256 hashes](weights/SHA256SUMS)

| `--backbone` | Path relative to the repository root | Bytes |
| :--- | :--- | ---: |
| `MobileNetV4` | `weights/DisasterEO-MobileNetV4.pth` | 156,054,507 |
| `ResNet-18` | `weights/DisasterEO-ResNet-18.pth` | 235,004,682 |
| `PVTv2-B3` | `weights/DisasterEO-PVTv2-B3.pth` | 486,959,603 |

```bash
python -m disastereo verify
python -m disastereo smoke --device cpu
```

`verify` checks the size and SHA-256 of each weight file using only Python's standard library. `smoke` checks both heads on synthetic 64×64 inputs after matching all checkpoint keys, shapes, and dtypes and loading with `weights_only=True` and `strict=True`. Both commands accept `--backbone` to check one model. The architecture is built with `pretrained=False` and uses only the supplied weights. [Checkpoint loader](disastereo/checkpoints.py)

### Predict one tile

```bash
python -m disastereo predict --backbone MobileNetV4 --device cpu \
  --pre-optical pre_disaster.tif \
  --post-optical post_disaster_opt.tif \
  --post-sar post_disaster_sar.tif \
  --output results/damage.png
```

Provide registered pre-event and post-event 8-bit RGB imagery and single-band post-event SAR on the 0–255 scale. Use matching square tiles with side length divisible by 32. Preprocessing uses the first three optical bands, repeats the SAR band, and applies ImageNet normalization at native size. The output PNG contains raw class IDs without a color map or geospatial metadata.

### Evaluate a checkpoint

With the authorized benchmark data, the following CUDA commands select the recorded precision for each backbone. `--device cpu --precision fp32` runs on CPU. The BF16 result requires a compatible CUDA GPU.

```bash
python -m disastereo evaluate --backbone MobileNetV4 --device cuda --precision fp32 \
  --seed 0 --dataset-root /path/to/dataset --output results/MobileNetV4.json
python -m disastereo evaluate --backbone ResNet-18 --device cuda --precision bf16 \
  --seed 0 --dataset-root /path/to/dataset --output results/ResNet-18.json
python -m disastereo evaluate --backbone PVTv2-B3 --device cuda --precision fp32 \
  --seed 0 --dataset-root /path/to/dataset --output results/PVTv2-B3.json
```

The default evaluation runs native 1024×1024 tiles with batch size 1 and no test-time augmentation. ResNet-18 follows `train.txt` then `val.txt` with case-sensitive prefix selection. The other two checkpoints group tiles in Hawaii, Libya, and Marshall order, keeping split-file order within each group. MobileNetV4 and PVTv2-B3 use routing noise at inference. Seed, sample order, precision, and hardware can affect the outputs.

For diagnostics, add `--subset-list subset.txt` to an `evaluate` command. List the target tile stems in the desired order using the same layer layout and matching tile sizes. The output records the actual tile size and counts and labels the run `diagnostic_subset`.

The evaluator writes one JSON result with per-event confusion matrices and pooled metrics derived from their sum. Four-class OA, mF1, and mIoU include Background. Foreground mF1 and mIoU average the three damage classes, with false positives on Background included. Foreground OA uses ground-truth building pixels as its denominator. Building IoU compares building versus background after merging the three damage IDs. [Metric implementation](disastereo/metrics.py)

## Benchmark results

An earlier evaluation of these checkpoint files used all 250 tiles on an RTX 3090 with PyTorch 2.5.1+cu121 and torchvision 0.20.1+cu121. The current installation was checked locally with CPU inference and diagnostic evaluation. The reference and current runtimes can differ in their predictions.

| Backbone | Reference precision | Reference four-class mIoU (%) | Reference foreground mIoU (%) | Manuscript Table III foreground mIoU (%) |
| :--- | :--- | ---: | ---: | ---: |
| MobileNetV4 | FP32 | 56.7231 | 44.2597 | 44.25 |
| ResNet-18 | BF16 | 61.0202 | 49.6661 | 49.67 |
| PVTv2-B3 | FP32 | 67.1694 | 57.5278 | 57.54 |

The manuscript describes independent adaptation for each target event with target labels reserved for evaluation. These three supplied checkpoints each use one set of weights across all target events. The ResNet-18 checkpoint was selected at epoch 23 using labels from the pooled target samples, which overlap the evaluation set. Its seven Table III quality metrics match at the reported precision, and its parameter count is 58.55M versus 57.36M in the manuscript. MobileNetV4 and PVTv2-B3 are legacy adapted students with results close to the corresponding Table III rows. The archived legacy training code also uses target labels for checkpoint selection. The exact training versions for those two checkpoints are unverified.

## Citation

```bibtex
@misc{wang2026disastereo,
  title  = {Before Clear Imagery Arrives: DisasterEO for Cross-Disaster Building Damage Assessment},
  author = {Wang, Zijie and He, Wei and Chen, Hongruixuan and Li, Jiepan and Zhang, Liangpei},
  year   = {2026},
  note   = {Manuscript GRSM-2026-00203},
  url    = {https://github.com/KotlinWang/DisasterEO}
}
```

## Acknowledgements

We thank [BRIGHT](https://github.com/ChenHongruixuan/BRIGHT), Capella Space Open Data, Umbra Open Data, the Vantor Open Data Program, Google Earth, and Los Angeles County for the data resources used to construct and validate the benchmark.

The archived ResNet-18 training configuration specifies Facebook Research's SWSL initialization. The upstream pretrained weights are licensed under CC BY-NC 4.0. [Upstream model and license](https://github.com/facebookresearch/semi-supervised-ImageNet1K-models#license)
