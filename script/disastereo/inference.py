import json
import os
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.make_data_loader_baseline import MultimodalDamageAssessmentDataset
from model.disastereo import build_damagenet
from util_func.metrics import Evaluator

from .experiment import select_post_disaster_evidence


DAMAGE_COLORS = {
    0: (255, 255, 255),
    1: (35, 77, 161),
    2: (249, 202, 94),
    3: (218, 80, 37),
}


def read_sample_list(path):
    with open(path, "r", encoding="utf-8") as file:
        return [line.strip() for line in file if line.strip()]


def select_event_samples(sample_names, event_prefixes):
    if not event_prefixes:
        return sample_names
    return [
        name
        for name in sample_names
        if any(name.startswith(prefix) for prefix in event_prefixes)
    ]


class DamageLogitsAdapter(nn.Module):
    """Expose only damage logits so ttach can wrap DamageNet."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, inputs):
        return self.model(inputs)[1]


class DisasterEOInference:
    def __init__(
        self,
        dataset_root,
        sample_names,
        checkpoint,
        output_dir,
        backbone,
        local_case=False,
        hidden_dim=128,
        num_workers=1,
        use_tta=False,
        dataset_dir="DisasterSet",
        post_disaster_evidence="optical_sar",
        damagenet_components=None,
    ):
        if not sample_names:
            raise ValueError("No samples were selected for inference.")
        if not os.path.isfile(checkpoint):
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.evaluator = Evaluator(num_class=4)
        self.post_disaster_evidence = post_disaster_evidence
        self.output_dir = os.path.join(
            output_dir,
            datetime.now().strftime("%Y%m%d_%H%M%S"),
        )
        self.raw_dir = os.path.join(self.output_dir, "raw")
        self.color_dir = os.path.join(self.output_dir, "color")
        os.makedirs(self.raw_dir, exist_ok=True)
        os.makedirs(self.color_dir, exist_ok=True)

        dataset = MultimodalDamageAssessmentDataset(
            dataset_root,
            sample_names,
            crop_size=1024,
            type="test",
            suffix=".tif",
            local_case=local_case,
            dataset_dir=dataset_dir,
        )
        self.data_loader = DataLoader(
            dataset,
            batch_size=1,
            num_workers=num_workers,
            drop_last=False,
        )

        model_config = {
            "backbone": backbone,
            "loc_classes": 2,
            "clf_classes": 4,
            "hidden_dim": hidden_dim,
            "damagenet_components": damagenet_components
            or {"sie": True, "tdd": True, "crla": True},
        }
        self.model = build_damagenet(
            model_config,
            eval_size=1024,
            pretrained=False,
        )
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                "Checkpoint does not match the selected backbone. "
                f"Missing keys: {len(missing)}; unexpected keys: {len(unexpected)}."
            )
        self.model.to(self.device).eval()
        self.predictor = self._build_predictor(use_tta)

    def _build_predictor(self, use_tta):
        adapter = DamageLogitsAdapter(self.model)
        if not use_tta:
            return adapter

        import ttach as tta

        transforms = tta.Compose(
            [
                tta.HorizontalFlip(),
                tta.VerticalFlip(),
                tta.Rotate90(angles=[0, 90, 180, 270]),
            ]
        )
        return tta.SegmentationTTAWrapper(adapter, transforms, merge_mode="mean")

    def run(self):
        self.evaluator.reset()
        with torch.no_grad():
            for data in tqdm(self.data_loader, desc="Inference"):
                pre_opt, post_opt, post_sar, _, labels, sample_names = data
                post_opt, post_sar = select_post_disaster_evidence(
                    post_opt,
                    post_sar,
                    self.post_disaster_evidence,
                )
                inputs = torch.cat(
                    [
                        pre_opt.to(self.device),
                        post_opt.to(self.device),
                        post_sar.to(self.device),
                    ],
                    dim=0,
                )
                logits = self.predictor(inputs)
                prediction = torch.argmax(logits, dim=1).cpu().numpy()
                self.evaluator.add_batch(labels.numpy(), prediction)
                self._save_prediction(prediction[0], sample_names[0])

        metrics = {
            "OA": 100 * self.evaluator.Pixel_Accuracy(),
            "mF1": 100 * self.evaluator.Mean_F1_socore(),
            "mIoU": 100 * self.evaluator.Mean_Intersection_over_Union(),
            "class_IoU": (
                100 * self.evaluator.Intersection_over_Union()
            ).tolist(),
        }
        with open(
            os.path.join(self.output_dir, "metrics.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(metrics, file, indent=2)
            file.write("\n")
        print(
            f"OA: {metrics['OA']:.2f}; mF1: {metrics['mF1']:.2f}; "
            f"mIoU: {metrics['mIoU']:.2f}; class IoU: {metrics['class_IoU']}"
        )
        print(f"Predictions saved to: {self.output_dir}")
        return metrics

    def _save_prediction(self, prediction, sample_name):
        prediction = prediction.astype(np.uint8)
        color = np.zeros((*prediction.shape, 3), dtype=np.uint8)
        for class_id, rgb in DAMAGE_COLORS.items():
            color[prediction == class_id] = rgb

        Image.fromarray(prediction).save(
            os.path.join(self.raw_dir, f"{sample_name}_building_damage.png")
        )
        Image.fromarray(color).save(
            os.path.join(self.color_dir, f"{sample_name}_building_damage.png")
        )
