import os

import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset.make_data_loader_baseline import MultimodalDamageAssessmentDataset
from model.disastereo import build_damagenet
from .experiment import (
    dataset_options,
    select_post_disaster_evidence,
)

import util_func.lovasz_loss as L


class DamageNetTrainer:
    """Train DamageNet on labeled historical disaster events."""

    def __init__(self, cfg, fabric, model_save_path):
        self.source_data_name_list = cfg["source_data_name_list"]

        self.cfg = cfg
        self.fabric = fabric
        self.model_save_path = model_save_path
        self.epochs = cfg["damagenet_epochs"]

        with self.fabric.device:
            self.deep_model = build_damagenet(
                cfg,
                eval_size=cfg.get("damagenet_eval_size", 1024),
            )

        if cfg["resume"]:
            if not os.path.isfile(cfg["resume_path"]):
                raise FileNotFoundError(
                    f"Resume checkpoint not found: {cfg['resume_path']}"
                )
            self._load_model(self.deep_model, cfg["resume_path"])

        self.optim = optim.AdamW(
            self.deep_model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optim,
            T_0=15,
            T_mult=2,
        )
        self.deep_model = self.fabric.setup_module(self.deep_model)
        self.optim = self.fabric.setup_optimizers(self.optim)

    def _load_model(self, model, path=None):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if "state_dict" in checkpoint:
            checkpoint = checkpoint["state_dict"]
        missing, unexpected = model.load_state_dict(checkpoint, strict=False)
        if missing or unexpected:
            raise RuntimeError(
                f"Checkpoint mismatch for {path}: "
                f"{len(missing)} missing and {len(unexpected)} unexpected keys."
            )

    def seg_loss(self, pred, label):
        ce_loss_clf = F.cross_entropy(pred, label, ignore_index=255)
        lovasz_loss_clf = L.lovasz_softmax(F.softmax(pred, dim=1), label, ignore=255)
        return ce_loss_clf + 0.75 * lovasz_loss_clf

    def training(self):
        torch.cuda.empty_cache()
        train_dataset = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.source_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="train",
            **dataset_options(self.cfg),
        )
        train_data_loader = DataLoader(
            train_dataset,
            batch_size=self.cfg["train_batch_size"],
            shuffle=True,
            pin_memory=True,
            num_workers=self.cfg["num_workers"],
            drop_last=True,
        )
        train_data_loader = self.fabric.setup_dataloaders(train_data_loader)
        if len(train_data_loader) == 0:
            raise ValueError("DamageNet received an empty source data loader.")

        for epoch in range(self.epochs):
            if self.fabric.global_rank == 0:
                loop = tqdm(train_data_loader, total=len(train_data_loader))
            else:
                loop = train_data_loader
            total_loss = 0.0
            optimization_steps = 0

            for i, data in enumerate(loop):
                (
                    pre_change_imgs,
                    post_opt_change_imgs,
                    post_sar_change_imgs,
                    labels_loc,
                    labels_clf,
                    _,
                ) = data

                self.optim.zero_grad()

                labels1 = labels_clf.clone()
                labels1[labels1 != 1] = 0
                labels2 = labels_clf.clone()
                labels2[labels2 != 2] = 0
                labels3 = labels_clf.clone()
                labels3[labels3 != 3] = 0

                pre_change_imgs = self.fabric.to_device(pre_change_imgs)
                post_opt_change_imgs = self.fabric.to_device(post_opt_change_imgs)
                post_sar_change_imgs = self.fabric.to_device(post_sar_change_imgs)
                post_opt_change_imgs, post_sar_change_imgs = (
                    select_post_disaster_evidence(
                        post_opt_change_imgs,
                        post_sar_change_imgs,
                        self.cfg.get("post_disaster_evidence", "optical_sar"),
                    )
                )
                labels_loc = self.fabric.to_device(labels_loc).long()
                labels_clf = self.fabric.to_device(labels_clf).long()
                labels1 = self.fabric.to_device(labels1).long()
                labels2 = self.fabric.to_device(labels2).long()
                labels3 = self.fabric.to_device(labels3).long()

                valid_labels_clf = (labels_clf != 255).any()
                if not valid_labels_clf:
                    continue

                inputs = torch.cat(
                    [pre_change_imgs, post_opt_change_imgs, post_sar_change_imgs], dim=0
                )
                loc_main, clf_main, out_1, out_2, out_3 = self.deep_model(inputs)

                loss_clf = self.seg_loss(clf_main, labels_clf)
                final_loss = loss_clf
                if loc_main is not None:
                    loss_loc = self.seg_loss(loc_main, labels_loc)
                    final_loss = final_loss + loss_loc
                if all(output is not None for output in (out_1, out_2, out_3)):
                    loss_clf_1 = F.mse_loss(
                        out_1,
                        labels1.unsqueeze(1).float(),
                    )
                    loss_clf_2 = F.mse_loss(
                        out_2,
                        labels2.unsqueeze(1).float(),
                    )
                    loss_clf_3 = F.mse_loss(
                        out_3,
                        labels3.unsqueeze(1).float(),
                    )
                    final_loss = (
                        final_loss
                        + 0.5 * loss_clf_1
                        + loss_clf_2
                        + 0.75 * loss_clf_3
                    )

                self.fabric.backward(final_loss)
                self.optim.step()

                total_loss += self.fabric.all_reduce(
                    final_loss, reduce_op="mean"
                ).item()
                optimization_steps += 1

                if self.fabric.global_rank == 0:
                    loop.set_description(f"Epoch [{epoch + 1}/{self.epochs}]")
                    avg_loss = total_loss / optimization_steps
                    current_lr = self.lr_scheduler.get_last_lr()[0]
                    loop.set_postfix(loss=avg_loss, lr=current_lr)

            if optimization_steps == 0:
                raise ValueError(
                    "DamageNet found no valid labeled samples in this epoch."
                )

            self.lr_scheduler.step()
            self.fabric.save(
                os.path.join(self.model_save_path, "last_damagenet.pth"),
                self.deep_model.state_dict(),
            )

            if self.fabric.global_rank == 0:
                loss_logger = {
                    "DamageNet/Epoch": epoch + 1,
                    "DamageNet/Loss": avg_loss,
                }
                self.fabric.log_dict(loss_logger)
            self.fabric.barrier()

        final_path = os.path.join(self.model_save_path, "damagenet_final.pth")
        self.fabric.save(final_path, self.deep_model.state_dict())
        self.fabric.print(
            f"DamageNet training complete at the pre-registered final epoch: {final_path}"
        )
        self.fabric.barrier()


def train_damagenet(cfg, fabric, model_save_path):
    trainer = DamageNetTrainer(cfg, fabric, model_save_path)
    trainer.training()
