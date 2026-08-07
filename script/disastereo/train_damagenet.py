import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset.make_data_loader_baseline import MultimodalDamageAssessmentDataset
from model.disastereo import DamageNet

from util_func.metrics import Evaluator
import util_func.lovasz_loss as L


class DamageNetTrainer:
    """Train DamageNet on labeled historical disaster events."""

    def __init__(self, cfg, fabric, model_save_path):
        self.source_data_name_list = cfg["source_data_name_list"]
        self.holdout_data_name_list = cfg["holdout_data_name_list"]

        self.cfg = cfg
        self.fabric = fabric
        self.model_save_path = model_save_path
        self.epochs = cfg["damagenet_epochs"]
        self.is_local_case = cfg.get("local_case", False)

        self.evaluator = Evaluator(num_class=cfg["clf_classes"])

        with self.fabric.device:
            self.deep_model = DamageNet(
                cfg["backbone"],
                cfg["loc_classes"],
                cfg["clf_classes"],
                cfg["hidden_dim"],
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
            self.optim, T_0=15, T_mult=2
        )
        # self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=self.optim, T_max=self.epochs)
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
        best_mIoU = float("-inf")
        best_round = {}
        torch.cuda.empty_cache()
        train_dataset = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.source_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="train",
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

                # loss loc
                loss_loc = self.seg_loss(loc_main, labels_loc)
                # loss clf
                loss_clf = self.seg_loss(clf_main, labels_clf)
                # loss clf aux
                ce_loss_clf_1 = F.mse_loss(out_1, labels1.unsqueeze(1).float())
                ce_loss_clf_2 = F.mse_loss(out_2, labels2.unsqueeze(1).float())
                ce_loss_clf_3 = F.mse_loss(out_3, labels3.unsqueeze(1).float())

                final_loss = (
                    loss_loc
                    + loss_clf
                    + 0.5 * ce_loss_clf_1
                    + ce_loss_clf_2
                    + 0.75 * ce_loss_clf_3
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
            self.deep_model.eval()
            val_mIoU, final_OA, IoU_of_each_class = self.validation()

            if val_mIoU > best_mIoU:
                self.fabric.save(
                    os.path.join(self.model_save_path, "best_damagenet.pth"),
                    self.deep_model.state_dict(),
                )
                best_mIoU = val_mIoU
                best_round = {
                    "best iter": epoch + 1,
                    "best mIoU": str(np.around(val_mIoU * 100, 2)),
                    "best OA": str(np.around(final_OA * 100, 2)),
                    "best sub class IoU": str(np.around(IoU_of_each_class * 100, 2)),
                }
            else:
                self.fabric.save(
                    os.path.join(self.model_save_path, "last_damagenet.pth"),
                    self.deep_model.state_dict(),
                )
            self.fabric.print(best_round)

            if self.fabric.global_rank == 0:
                loss_logger = {
                    "DamageNet/Epoch": epoch + 1,
                    "DamageNet/mIoU": val_mIoU * 100,
                    "DamageNet/OA": final_OA * 100,
                    "DamageNet/Background": IoU_of_each_class[0] * 100,
                    "DamageNet/Intact": IoU_of_each_class[1] * 100,
                    "DamageNet/Damaged": IoU_of_each_class[2] * 100,
                    "DamageNet/Destroyed": IoU_of_each_class[3] * 100,
                    "DamageNet/Loss": avg_loss,
                }
                self.fabric.log_dict(loss_logger)
            self.deep_model.train()
            self.fabric.barrier()

    def validation(self):
        self.fabric.print("---------starting validation-----------")
        self.evaluator.reset()
        dataset = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.holdout_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="test",
            local_case=self.is_local_case,
        )
        val_data_loader = DataLoader(
            dataset,
            batch_size=self.cfg["eval_batch_size"],
            pin_memory=True,
            num_workers=self.cfg["num_workers"],
            drop_last=False,
        )
        val_data_loader = self.fabric.setup_dataloaders(val_data_loader)
        torch.cuda.empty_cache()

        with torch.no_grad():
            if self.fabric.global_rank == 0:
                loader = tqdm(val_data_loader, desc="Validating")
            else:
                loader = val_data_loader
            for data in loader:
                (
                    pre_change_imgs,
                    post_opt_change_imgs,
                    post_sar_change_imgs,
                    labels_loc,
                    labels_clf,
                    _,
                ) = data

                pre_change_imgs = self.fabric.to_device(pre_change_imgs)
                post_opt_change_imgs = self.fabric.to_device(post_opt_change_imgs)
                post_sar_change_imgs = self.fabric.to_device(post_sar_change_imgs)
                labels_loc = self.fabric.to_device(labels_loc).long()
                labels_clf = self.fabric.to_device(labels_clf).long()

                inputs = torch.cat(
                    [pre_change_imgs, post_opt_change_imgs, post_sar_change_imgs], dim=0
                )
                _, output_clf, _, _, _ = self.deep_model(inputs)

                output_clf = output_clf.data.cpu().numpy()
                output_clf = np.argmax(output_clf, axis=1)
                labels_clf = labels_clf.cpu().numpy()

                self.evaluator.add_batch(labels_clf, output_clf)

        final_OA = self.evaluator.Pixel_Accuracy()
        IoU_of_each_class = self.evaluator.Intersection_over_Union()
        mIoU = self.evaluator.Mean_Intersection_over_Union()

        final_OA = self.fabric.all_reduce(final_OA, reduce_op="mean").item()
        IoU_of_each_class[0] = self.fabric.all_reduce(
            IoU_of_each_class[0], reduce_op="mean"
        ).item()
        IoU_of_each_class[1] = self.fabric.all_reduce(
            IoU_of_each_class[1], reduce_op="mean"
        ).item()
        IoU_of_each_class[2] = self.fabric.all_reduce(
            IoU_of_each_class[2], reduce_op="mean"
        ).item()
        IoU_of_each_class[3] = self.fabric.all_reduce(
            IoU_of_each_class[3], reduce_op="mean"
        ).item()
        mIoU = self.fabric.all_reduce(mIoU, reduce_op="mean").mean().item()

        self.fabric.print(
            f"Val: OA is {np.around(100 * final_OA, 2)}, mIoU is {np.around(100 * mIoU, 2)}, sub class IoU is {np.around(100 * IoU_of_each_class, 2)}"
        )

        return mIoU, final_OA, IoU_of_each_class


def train_damagenet(cfg, fabric, model_save_path):
    trainer = DamageNetTrainer(cfg, fabric, model_save_path)
    trainer.training()
