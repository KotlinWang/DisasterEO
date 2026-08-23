import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.make_data_loader_baseline import MultimodalDamageAssessmentDataset
from model.disastereo import build_damagenet, component_flags
from model.disastereo.domain_discriminator import DomainAdversarialDiscriminator
import util_func.lovasz_loss as L

from .experiment import (
    dataset_options,
    reliada_component_flags,
    select_post_disaster_evidence,
)


class ReliaDATrainer:
    def __init__(self, cfg, fabric, model_save_path):
        self.source_data_name_list = cfg["source_data_name_list"]
        self.target_unlabeled_data_name_list = cfg[
            "target_unlabeled_data_name_list"
        ]

        self.cfg = cfg
        self.fabric = fabric
        self.model_save_path = model_save_path
        self.epochs = cfg["reliada_epochs"]
        self.components = reliada_component_flags(cfg)
        if not all(component_flags(cfg).values()):
            raise ValueError(
                "ReliaDA component experiments require the complete DamageNet "
                "architecture (SIE + TDD + CRLA)."
            )

        # build models on device
        with self.fabric.device:
            self.tea_model = (
                build_damagenet(
                    cfg,
                    eval_size=cfg["tea_eval_size"],
                )
                if self.components["cpg"]
                else None
            )
            self.stu_model = build_damagenet(
                cfg,
                eval_size=cfg["stu_eval_size"],
            )
            self.discriminator = (
                DomainAdversarialDiscriminator(
                    num_classes=cfg["loc_classes"],
                    ndf=128,
                )
                if self.components["dad"]
                else None
            )

            if cfg["resume"]:
                if not cfg["resume_path"] or not os.path.isfile(cfg["resume_path"]):
                    raise FileNotFoundError(
                        f"Resume checkpoint not found: {cfg['resume_path']}"
                    )
                self._load_model(self.stu_model, cfg["resume_path"])
                if self.tea_model is not None:
                    teacher_path = cfg["resume_path"].replace(
                        ".pth",
                        "_teacher.pth",
                    )
                    if os.path.isfile(teacher_path):
                        self._load_model(self.tea_model, teacher_path)
                    else:
                        self._load_model(self.tea_model, copy_from=self.stu_model)
            else:
                damagenet_model_path = cfg.get(
                    "damagenet_init_checkpoint"
                ) or os.path.join(
                    self.model_save_path,
                    "damagenet_final.pth",
                )
                if not os.path.isfile(damagenet_model_path):
                    raise FileNotFoundError(
                        f"DamageNet checkpoint not found: {damagenet_model_path}"
                    )
                self._load_model(self.stu_model, damagenet_model_path)
                if self.tea_model is not None:
                    self._load_model(self.tea_model, copy_from=self.stu_model)

            if self.tea_model is not None:
                for param in self.tea_model.parameters():
                    param.requires_grad = False

        # optimizers
        self.optim_seg = optim.AdamW(
            self.stu_model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        self.optim_disc = (
            optim.AdamW(
                self.discriminator.parameters(),
                lr=cfg["learning_rate"] * cfg["disc_lr_scale"],
                weight_decay=cfg["weight_decay"],
            )
            if self.discriminator is not None
            else None
        )

        self.lr_scheduler_seg = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optim_seg,
            T_0=15,
            T_mult=2,
        )
        self.lr_scheduler_disc = (
            torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
                self.optim_disc,
                T_0=15,
                T_mult=2,
            )
            if self.optim_disc is not None
            else None
        )

        # fabric wrap
        self.stu_model = self.fabric.setup_module(self.stu_model)
        self.optim_seg = self.fabric.setup_optimizers(self.optim_seg)
        if self.discriminator is not None:
            self.discriminator = self.fabric.setup_module(self.discriminator)
            self.optim_disc = self.fabric.setup_optimizers(self.optim_disc)

        # losses & params
        self.bce_loss = (
            torch.nn.BCEWithLogitsLoss() if self.components["dad"] else None
        )
        self.ema_base = cfg["ema_decay"]
        self.sup_only_epoch = cfg["sup_only_epoch"]
        self.ema_update_freq = cfg["ema_update_freq"]
        self.kd_temperature = cfg["kd_temperature"]
        self.kd_alpha = cfg["kd_alpha"]
        self.distillation_start_epoch = cfg["distillation_start_epoch"]

        self.class_thresholds = np.array(cfg["class_thresholds"])
        assert len(self.class_thresholds) == cfg["clf_classes"], (
            "class_thresholds should have length equal to number of classes"
        )

        self.grad_acc_steps = max(1, cfg["gradient_accumulation_steps"])

    def _load_model(self, model, path=None, copy_from=None):
        if path and os.path.isfile(path):
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            if "state_dict" in checkpoint:
                checkpoint = checkpoint["state_dict"]
            missing, unexpected = model.load_state_dict(checkpoint, strict=False)
            if missing or unexpected:
                raise RuntimeError(
                    f"Checkpoint mismatch for {path}: "
                    f"{len(missing)} missing and {len(unexpected)} unexpected keys."
                )
        elif copy_from is not None:
            model.load_state_dict(
                {k: v.clone() for k, v in copy_from.state_dict().items()}
            )

    def seg_loss(self, pred, label):
        ce_loss_clf = F.cross_entropy(pred, label, ignore_index=255)
        lovasz_loss_clf = L.lovasz_softmax(F.softmax(pred, dim=1), label, ignore=255)
        return ce_loss_clf + 0.75 * lovasz_loss_clf

    def kd_loss(self, student_logits, teacher_logits, temperature=1.0):
        teacher_logits_scaled = teacher_logits / temperature
        student_logits_scaled = student_logits / temperature
        return F.mse_loss(student_logits_scaled, teacher_logits_scaled)

    def update_ema(self, epoch, step):
        if (
            not self.components["ema"]
            or epoch < self.sup_only_epoch
            or step % self.ema_update_freq != 0
        ):
            return
        progress = (epoch - self.sup_only_epoch) / max(
            1,
            self.epochs - self.sup_only_epoch,
        )
        ema_decay = min(
            0.9999,
            self.ema_base + 0.5 * (1 - np.exp(-5 * progress)),
        )
        with torch.no_grad():
            for t_param, s_param in zip(
                self.tea_model.parameters(), self.stu_model.parameters()
            ):
                t_param.data.mul_(ema_decay).add_(
                    s_param.data * (1.0 - ema_decay)
                )

    def _generate_pseudo_labels(self, teacher_logits, temperature=1.0):
        """Apply ReliaDA confidence-filtered pseudo-label generation (CPG)."""
        with torch.no_grad():
            probs = F.softmax(teacher_logits / temperature, dim=1)
            confidence, hard_targets = probs.max(dim=1)
            thresholds = torch.as_tensor(
                self.class_thresholds,
                dtype=confidence.dtype,
                device=confidence.device,
            )
            keep_mask = confidence >= thresholds[hard_targets]
            hard_targets.masked_fill_(~keep_mask, 255)
        return hard_targets

    def training(self):
        torch.cuda.empty_cache()

        train_dataset_source = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.source_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="train",
            **dataset_options(self.cfg),
        )
        train_dataset_target = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.target_unlabeled_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="train",
            load_labels=False,
            **dataset_options(self.cfg),
        )

        src_loader = DataLoader(
            train_dataset_source,
            batch_size=self.cfg["train_batch_size"],
            shuffle=True,
            num_workers=self.cfg["num_workers"],
            drop_last=True,
        )
        tgt_loader = DataLoader(
            train_dataset_target,
            batch_size=self.cfg["train_batch_size"],
            shuffle=True,
            num_workers=self.cfg["num_workers"],
            drop_last=True,
        )

        src_loader = self.fabric.setup_dataloaders(src_loader)
        tgt_loader = self.fabric.setup_dataloaders(tgt_loader)

        if self.cfg["train_batch_size"] < 2:
            raise ValueError("ReliaDA requires train_batch_size >= 2.")

        source_label = 0.9
        target_label = 0.1

        for epoch in range(self.epochs):
            self.stu_model.train()
            if self.tea_model is not None:
                self.tea_model.eval()

            src_iter = iter(src_loader)
            tgt_iter = iter(tgt_loader)
            iters = min(len(src_loader), len(tgt_loader))
            if iters == 0:
                raise ValueError(
                    "ReliaDA received an empty source or target data loader."
                )

            pbar = (
                tqdm(range(iters), total=iters)
                if self.fabric.global_rank == 0
                else range(iters)
            )

            running_losses = {"seg": 0.0, "adv": 0.0, "disc": 0.0}

            for i in pbar:
                # fetch batches
                src = next(src_iter)
                try:
                    tgt = next(tgt_iter)
                except StopIteration:
                    tgt_iter = iter(tgt_loader)
                    tgt = next(tgt_iter)

                pre_s, post_opt_s, post_sar_s, labels_loc_s, labels_clf_s, _ = src
                pre_t, post_opt_t, post_sar_t, _ = tgt

                labels_clf_s1 = labels_clf_s.clone()
                labels_clf_s1[labels_clf_s1 != 1] = 0
                labels_clf_s2 = labels_clf_s.clone()
                labels_clf_s2[labels_clf_s2 != 2] = 0
                labels_clf_s3 = labels_clf_s.clone()
                labels_clf_s3[labels_clf_s3 != 3] = 0

                # move to device
                pre_s = self.fabric.to_device(pre_s)
                post_opt_s = self.fabric.to_device(post_opt_s)
                post_sar_s = self.fabric.to_device(post_sar_s)
                post_opt_s, post_sar_s = select_post_disaster_evidence(
                    post_opt_s,
                    post_sar_s,
                    self.cfg.get("post_disaster_evidence", "optical_sar"),
                )
                labels_clf_s = self.fabric.to_device(labels_clf_s).long().squeeze(1)
                labels_loc_s = self.fabric.to_device(labels_loc_s).long().squeeze(1)
                labels_clf_s1 = self.fabric.to_device(labels_clf_s1).long()
                labels_clf_s2 = self.fabric.to_device(labels_clf_s2).long()
                labels_clf_s3 = self.fabric.to_device(labels_clf_s3).long()

                pre_t = self.fabric.to_device(pre_t)
                post_opt_t = self.fabric.to_device(post_opt_t)
                post_sar_t = self.fabric.to_device(post_sar_t)
                post_opt_t, post_sar_t = select_post_disaster_evidence(
                    post_opt_t,
                    post_sar_t,
                    self.cfg.get("post_disaster_evidence", "optical_sar"),
                )

                # zero grads for accumulation
                if (i % self.grad_acc_steps) == 0:
                    self.optim_seg.zero_grad()

                if self.components["cpg"]:
                    with torch.no_grad():
                        inputs_t = torch.cat([pre_t, post_opt_t, post_sar_t], dim=0)
                        (
                            t_loc_tgt,
                            t_clf_tgt,
                            t_clf_1,
                            t_clf_2,
                            t_clf_3,
                        ) = self.tea_model(inputs_t)
                    hard_targets_clf = self._generate_pseudo_labels(t_clf_tgt)
                    hard_targets_loc = self._generate_pseudo_labels(t_loc_tgt)

                # Combine equal source and target subsets in one student batch.
                bs = pre_s.size(0)
                half = bs // 2

                pre_comb = torch.cat([pre_s[:half], pre_t[:half]], dim=0)
                post_opt_comb = torch.cat([post_opt_s[:half], post_opt_t[:half]], dim=0)
                post_sar_comb = torch.cat([post_sar_s[:half], post_sar_t[:half]], dim=0)

                inputs_comb = torch.cat([pre_comb, post_opt_comb, post_sar_comb], dim=0)
                s_loc, s_clf, s_clf_1, s_clf_2, s_clf_3 = self.stu_model(
                    inputs_comb
                )

                src_pred_clf = s_clf[:half]
                src_label_clf = labels_clf_s[:half]
                loss_src_clf = self.seg_loss(src_pred_clf, src_label_clf)
                src_pred_loc = s_loc[:half]
                src_label_loc = labels_loc_s[:half]
                loss_src_loc = self.seg_loss(src_pred_loc, src_label_loc)

                loss_src_clf_1 = F.mse_loss(
                    s_clf_1[:half],
                    labels_clf_s1[:half].unsqueeze(1).float(),
                )
                loss_src_clf_2 = F.mse_loss(
                    s_clf_2[:half],
                    labels_clf_s2[:half].unsqueeze(1).float(),
                )
                loss_src_clf_3 = F.mse_loss(
                    s_clf_3[:half],
                    labels_clf_s3[:half].unsqueeze(1).float(),
                )
                loss_src_clf_aux = (
                    loss_src_clf_1 + loss_src_clf_2 + loss_src_clf_3
                )

                zero_loss = loss_src_clf.new_zeros(())
                loss_tgt_ce_clf = zero_loss
                loss_tgt_ce_loc = zero_loss
                loss_tgt_ce_clf_aux = zero_loss
                if self.components["cpg"]:
                    tgt_pred_clf = s_clf[half:]
                    tgt_pred_loc = s_loc[half:]
                    tgt_hard_clf = self.fabric.to_device(
                        hard_targets_clf[:half]
                    ).long()
                    tgt_hard_loc = self.fabric.to_device(
                        hard_targets_loc[:half]
                    ).long()
                    if (tgt_hard_clf != 255).any():
                        loss_tgt_ce_clf = self.seg_loss(
                            tgt_pred_clf,
                            tgt_hard_clf,
                        )
                    if (tgt_hard_loc != 255).any():
                        loss_tgt_ce_loc = self.seg_loss(
                            tgt_pred_loc,
                            tgt_hard_loc,
                        )
                    if epoch >= self.distillation_start_epoch:
                        loss_tgt_ce_clf_aux = self.kd_alpha * (
                            self.kd_loss(
                                s_clf_1[half:],
                                t_clf_1[:half],
                                self.kd_temperature,
                            )
                            + self.kd_loss(
                                s_clf_2[half:],
                                t_clf_2[:half],
                                self.kd_temperature,
                            )
                            + self.kd_loss(
                                s_clf_3[half:],
                                t_clf_3[:half],
                                self.kd_temperature,
                            )
                        )

                loss_seg = (
                    loss_src_clf
                    + loss_tgt_ce_clf
                    + loss_src_loc
                    + loss_tgt_ce_loc
                    + 0.5 * loss_src_clf_aux
                    + 0.75 * loss_tgt_ce_clf_aux
                )

                loss_adv = zero_loss
                if self.components["dad"]:
                    for parameter in self.discriminator.parameters():
                        parameter.requires_grad = False
                    adv_out = self.discriminator(F.softmax(s_loc, dim=1))
                    adv_target = torch.full_like(
                        adv_out,
                        fill_value=source_label,
                    )
                    loss_adv = 0.001 * self.bce_loss(adv_out, adv_target)

                self.fabric.backward(loss_seg + loss_adv)

                if (i + 1) % self.grad_acc_steps == 0:
                    self.optim_seg.step()

                loss_D = zero_loss
                if self.components["dad"]:
                    for parameter in self.discriminator.parameters():
                        parameter.requires_grad = True
                    self.optim_disc.zero_grad()
                    discriminator_output = self.discriminator(
                        F.softmax(s_loc.detach(), dim=1)
                    )
                    discriminator_source = torch.full_like(
                        discriminator_output[:half],
                        fill_value=source_label,
                    )
                    discriminator_target = torch.full_like(
                        discriminator_output[half:],
                        fill_value=target_label,
                    )
                    discriminator_labels = torch.cat(
                        [discriminator_source, discriminator_target],
                        dim=0,
                    )
                    loss_D = 0.5 * self.bce_loss(
                        discriminator_output,
                        discriminator_labels,
                    )
                    self.fabric.backward(loss_D)
                    self.optim_disc.step()

                self.update_ema(epoch, i)

                running_losses["seg"] += loss_seg.detach().cpu().item()
                running_losses["adv"] += loss_adv.detach().cpu().item()
                running_losses["disc"] += loss_D.detach().cpu().item()

                if self.fabric.global_rank == 0:
                    avg_seg = running_losses["seg"] / (i + 1)
                    avg_adv = running_losses["adv"] / (i + 1)
                    avg_disc = running_losses["disc"] / (i + 1)
                    lr = self.lr_scheduler_seg.get_last_lr()[0]
                    pbar.set_description(f"Epoch [{epoch + 1}/{self.epochs}]")
                    pbar.set_postfix(
                        seg_loss=avg_seg,
                        adv_loss=avg_adv,
                        disc_loss=avg_disc,
                        lr=lr,
                    )

            # step schedulers
            self.lr_scheduler_seg.step(epoch)
            if self.lr_scheduler_disc is not None:
                self.lr_scheduler_disc.step(epoch)
            self.fabric.save(
                os.path.join(self.model_save_path, "last_disastereo.pth"),
                self.stu_model.state_dict(),
            )

            if self.fabric.global_rank == 0:
                loss_logger = {
                    "ReliaDA/Epoch": epoch + 1,
                    "ReliaDA/SegLoss": avg_seg,
                    "ReliaDA/AdvLoss": avg_adv,
                    "ReliaDA/DiscLoss": avg_disc,
                }
                self.fabric.log_dict(loss_logger)
            self.fabric.barrier()

        final_path = os.path.join(self.model_save_path, "disastereo_final.pth")
        self.fabric.save(final_path, self.stu_model.state_dict())
        self.fabric.print(
            f"ReliaDA training complete at the pre-registered final epoch: {final_path}"
        )
        self.fabric.barrier()


def train_reliada(cfg, fabric, model_save_dir):
    trainer = ReliaDATrainer(cfg, fabric, model_save_dir)
    trainer.training()
