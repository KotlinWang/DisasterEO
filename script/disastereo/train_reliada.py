import os

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset.make_data_loader_baseline import MultimodalDamageAssessmentDataset
from model.disastereo import DamageNet
from model.disastereo.domain_discriminator import DomainAdversarialDiscriminator
from util_func.metrics import Evaluator
import util_func.lovasz_loss as L


class ReliaDATrainer:
    def __init__(self, cfg, fabric, model_save_path):
        self.source_data_name_list = cfg["source_data_name_list"]
        self.holdout_data_name_list = cfg["holdout_data_name_list"]
        self.target_data_name_list = cfg["target_data_name_list"]

        self.cfg = cfg
        self.fabric = fabric
        self.model_save_path = model_save_path
        self.epochs = cfg["reliada_epochs"]
        self.is_local_case = cfg.get("local_case", False)

        self.evaluator = Evaluator(num_class=cfg["clf_classes"])

        # build models on device
        with self.fabric.device:
            self.tea_model = DamageNet(
                cfg["backbone"],
                cfg["loc_classes"],
                cfg["clf_classes"],
                cfg["hidden_dim"],
                cfg["tea_eval_size"],
            )
            self.stu_model = DamageNet(
                cfg["backbone"],
                cfg["loc_classes"],
                cfg["clf_classes"],
                cfg["hidden_dim"],
                cfg["stu_eval_size"],
            )
            self.discriminator = DomainAdversarialDiscriminator(
                num_classes=cfg["loc_classes"], ndf=128
            )

            if cfg["resume"]:
                if not cfg["resume_path"] or not os.path.isfile(cfg["resume_path"]):
                    raise FileNotFoundError(
                        f"Resume checkpoint not found: {cfg['resume_path']}"
                    )
                self._load_model(self.stu_model, cfg["resume_path"])
                teacher_path = cfg["resume_path"].replace(".pth", "_teacher.pth")
                if os.path.isfile(teacher_path):
                    self._load_model(self.tea_model, teacher_path)
                else:
                    self._load_model(self.tea_model, copy_from=self.stu_model)
            else:
                damagenet_model_path = os.path.join(
                    self.model_save_path, "best_damagenet.pth"
                )
                if not os.path.isfile(damagenet_model_path):
                    raise FileNotFoundError(
                        f"DamageNet checkpoint not found: {damagenet_model_path}"
                    )
                self._load_model(self.stu_model, damagenet_model_path)
                self._load_model(self.tea_model, copy_from=self.stu_model)

            for param in self.tea_model.parameters():
                param.requires_grad = False

        # optimizers
        self.optim_seg = optim.AdamW(
            self.stu_model.parameters(),
            lr=cfg["learning_rate"],
            weight_decay=cfg["weight_decay"],
        )
        self.optim_disc = optim.AdamW(
            self.discriminator.parameters(),
            lr=cfg["learning_rate"] * cfg["disc_lr_scale"],
            weight_decay=cfg["weight_decay"],
        )

        # Cosine-restart schedulers for the student and discriminator.
        self.lr_scheduler_seg = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optim_seg, T_0=15, T_mult=2
        )
        self.lr_scheduler_disc = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optim_disc, T_0=15, T_mult=2
        )

        # fabric wrap
        self.stu_model = self.fabric.setup_module(self.stu_model)
        self.discriminator = self.fabric.setup_module(self.discriminator)
        self.optim_seg = self.fabric.setup_optimizers(self.optim_seg)
        self.optim_disc = self.fabric.setup_optimizers(self.optim_disc)

        # losses & params
        self.bce_loss = torch.nn.BCEWithLogitsLoss()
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

    def kd_loss(self, student_logits, teacher_logits, temperature=1):
        teacher_logits_scaled = teacher_logits / temperature
        student_logits_scaled = student_logits / temperature
        return F.mse_loss(student_logits_scaled, teacher_logits_scaled)

    def update_ema(self, epoch, step):
        # anneal ema decay to be slightly smaller early training (allow faster adaptation)
        if epoch < self.sup_only_epoch or (step % self.ema_update_freq != 0):
            return
        # dynamic decay: ramp to base
        progress = (epoch - self.sup_only_epoch) / max(
            1, (self.epochs - self.sup_only_epoch)
        )
        ema_decay = min(0.9999, self.ema_base + 0.5 * (1 - np.exp(-5 * progress)))
        with torch.no_grad():
            for t_param, s_param in zip(
                self.tea_model.parameters(), self.stu_model.parameters()
            ):
                t_param.data.mul_(ema_decay).add_(s_param.data * (1.0 - ema_decay))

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
        best_mIoU = float("-inf")
        best_round = {}
        torch.cuda.empty_cache()

        train_dataset_source = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.source_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="train",
        )
        train_dataset_target = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.target_data_name_list,
            crop_size=self.cfg["crop_size"],
            type="train",
            local_case=self.is_local_case,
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

        source_label = 0.9  # label smoothing for adversarial
        target_label = 0.1

        for epoch in range(self.epochs):
            self.stu_model.train()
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
                pre_t, post_opt_t, post_sar_t, _, _, _ = tgt

                # move to device
                pre_s = self.fabric.to_device(pre_s)
                post_opt_s = self.fabric.to_device(post_opt_s)
                post_sar_s = self.fabric.to_device(post_sar_s)
                labels_clf_s = self.fabric.to_device(labels_clf_s).long().squeeze(1)
                labels_loc_s = self.fabric.to_device(labels_loc_s).long().squeeze(1)

                labels_clf_s1 = labels_clf_s.clone()
                labels_clf_s1[labels_clf_s1 != 1] = 0
                labels_clf_s2 = labels_clf_s.clone()
                labels_clf_s2[labels_clf_s2 != 2] = 0
                labels_clf_s3 = labels_clf_s.clone()
                labels_clf_s3[labels_clf_s3 != 3] = 0

                pre_t = self.fabric.to_device(pre_t)
                post_opt_t = self.fabric.to_device(post_opt_t)
                post_sar_t = self.fabric.to_device(post_sar_t)

                # zero grads for accumulation
                if (i % self.grad_acc_steps) == 0:
                    self.optim_seg.zero_grad()

                # ---------- Teacher predictions on target (no grad) ----------
                with torch.no_grad():
                    inputs_t = torch.cat([pre_t, post_opt_t, post_sar_t], dim=0)
                    t_loc_tgt, t_clf_tgt, t_clf_1, t_clf_2, t_clf_3 = self.tea_model(
                        inputs_t
                    )

                hard_targets_clf = self._generate_pseudo_labels(t_clf_tgt)
                hard_targets_loc = self._generate_pseudo_labels(t_loc_tgt)

                # ---------- Student predictions on combined batch (src + tgt) ----------
                # combine half-half to keep batch balance and reduce memory
                bs = pre_s.size(0)
                half = bs // 2

                pre_comb = torch.cat([pre_s[:half], pre_t[:half]], dim=0)
                post_opt_comb = torch.cat([post_opt_s[:half], post_opt_t[:half]], dim=0)
                post_sar_comb = torch.cat([post_sar_s[:half], post_sar_t[:half]], dim=0)

                inputs_comb = torch.cat([pre_comb, post_opt_comb, post_sar_comb], dim=0)
                s_loc, s_clf, s_clf_1, s_clf_2, s_clf_3 = self.stu_model(inputs_comb)

                # ----- segmentation losses -----
                # source part: supervised
                # clf loss
                src_pred_clf = s_clf[:half]
                src_label_clf = labels_clf_s[:half]
                loss_src_clf = self.seg_loss(src_pred_clf, src_label_clf)
                # loc loss
                src_pred_loc = s_loc[:half]
                src_label_loc = labels_loc_s[:half]
                loss_src_loc = self.seg_loss(src_pred_loc, src_label_loc)
                # clf aux loss
                src_pred_clf_1 = s_clf_1[:half]
                src_pred_clf_2 = s_clf_2[:half]
                src_pred_clf_3 = s_clf_3[:half]
                loss_src_clf_1 = F.mse_loss(
                    src_pred_clf_1, labels_clf_s1[:half].unsqueeze(1).float()
                )
                loss_src_clf_2 = F.mse_loss(
                    src_pred_clf_2, labels_clf_s2[:half].unsqueeze(1).float()
                )
                loss_src_clf_3 = F.mse_loss(
                    src_pred_clf_3, labels_clf_s3[:half].unsqueeze(1).float()
                )
                loss_src_clf_aux = loss_src_clf_1 + loss_src_clf_2 + loss_src_clf_3

                # target part: use pseudo hard labels and KD soft targets
                # clf loss
                tgt_pred_clf = s_clf[half:]
                tgt_hard_clf = hard_targets_clf[:half]
                # loc loss
                tgt_pred_loc = s_loc[half:]
                tgt_hard_loc = hard_targets_loc[:half]
                # convert to device
                tgt_hard_clf = self.fabric.to_device(tgt_hard_clf).long()
                tgt_hard_loc = self.fabric.to_device(tgt_hard_loc).long()
                # supervised CE on confident pixels only
                if (tgt_hard_clf != 255).any():
                    # loss_tgt_ce_clf = F.cross_entropy(tgt_pred_clf, tgt_hard_clf, ignore_index=255)
                    loss_tgt_ce_clf = self.seg_loss(tgt_pred_clf, tgt_hard_clf)
                else:
                    loss_tgt_ce_clf = torch.tensor(0.0, device=self.fabric.device)
                # loc loss
                if (tgt_hard_loc != 255).any():
                    # loss_tgt_ce_loc = F.cross_entropy(tgt_pred_loc, tgt_hard_loc, ignore_index=255)
                    loss_tgt_ce_loc = self.seg_loss(tgt_pred_loc, tgt_hard_loc)
                else:
                    loss_tgt_ce_loc = torch.tensor(0.0, device=self.fabric.device)
                # clf aux loss
                tgt_pred_clf_1 = s_clf_1[half:]
                tgt_pred_clf_2 = s_clf_2[half:]
                tgt_pred_clf_3 = s_clf_3[half:]
                if epoch >= self.distillation_start_epoch:
                    loss_tgt_ce_clf_1 = self.kd_loss(
                        tgt_pred_clf_1, t_clf_1[:half], self.kd_temperature
                    )
                    loss_tgt_ce_clf_2 = self.kd_loss(
                        tgt_pred_clf_2, t_clf_2[:half], self.kd_temperature
                    )
                    loss_tgt_ce_clf_3 = self.kd_loss(
                        tgt_pred_clf_3, t_clf_3[:half], self.kd_temperature
                    )
                    loss_tgt_ce_clf_aux = self.kd_alpha * (
                        loss_tgt_ce_clf_1 + loss_tgt_ce_clf_2 + loss_tgt_ce_clf_3
                    )
                else:
                    loss_tgt_ce_clf_aux = torch.tensor(0.0, device=self.fabric.device)

                # loss_seg = loss_src_clf + loss_tgt_ce_clf + loss_kd + loss_src_loc + loss_tgt_ce_loc
                loss_seg = (
                    loss_src_clf
                    + loss_tgt_ce_clf
                    + loss_src_loc
                    + loss_tgt_ce_loc
                    + 0.5 * loss_src_clf_aux
                    + 0.75 * loss_tgt_ce_clf_aux
                )

                # adversarial loss (student tries to fool discriminator)
                for p in self.discriminator.parameters():
                    p.requires_grad = False
                adv_out = self.discriminator(F.softmax(s_loc, dim=1))
                # adversarial target: source-like labels for student
                adv_target = torch.full_like(adv_out, fill_value=source_label)
                loss_adv = 0.001 * self.bce_loss(adv_out, adv_target)

                # backward with gradient accumulation
                self.fabric.backward(loss_seg + loss_adv)

                if ((i + 1) % self.grad_acc_steps) == 0:
                    self.optim_seg.step()

                # ---------- discriminator update (use detached student features) ----------
                for p in self.discriminator.parameters():
                    p.requires_grad = True
                with torch.no_grad():
                    s_loc_det = s_loc.detach()
                self.optim_disc.zero_grad()
                D_out = self.discriminator(F.softmax(s_loc_det, dim=1))

                # build labels: first half source, second half target
                D_src = torch.full_like(D_out[:half], fill_value=source_label)
                D_tgt = torch.full_like(D_out[half:], fill_value=target_label)
                D_label = torch.cat([D_src, D_tgt], dim=0)

                loss_D = 0.5 * self.bce_loss(D_out, D_label)

                self.fabric.backward(loss_D)
                self.optim_disc.step()

                # update EMA teacher
                self.update_ema(epoch, i)

                # accumulate running statistics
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
                        seg_loss=avg_seg, adv_loss=avg_adv, disc_loss=avg_disc, lr=lr
                    )

            # step schedulers
            self.lr_scheduler_seg.step(epoch)
            self.lr_scheduler_disc.step(epoch)

            # validation
            self.stu_model.eval()
            val_mIoU, final_OA, IoU_of_each_class = self.validation()

            if val_mIoU > best_mIoU:
                self.fabric.save(
                    os.path.join(self.model_save_path, "best_disastereo.pth"),
                    self.stu_model.state_dict(),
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
                    os.path.join(self.model_save_path, "last_disastereo.pth"),
                    self.stu_model.state_dict(),
                )
            self.fabric.print(best_round)

            if self.fabric.global_rank == 0:
                loss_logger = {
                    "ReliaDA/Epoch": epoch + 1,
                    "ReliaDA/mIoU": val_mIoU * 100,
                    "ReliaDA/OA": final_OA * 100,
                    "ReliaDA/Background": IoU_of_each_class[0] * 100,
                    "ReliaDA/Intact": IoU_of_each_class[1] * 100,
                    "ReliaDA/Damaged": IoU_of_each_class[2] * 100,
                    "ReliaDA/Destroyed": IoU_of_each_class[3] * 100,
                    "ReliaDA/SegLoss": avg_seg,
                    "ReliaDA/AdvLoss": avg_adv,
                    "ReliaDA/DiscLoss": avg_disc,
                }
                self.fabric.log_dict(loss_logger)
            self.fabric.barrier()

    def validation(self):
        self.fabric.print("---------starting validation-----------")
        self.evaluator.reset()
        dataset = MultimodalDamageAssessmentDataset(
            self.cfg["root_dir"],
            self.holdout_data_name_list,
            crop_size=1024,
            type="test",
            local_case=self.is_local_case,
        )
        val_loader = DataLoader(
            dataset,
            batch_size=self.cfg["eval_batch_size"],
            num_workers=self.cfg["num_workers"],
            drop_last=False,
        )
        val_loader = self.fabric.setup_dataloaders(val_loader)

        with torch.no_grad():
            loader = (
                tqdm(val_loader, desc="Validating")
                if self.fabric.global_rank == 0
                else val_loader
            )
            for data in loader:
                pre, post_opt, post_sar, _, labels_clf, _ = data
                pre = self.fabric.to_device(pre)
                post_opt = self.fabric.to_device(post_opt)
                post_sar = self.fabric.to_device(post_sar)
                labels_clf = self.fabric.to_device(labels_clf).long().squeeze(1)

                inputs = torch.cat([pre, post_opt, post_sar], dim=0)
                _, out_clf, _, _, _ = self.stu_model(inputs)
                out_clf = out_clf.cpu().numpy()
                preds = np.argmax(out_clf, axis=1)
                labels = labels_clf.cpu().numpy()
                self.evaluator.add_batch(labels, preds)

        final_OA = self.evaluator.Pixel_Accuracy()
        IoU_of_each_class = self.evaluator.Intersection_over_Union()
        mIoU = self.evaluator.Mean_Intersection_over_Union()

        # distributed reduce
        final_OA = self.fabric.all_reduce(final_OA, reduce_op="mean").item()
        for i in range(len(IoU_of_each_class)):
            IoU_of_each_class[i] = self.fabric.all_reduce(
                IoU_of_each_class[i], reduce_op="mean"
            ).item()
        mIoU = self.fabric.all_reduce(mIoU, reduce_op="mean").item()

        self.fabric.print(
            f"Val: OA {100 * final_OA:.2f}, mIoU {100 * mIoU:.2f}, IoU per class {100 * np.array(IoU_of_each_class)}"
        )
        return mIoU, final_OA, IoU_of_each_class


def train_reliada(cfg, fabric, model_save_dir):
    trainer = ReliaDATrainer(cfg, fabric, model_save_dir)
    trainer.training()
