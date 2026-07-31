import logging
import os
import random
import time
from collections import OrderedDict
from math import exp

import numpy as np
import torch
import torch.optim
import torch.nn as nn

from torch.utils.data import DataLoader, Dataset, Subset
import torch.nn.functional as F

from utils import criterions
from utils.AGM import compute_phi_m_from_x_and_mask
from utils.OGM import ogm_ge_alphas
from utils.Ours import check_gradients, fuse_predictions, visualize_fusion_regions, MultiLabelClassifier3D, \
    LogitAdjust_Multilabel, mask_to_combo_idx, compute_sample_b
from utils.ReconBoost import split_mask_random
from utils.GC.MGDA import MinNormSolver
from utils.GC.PCGrad import _project_conflicting
from utils.GC.CAGrad import cagrad
from utils.GC.NashMTL import NashMTL
from utils.GC.FairGrad import fairgrad
from utils.lr_scheduler import LR_Scheduler, MultiEpochsDataLoader
from data.data_utils import init_fn
from utils.sequence import MetaSampler
DSNET_MODAL_NAMES = ["flair", "t1ce", "t1", "t2"]
DSNET_COMBO_NAMES = [
    "t2",
    "t1ce",
    "t1",
    "flair",
    "t1ce_t2",
    "t1ce_t1",
    "flair_t1",
    "t1_t2",
    "flair_t2",
    "flair_t1ce",
    "flair_t1ce_t1",
    "flair_t1_t2",
    "flair_t1ce_t2",
    "t1ce_t1_t2",
    "flair_t1ce_t1_t2",
]
DSNET_COMBO_MASKS = torch.tensor([
    [False, False, False, True],
    [False, True,  False, False],
    [False, False, True,  False],
    [True,  False, False, False],
    [False, True,  False, True],
    [False, True,  True,  False],
    [True,  False, True,  False],
    [False, False, True,  True],
    [True,  False, False, True],
    [True,  True,  False, False],
    [True,  True,  True,  False],
    [True,  False, True,  True],
    [True,  True,  False, True],
    [False, True,  True,  True],
    [True,  True,  True,  True],
], dtype=torch.bool)


def adjust_learning_rate(optimizer, epoch, max_epoch, init_lr, power=0.9):
    for param_group in optimizer.param_groups:
        param_group['lr'] = round(init_lr * np.power(1-(epoch) / max_epoch, power), 8)


def globaltest(net, test_dataset, args):
    net.eval()
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    pred = np.array([])
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(args.device)
            labels = labels.to(args.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            pred = np.concatenate([pred, predicted.detach().cpu().numpy()], axis=0)
    return pred


class DatasetSplit(Dataset):
    def __init__(self, args, dataset, idxs, name=None, mode='one'):
        self.dataset = dataset
        self.idxs = list(idxs)
        self.mode = mode
        self.name = name
        self.args = args

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        if self.mode == 'one':
            if self.name:
                image, label = self.dataset[self.idxs[item]][0], self.dataset[self.idxs[item]][1]
            else:
                image, label = self.dataset[self.idxs[item]]['image'], self.dataset[self.idxs[item]]['target']
            if isinstance(label, int):
                label = F.one_hot(torch.tensor(label), num_classes=self.args.n_classes).float()
            if isinstance(label, np.ndarray):
                label = torch.from_numpy(label)
            return self.idxs[item], image, label
        elif self.mode == 'two':
            if self.name:
                image, label = self.dataset[self.idxs[item]][0], self.dataset[self.idxs[item]][1]
                image2, label2 = self.dataset[self.idxs[item]][0], self.dataset[self.idxs[item]][1]
            else:
                image, label = self.dataset[self.idxs[item]]['image'], self.dataset[self.idxs[item]]['target']
                image2, label2 = self.dataset[self.idxs[item]]['image'], self.dataset[self.idxs[item]]['target']
            if isinstance(label, int):
                label = F.one_hot(torch.tensor(label), num_classes=self.args.n_classes).float()
            if isinstance(label, np.ndarray):
                label = torch.from_numpy(label)
            return self.idxs[item], image, image2, label

    def get_num_of_each_class(self, args):
        class_sum = np.array([0] * args.n_classes)
        for idx in self.idxs:
            label = self.dataset.labels[idx]
            class_sum[label] += 1
        return class_sum.tolist()


class dm_DatasetSplit(Dataset):
    def __init__(self, dataset, idxs, prob, mode):
        self.dataset = dataset
        self.idxs = list(idxs)
        self.prob = prob
        self.mode = mode

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image1, label1 = self.dataset[self.idxs[item]]['image'], self.dataset[self.idxs[item]]['target']
        image2, label2 = self.dataset[self.idxs[item]]['image'], self.dataset[self.idxs[item]]['target']
        if self.mode == 'labeled':
            return image1, image2, label1, self.prob[item]
        elif self.mode == 'unlabeled':
            return image1, image2

    def get_num_of_each_class(self, args):
        class_sum = np.array([0] * args.n_classes)
        for idx in self.idxs:
            label = self.dataset.labels[idx]
            class_sum[label] += 1
        return class_sum.tolist()


class LogitAdjust(nn.Module):
    def __init__(self, cls_num_list, tau=1, weight=None):
        super(LogitAdjust, self).__init__()
        cls_num_list = torch.cuda.FloatTensor(cls_num_list)
        cls_p_list = cls_num_list / cls_num_list.sum()
        m_list = tau * torch.log(cls_p_list + 1e-8)
        self.m_list = m_list.view(1, -1)
        self.weight = weight
        # print(cls_num_list)
        # print(cls_p_list)
        # print(self.m_list)
    def forward(self, x, target, redu=None):
        x_m = x + self.m_list
        if redu is not None:
            # print('ok')
            return F.cross_entropy(x_m, target, weight=self.weight, reduction='none')
        # print(x_m, target)
        return F.cross_entropy(x_m, target, weight=self.weight)

class LocalUpdate(object):
    def __init__(
            self,
            args,
            id,
            dataset,
            num_cls,
            meta_set,
            meta_loader,
            val_loader=None,
    ):
        self.dataset = dataset
        self.args = args
        self.id = id
        self.ldr_train = MultiEpochsDataLoader(
                dataset=dataset,
                batch_size=args.batch_size,
                num_workers=0,
                pin_memory=True,
                shuffle=True,
                worker_init_fn=init_fn)
        self.epoch = 0
        self.iter_num = 0
        self.lr = self.args.lr
        self.num_cls = num_cls
        self.meta_set = meta_set
        self.meta_loader = meta_loader
        self.AGM_s_hat = [0.] * 4
        self.passion_imb_beta = None
        self.passion_eta = 0.01
        self.passion_modal_num = None
        self.passion_modal_weight = None
        self.ldr_val = val_loader

    def make_subset_mask(self, mask_T):
        B, M = mask_T.shape
        mask_S = mask_T.clone()
        avail_cnt = mask_T.sum(dim=1)  # [B]
        need_drop = (avail_cnt > 1)  # [B]

        if need_drop.any():
            # 构造每个样本的抽样概率：仅在可见模态上为 1，其余 0
            probs = mask_T[need_drop].float()  # [B', M]
            # multinomial 要求每行和>0；这里满足
            drop_idx = torch.multinomial(probs, num_samples=1).squeeze(1)  # [B']
            rows = torch.nonzero(need_drop, as_tuple=False).squeeze(1)  # [B']
            # 用 scatter_ 改变的是 mask_S 的新 tensor，不影响梯度（mask 无需梯度）
            mask_S[rows, drop_idx] = 0

        return mask_S

    def make_subset_mask_by_d(
            self,
            mask_T,
            fuse_pred,
            sep_preds,
            target,
            use_fg_only=False,
            gamma=1.0,
            eps=1e-6
    ):
        """
        根据每个模态的 class-balanced d 值随机 drop 掉一个模态。

        与原版区别：
            原版 d = 全部体素上的 inter / sep_cnt，容易被背景/大类别主导。
            新版 d = 每个类别单独算 d_c，再对类别做平均，使各类别贡献一致。

        参数:
            mask_T:    [B, 4] bool，当前可用模态 mask
            fuse_pred: [B, C, D, H, W]，fuse 预测
            sep_preds: list，长度=4，每个元素 shape 与 fuse_pred 相同
            target:    [B, C, ...] one-hot
            use_fg_only: 是否只统计前景类别，True 时跳过类别 0
            gamma:     控制按 d 采样的锐化程度，>1 更偏向 drop d 大的模态
            eps:       防止除零

        返回:
            mask_S:    [B, 4] bool，drop 后的新 mask
            d_all:     [B, 4] float，每个样本每个模态的 class-balanced d
            drop_prob: [B, 4] float，真正用于抽样的概率
        """

        B, M = mask_T.shape
        assert M == 4, f"expect 4 modalities, got {M}"
        assert len(sep_preds) == M, f"expect len(sep_preds)=={M}, got {len(sep_preds)}"

        device = mask_T.device
        mask_S = mask_T.clone()

        # 类别数
        C = target.shape[1]

        # GT label map: [B, ...]
        gt_label = torch.argmax(target, dim=1)

        # fuse 预测标签: [B, ...]
        fuse_label = torch.argmax(fuse_pred, dim=1)

        # fuse 预测对的体素: [B, ...]
        correct_fuse = (fuse_label == gt_label)

        # flatten 成 [B, N]
        gt_flat = gt_label.flatten(1)
        correct_fuse_flat = correct_fuse.flatten(1)

        d_all = torch.zeros(B, M, device=device, dtype=torch.float32)
        drop_prob = torch.zeros(B, M, device=device, dtype=torch.float32)

        # 类别范围
        if use_fg_only:
            class_ids = range(1, C)
        else:
            class_ids = range(C)

        # 计算每个模态的 class-balanced d
        for m in range(M):
            if not bool(mask_T[0, m].item()):
                continue
            sep_label_m = torch.argmax(sep_preds[m], dim=1)
            correct_sep_m = (sep_label_m == gt_label)
            correct_sep_flat = correct_sep_m.flatten(1)

            d_sum = torch.zeros(B, device=device, dtype=torch.float32)
            valid_cls_cnt = torch.zeros(B, device=device, dtype=torch.float32)

            for c in class_ids:
                cls_mask = (gt_flat == c)  # [B, N]

                # 当前样本中该类别是否真实存在
                cls_cnt = cls_mask.sum(dim=1).float()  # [B]
                valid_cls = cls_cnt > 0

                # sep 在该类别区域中预测正确的体素数
                sep_cnt_c = (correct_sep_flat & cls_mask).sum(dim=1).float()  # [B]

                # fuse 和 sep 在该类别区域中都预测正确的体素数
                inter_c = (
                        correct_fuse_flat
                        & correct_sep_flat
                        & cls_mask
                ).sum(dim=1).float()  # [B]

                # 类别级 d_c
                # 如果该类存在但 sep_cnt_c=0，则 d_c=0
                d_c = torch.where(
                    sep_cnt_c > 0,
                    inter_c / (sep_cnt_c + eps),
                    torch.zeros_like(inter_c)
                )

                # 只对当前样本真实存在的类别求平均
                d_sum += torch.where(valid_cls, d_c, torch.zeros_like(d_c))
                valid_cls_cnt += valid_cls.float()

            # 对类别做宏平均
            d_m = torch.where(
                valid_cls_cnt > 0,
                d_sum / (valid_cls_cnt + eps),
                torch.zeros_like(d_sum)
            )

            d_all[:, m] = d_m

        # 不可用模态的 d 清零
        d_all = d_all * mask_T.float()

        # 对每个样本，按 d 随机 drop 一个可用模态
        avail_cnt = mask_T.sum(dim=1)
        need_drop = avail_cnt > 1

        rows = torch.nonzero(need_drop, as_tuple=False).squeeze(1)

        for row in rows.tolist():
            avail_mask = mask_T[row].bool()
            scores = d_all[row].clone()
            scores = scores * avail_mask.float()

            if gamma != 1.0:
                scores = scores.pow(gamma)

            # 如果所有 d 都是 0，则在可用模态中均匀随机 drop
            if scores.sum().item() <= eps:
                probs = avail_mask.float()
            else:
                probs = scores

            probs = probs / (probs.sum() + eps)
            drop_prob[row] = probs

            drop_idx = torch.multinomial(probs, num_samples=1).item()
            mask_S[row, drop_idx] = False

        return mask_S, d_all, drop_prob

    def make_subset_mask_by_min_sep_loss(self, mask_T, sep_loss_m):
        """
        drop 掉当前可用模态中 sep loss 最小的那个模态

        mask_T:     [B, 4] bool
        sep_loss_m: [4] tensor，每个模态的 sep loss，不可用模态通常为0

        return:
            mask_S: [B, 4] bool
        """
        B, M = mask_T.shape
        mask_S = mask_T.clone()

        for b in range(B):
            avail = mask_T[b].bool()
            # 不可用模态不能参与 min，否则它们的 loss=0 会被选中
            losses = sep_loss_m.clone().detach()
            losses[~avail] = float("inf")
            drop_idx = torch.argmin(losses).item()
            mask_S[b, drop_idx] = False
        return mask_S

    # dsnet_visual
    def _dsnet_mask_to_combo_id(self, mask_bs):
        """
        mask_bs: [1, 4] bool
        return: int in [0, 14]
        """
        m = mask_bs.detach().bool().cpu().view(1, 4)
        matched = (DSNET_COMBO_MASKS == m).all(dim=1).nonzero(as_tuple=False)
        if matched.numel() == 0:
            return -1
        return int(matched[0].item())

    def _dsnet_seg_loss(self, pred, target):
        """
        pred: softmax probability [B, C, H, W, D]
        target: one-hot [B, C, H, W, D]
        """
        return (
            criterions.softmax_weighted_loss(pred, target, num_cls=self.num_cls)
            + criterions.dice_loss(pred, target, num_cls=self.num_cls)
        )

    def _fedclam_fim_loss(
            self,
            x_bs,
            pred_prob,
            target_bs,
            mask_bs,
            eps=1e-8,
    ):
        """
        Foreground Intensity Matching loss for BraTS-style 3D multi-modal input.

        FedCLAM FIM:
            Align intensity distributions between predicted foreground
            and ground-truth foreground using sorted 1-D foreground intensity vectors.

        x_bs:       [1, M, H, W, D]
        pred_prob:  [1, C, H, W, D], softmax probability
        target_bs:  [1, C, H, W, D], one-hot GT
        mask_bs:    [1, M], available modality mask

        For multi-class tumor segmentation:
            foreground = union of all non-background classes.
        """
        device = x_bs.device

        gt_label = torch.argmax(target_bs, dim=1)  # [1,H,W,D]
        gt_fg = (gt_label > 0).float()  # [1,H,W,D]

        if pred_prob.size(1) > 1:
            pred_fg = pred_prob[:, 1:].sum(dim=1)  # [1,H,W,D]
        else:
            pred_fg = pred_prob[:, 0]

        pred_fg = pred_fg.clamp(0.0, 1.0)

        visible = mask_bs[0].bool()
        losses = []

        for m in range(x_bs.size(1)):
            if not bool(visible[m].item()):
                continue

            img = x_bs[0, m].float()  # [H,W,D]

            # Soft foreground weighting preserves equal vector length.
            gt_intensity = (img * gt_fg[0]).flatten()
            pred_intensity = (img * pred_fg[0]).flatten()

            gt_sorted, _ = torch.sort(gt_intensity)
            pred_sorted, _ = torch.sort(pred_intensity)

            w2 = torch.sqrt(
                torch.mean((gt_sorted - pred_sorted) ** 2) + eps
            )

            losses.append(w2)

        if len(losses) == 0:
            return torch.zeros(1, device=device).float()

        return torch.stack(losses).mean()

    def _fedprox_prox_loss(self, net, global_params):
        """
        FedProx proximal term:
            mu / 2 * ||w - w_global||^2

        这里只返回 ||w - w_global||^2，mu/2 在训练 loss 里乘。
        """
        prox = None

        for p, p_global in zip(net.parameters(), global_params):
            if not p.requires_grad:
                continue

            p_global = p_global.to(p.device)

            term = torch.sum((p - p_global) ** 2)

            if prox is None:
                prox = term
            else:
                prox = prox + term

        if prox is None:
            return torch.zeros(1).cuda().float()

        return prox

    def _feddyn_dynamic_regularizer(
            self,
            net,
            global_state,
            client_dyn_grad,
            alpha,
    ):
        """
        FedDyn local objective:

            L_k(theta)
            - < grad_k_old, theta >
            + alpha / 2 * ||theta - theta_server||^2

        这里用：
            - < grad_k_old, theta - theta_server >

        它和原式只差一个常数：
            <grad_k_old, theta_server>

        所以梯度完全一致，但数值更稳定。
        """
        reg = None

        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue

            if name not in client_dyn_grad:
                continue

            p0 = global_state[name].to(p.device)
            g_old = client_dyn_grad[name].to(p.device)

            linear = -torch.sum(g_old * (p - p0))
            quad = 0.5 * float(alpha) * torch.sum((p - p0) ** 2)

            term = linear + quad

            if reg is None:
                reg = term
            else:
                reg = reg + term

        if reg is None:
            return torch.zeros(1).cuda().float()

        return reg

    def _feddc_penalty_loss(
            self,
            net,
            global_state,
            local_drift,
            alpha,
    ):
        """
        FedDC penalty term:

            alpha / 2 * || h_i + theta_i - w ||^2

        where:
            h_i: local drift variable
            theta_i: current local model
            w: global model at the beginning of this round
        """
        loss = None

        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue

            if name not in local_drift:
                continue

            h_i = local_drift[name].to(p.device)
            w = global_state[name].to(p.device)

            term = 0.5 * float(alpha) * torch.sum(
                (h_i + p - w) ** 2
            )

            if loss is None:
                loss = term
            else:
                loss = loss + term

        if loss is None:
            return torch.zeros(1).cuda().float()

        return loss

    def _feddc_gradient_correction_loss(
            self,
            net,
            global_state,
            local_update_last,
            global_update_last,
            lr,
            local_steps,
    ):
        """
        FedDC gradient correction term:

            1 / (eta * K) * < theta_i, g_i - g >

        Use <theta_i - w, g_i - g> for numerical stability.
        It has the same gradient w.r.t. theta_i.
        """
        loss = None

        denom = max(float(lr) * float(local_steps), 1e-12)

        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue

            if name not in local_update_last:
                continue

            if name not in global_update_last:
                continue

            w = global_state[name].to(p.device)
            g_i = local_update_last[name].to(p.device)
            g = global_update_last[name].to(p.device)

            corr = (g_i - g) / denom

            term = torch.sum((p - w) * corr)

            if loss is None:
                loss = term
            else:
                loss = loss + term

        if loss is None:
            return torch.zeros(1).cuda().float()

        return loss

    @torch.no_grad()
    def _feddc_update_drift_and_update(
            self,
            net,
            global_state,
            local_drift,
    ):
        """
        FedDC drift update:

            h_i^+ = h_i + (theta_i^+ - theta_i)

        Here theta_i is the initial global model at this round.
        Also return current local update:

            update_i = theta_i^+ - theta_i
        """
        new_drift = OrderedDict()
        new_update = OrderedDict()

        for name, p in net.named_parameters():
            if name not in local_drift:
                continue

            theta_start = global_state[name].detach().cpu()
            theta_end = p.detach().cpu()

            update_i = theta_end - theta_start

            new_update[name] = update_i
            new_drift[name] = local_drift[name].detach().cpu() + update_i

        return new_drift, new_update

    @torch.no_grad()
    def _feddc_corrected_state_dict(
            self,
            net,
            new_drift,
    ):
        """
        FedDC upload state:

            corrected_theta_i = theta_i^+ + h_i^+
        """
        local_state = net.state_dict()
        corrected_state = OrderedDict()

        for key, value in local_state.items():
            value_cpu = value.detach().cpu()

            if key in new_drift and torch.is_floating_point(value_cpu):
                corrected_state[key] = value_cpu + new_drift[key].detach().cpu()
            else:
                corrected_state[key] = value_cpu

        return corrected_state

    @torch.no_grad()
    def _feddyn_update_client_dyn_grad(
            self,
            net,
            global_state,
            client_dyn_grad,
            alpha,
    ):
        """
        FedDyn Algorithm 1:
            ∇L_k(theta_k^t)
            =
            ∇L_k(theta_k^{t-1})
            - alpha * (theta_k^t - theta^{t-1})

        这里 client_dyn_grad 存的就是每个客户端的历史梯度记忆。
        """
        new_dyn_grad = OrderedDict()

        for name, p in net.named_parameters():
            if name not in client_dyn_grad:
                continue

            old_g = client_dyn_grad[name].detach().cpu()
            theta_global = global_state[name].detach().cpu()
            theta_local = p.detach().cpu()

            new_dyn_grad[name] = (
                    old_g
                    - float(alpha) * (theta_local - theta_global)
            )

        return new_dyn_grad

    def _sam_grad_norm(self, net, eps=1e-12):
        """
        Compute ||g||_2 over all trainable parameters with gradients.
        """
        norms = []

        for p in net.parameters():
            if p.grad is None:
                continue
            norms.append(torch.norm(p.grad.detach(), p=2))

        if len(norms) == 0:
            return torch.tensor(0.0).cuda()

        return torch.norm(torch.stack(norms), p=2).clamp_min(eps)

    @torch.no_grad()
    def _sam_add_perturbation(self, net, rho, grad_norm):
        """
        FedSAM/SAM first step:
            w_tilde = w + rho * g / ||g||

        Return:
            e_ws: perturbation for restoring parameters later.
        """
        e_ws = {}

        scale = float(rho) / grad_norm.clamp_min(1e-12)

        for name, p in net.named_parameters():
            if p.grad is None:
                continue

            e_w = p.grad.detach() * scale.to(p.device)
            p.add_(e_w)
            e_ws[name] = e_w.detach().clone()

        return e_ws

    @torch.no_grad()
    def _sam_remove_perturbation(self, net, e_ws):
        """
        Restore:
            w = w_tilde - e_w
        """
        for name, p in net.named_parameters():
            if name in e_ws:
                p.sub_(e_ws[name].to(p.device))

    def _fedclam_get_proxy_train_loader(self):
        """
        FedCLAM proxy validation set built from seq-style combination loaders.

        Rule:
            - Within the same global round, init_val_loss and trained_val_loss use
              the same proxy batches.
            - At the beginning of a new global round, resample one batch from each
              available modality-combination loader.
            - Instead of randomly selecting 10 samples from self.dataset, we sample
              once from each available meta_loader[combo_id], following the same
              combination-level data source used by seq training.

        Return:
            A list of data batches:
                [(x, target, mask, name), ...]
            This works because _fedclam_eval_loss only does:
                for data in loader:
                    ...
        """
        current_round = int(getattr(self, "fedclam_round_idx", 0))

        # 当前 round 已经构造过 proxy，则训练前/训练后复用同一批
        if (
                hasattr(self, "_fedclam_proxy_train_loader")
                and hasattr(self, "_fedclam_proxy_round_idx")
                and self._fedclam_proxy_round_idx == current_round
        ):
            return self._fedclam_proxy_train_loader

        # 每轮重新构造 proxy
        seed = (
                int(getattr(self.args, "seed", 0))
                + 10007 * int(self.id)
                + 97 * current_round
        )
        rng = np.random.RandomState(seed)

        # 客户端当前真正可用的组合 loader
        available_combo_ids = [
            cid for cid in range(15)
            if self.meta_loader[cid] is not None
        ]

        if len(available_combo_ids) == 0:
            raise RuntimeError(
                f"Client {self.id} has no available meta_loader for FedCLAM proxy."
            )

        # 随机打乱组合顺序：每轮顺序不同，但同一轮 init/trained eval 一致
        available_combo_ids = list(available_combo_ids)
        rng.shuffle(available_combo_ids)

        proxy_batches = []
        proxy_combo_ids = []

        for cid in available_combo_ids:
            try:
                loader_iter = iter(self.meta_loader[cid])
                data = next(loader_iter)
            except StopIteration:
                logging.warning(
                    f"Round {current_round} | Client {self.id} | "
                    f"FedCLAM proxy skips empty combo {cid} ({DSNET_COMBO_NAMES[cid]})."
                )
                continue

            proxy_batches.append(data)
            proxy_combo_ids.append(cid)

        if len(proxy_batches) == 0:
            raise RuntimeError(
                f"Client {self.id} failed to build FedCLAM proxy batches. "
                f"All available meta_loaders are empty."
            )

        self._fedclam_proxy_round_idx = current_round
        self._fedclam_proxy_train_loader = proxy_batches
        self._fedclam_proxy_combo_ids = proxy_combo_ids

        logging.info(
            f"Round {current_round} | Client {self.id} | "
            f"FedCLAM uses seq-style proxy validation with "
            f"{len(proxy_combo_ids)} combination batches: "
            f"{[(cid, DSNET_COMBO_NAMES[cid]) for cid in proxy_combo_ids]}"
        )

        return self._fedclam_proxy_train_loader

    # def _fedclam_get_proxy_train_loader(self):
    #     """
    #     Use a fixed subset of local training samples as FedCLAM proxy validation set.
    #
    #     Rule:
    #         - Within the same global round, init_val_loss and trained_val_loss use
    #           the same proxy samples.
    #         - At the beginning of a new global round, resample proxy samples.
    #     """
    #     current_round = int(getattr(self, "fedclam_round_idx", 0))
    #
    #     # 如果当前 round 已经创建过 proxy loader，则直接复用
    #     if (
    #             hasattr(self, "_fedclam_proxy_train_loader")
    #             and hasattr(self, "_fedclam_proxy_round_idx")
    #             and self._fedclam_proxy_round_idx == current_round
    #     ):
    #         return self._fedclam_proxy_train_loader
    #
    #     # 否则说明进入了新的 global round，需要重新抽 proxy 样本
    #     n_proxy = int(getattr(self.args, "fedclam_proxy_train_samples", 10))
    #     n_proxy = min(n_proxy, len(self.dataset))
    #
    #     seed = (
    #             int(getattr(self.args, "seed", 0))
    #             + 10007 * int(self.id)
    #             + 97 * current_round
    #     )
    #     rng = np.random.RandomState(seed)
    #
    #     if n_proxy >= len(self.dataset):
    #         proxy_indices = list(range(len(self.dataset)))
    #     else:
    #         proxy_indices = rng.choice(
    #             len(self.dataset),
    #             size=n_proxy,
    #             replace=False,
    #         ).tolist()
    #
    #     proxy_subset = Subset(
    #         self.dataset,
    #         proxy_indices,
    #     )
    # 
    #     self._fedclam_proxy_round_idx = current_round
    #     self._fedclam_proxy_train_indices = proxy_indices
    #
    #     self._fedclam_proxy_train_loader = DataLoader(
    #         dataset=proxy_subset,
    #         batch_size=self.args.batch_size,
    #         num_workers=0,
    #         pin_memory=True,
    #         shuffle=False,
    #         worker_init_fn=init_fn,
    #     )
    #
    #     logging.info(
    #         f"Round {current_round} | Client {self.id} | "
    #         f"FedCLAM samples {len(proxy_indices)} local training samples "
    #         f"as proxy validation set: {proxy_indices}"
    #     )
    #
    #     return self._fedclam_proxy_train_loader

    # @torch.no_grad()
    # def _fedclam_eval_loss(
    #         self,
    #         net,
    #         use_fim=False,
    #         fim_lambda=0.0,
    # ):
    #     """
    #     FedCLAM validation loss.
    #
    #     Important:
    #     Use fixed validation masks to avoid random-mask noise when computing
    #     init_val_loss and trained_val_loss.
    #     """
    #     was_training = net.training
    #
    #     net.eval()
    #     net.module.is_training = True
    #
    #     # loader = getattr(self, "ldr_val", None)
    #     #
    #     # if loader is None:
    #     #     raise RuntimeError(
    #     #         "FedCLAM requires validation loader. "
    #     #         "Please pass val_loader=valid_loader when constructing LocalUpdate."
    #     #     )
    #     loader = self._fedclam_get_proxy_train_loader()
    #
    #     # 固定验证 mask，避免 Brats_loadall_val_nii 内部随机 mask 影响 FedCLAM 统计
    #     val_mask_mode = getattr(self.args, "fedclam_val_mask_mode", "all15")
    #
    #     if val_mask_mode == "full":
    #         eval_masks = torch.tensor(
    #             [[True, True, True, True]],
    #             dtype=torch.bool,
    #         )
    #
    #     elif val_mask_mode == "all15":
    #         eval_masks = DSNET_COMBO_MASKS.clone().bool()
    #
    #     elif val_mask_mode == "valid4":
    #         eval_masks = torch.tensor(
    #             [
    #                 [False, False, True, False],
    #                 [False, True, True, False],
    #                 [True, True, False, True],
    #                 [True, True, True, True],
    #             ],
    #             dtype=torch.bool,
    #         )
    #
    #     else:
    #         raise ValueError(
    #             f"Unknown fedclam_val_mask_mode: {val_mask_mode}"
    #         )
    #
    #     total_loss = 0.0
    #     total_count = 0
    #
    #     for data in loader:
    #         x, target, _, name = data
    #
    #         x = x.cuda(non_blocking=True)
    #         target = target.cuda(non_blocking=True)
    #
    #         for vm in eval_masks:
    #             mask = vm.view(1, 4).repeat(x.size(0), 1)
    #             mask = mask.to(x.device).bool()
    #
    #             loss, info = self._dsnet_seqback_regionweight_sd_base_loss(
    #                 net=net,
    #                 x=x,
    #                 target=target,
    #                 mask=mask,
    #                 use_fim=use_fim,
    #                 fim_lambda=fim_lambda,
    #             )
    #
    #             total_loss += float(loss.detach().cpu().item())
    #             total_count += 1
    #
    #     if was_training:
    #         net.train()
    #
    #     return total_loss / max(total_count, 1)
    def _fedclam_get_available_submasks(
            self,
            mask_1d,
            include_full=True,
    ):
        """
        Enumerate all non-empty subsets of the sample's available modalities.

        mask_1d: [4] bool tensor.
            Example:
                [1, 1, 0, 1]

            Return:
                [1, 0, 0, 0]
                [0, 1, 0, 0]
                [0, 0, 0, 1]
                [1, 1, 0, 0]
                [1, 0, 0, 1]
                [0, 1, 0, 1]
                [1, 1, 0, 1]

        This avoids evaluating unavailable modalities.
        """
        device = mask_1d.device
        mask_1d = mask_1d.bool()

        avail_idx = torch.nonzero(mask_1d, as_tuple=False).view(-1).tolist()
        k = len(avail_idx)

        if k == 0:
            return []

        submasks = []

        for code in range(1, 2 ** k):
            sub = torch.zeros_like(mask_1d, dtype=torch.bool, device=device)

            for j, modal_idx in enumerate(avail_idx):
                if (code >> j) & 1:
                    sub[modal_idx] = True

            if (not include_full) and torch.equal(sub, mask_1d):
                continue

            submasks.append(sub)

        return submasks

    @torch.no_grad()
    def _fedclam_eval_loss(
            self,
            net,
            use_fim=False,
            fim_lambda=0.0,
            add_geo_loss=False,
            global_geo=False,
            geo_w=False,
    ):
        """
        FedCLAM proxy validation loss.

        We use a fixed subset of local training samples as proxy validation set.

        For each proxy sample, we evaluate only:
            1. its original available-modality mask; or
            2. all non-empty subsets of its available modalities.

        We never evaluate modality combinations that contain unavailable modalities.
        This avoids leaking extra modality-combination information.
        """
        was_training = net.training

        net.eval()
        net.module.is_training = True

        loader = self._fedclam_get_proxy_train_loader()

        # Recommended:
        #   sample  : only use the original sample mask
        #   subsets : use all non-empty subsets of the original available modalities
        eval_mask_mode = getattr(
            self.args,
            "fedclam_proxy_mask_mode",
            "subsets",
        )

        include_full = bool(
            getattr(
                self.args,
                "fedclam_proxy_include_full",
                True,
            )
        )

        total_loss = 0.0
        total_count = 0

        for data in loader:
            x, target, mask, name = data

            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()

            B = x.size(0)

            for b in range(B):
                x_bs = x[b:b + 1]
                target_bs = target[b:b + 1]
                mask_bs = mask[b:b + 1]  # [1, 4]

                if eval_mask_mode == "sample":
                    eval_masks = [mask_bs[0]]

                elif eval_mask_mode == "subsets":
                    eval_masks = self._fedclam_get_available_submasks(
                        mask_bs[0],
                        include_full=include_full,
                    )

                else:
                    raise ValueError(
                        f"Unknown fedclam_proxy_mask_mode: {eval_mask_mode}. "
                        f"Use 'sample' or 'subsets'."
                    )

                for vm in eval_masks:
                    vm = vm.view(1, 4).to(x.device).bool()

                    loss, info = self._dsnet_seqback_regionweight_sd_base_loss(
                        net=net,
                        x=x_bs,
                        target=target_bs,
                        mask=vm,
                        use_fim=use_fim,
                        fim_lambda=fim_lambda,
                        add_geo_loss=add_geo_loss,
                        global_geo=global_geo,
                        geo_w=geo_w,
                    )

                    total_loss += float(loss.detach().cpu().item())
                    total_count += 1

        if was_training:
            net.train()

        return total_loss / max(total_count, 1)

    def _dsnet_seqback_regionweight_sd_base_loss(
            self,
            net,
            x,
            target,
            mask,
            use_fim=False,
            fim_lambda=0.0,
            global_geo=None,
            add_geo_loss=False,
            geo_w=1.0,
    ):
        """
        Base local objective used by:
            FedProx / SCAFFOLD / FedDyn / FedSAM

        loss =
            fuse_loss + sep_loss + prm_loss + sd_loss

        The model should be regionweight DSNet.
        """
        fuse_loss = torch.zeros(1, device=x.device).float()
        sep_loss_m = torch.zeros(4, device=x.device).float()
        prm_loss = torch.zeros(1, device=x.device).float()
        sd_loss = torch.zeros(1, device=x.device).float()
        fim_loss = torch.zeros(1, device=x.device).float()
        geo_loss = torch.zeros(1, device=x.device).float()
        modal_counter = torch.zeros(4).cpu().float()
        for bs in range(x.size(0)):
            x_bs = x[bs:bs + 1]
            target_bs = target[bs:bs + 1]
            mask_bs = mask[bs:bs + 1]
            fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                x_bs,
                mask_bs,
            )
            geo_loss_bs = torch.zeros(1, device=x_bs.device).float()

            if bool(add_geo_loss) and global_geo is not None:
                geo_loss_bs = self._dsnet_geo_perturb_loss(
                    net=net,
                    sep_feature_bs=sep_feature_bs,
                    fuse_logits=fuse_logits,
                    target_bs=target_bs,
                    mask_bs=mask_bs,
                    global_geo=global_geo,
                )

            geo_loss += float(geo_w) * geo_loss_bs
            if bool(use_fim):
                fim_loss += self._fedclam_fim_loss(
                    x_bs=x_bs,
                    pred_prob=fuse_pred_bs,
                    target_bs=target_bs,
                    mask_bs=mask_bs,
                )
            visible = mask_bs[0].bool()
            modal_counter += visible.detach().cpu().float()
            # 1. fuse loss
            fuse_loss_sample = self._dsnet_seg_loss(
                fuse_pred_bs,
                target_bs,
            )
            fuse_loss += fuse_loss_sample
            # 2. sep loss
            for m, sep_pred in enumerate(sep_preds_bs):
                if bool(visible[m].item()) and not isinstance(sep_pred, int):
                    sep_m = self._dsnet_seg_loss(
                        sep_pred,
                        target_bs,
                    )
                    sep_loss_m[m] += sep_m
            # 3. prm loss
            weight_prm = 1.0
            for prm_pred in prm_preds_bs:
                weight_prm /= 2.0
                prm_loss += weight_prm * self._dsnet_seg_loss(
                    prm_pred,
                    target_bs,
                )
            # 4. self-distillation:
            # teacher = fused prediction
            # student = available uni-modal sep prediction
            teacher_prob = fuse_pred_bs.detach()
            eps = 1e-8
            sd_sum = torch.zeros(1, device=x_bs.device).float()
            sd_cnt = 0
            for m, sep_pred in enumerate(sep_preds_bs):
                if bool(visible[m].item()) and not isinstance(sep_pred, int):
                    student_log_prob = torch.log(
                        sep_pred.clamp_min(eps)
                    )
                    sd_m = F.kl_div(
                        student_log_prob,
                        teacher_prob,
                        reduction='none',
                    ).sum(dim=1).mean()
                    sd_sum += sd_m
                    sd_cnt += 1
            if sd_cnt > 0:
                sd_loss += sd_sum / sd_cnt
        sep_loss = sep_loss_m.sum()
        loss = (
                fuse_loss
                + sep_loss
                + prm_loss
                + sd_loss
                + float(fim_lambda) * fim_loss
                + geo_loss
        )
        info = {
            "loss": loss,
            "fuse_loss": fuse_loss,
            "sep_loss": sep_loss,
            "sep_loss_m": sep_loss_m,
            "prm_loss": prm_loss,
            "sd_loss": sd_loss,
            "fim_loss": fim_loss,
            "geo_loss": geo_loss,
            "modal_counter": modal_counter,
        }
        return loss, info

    def _scaffold_correct_gradients(
            self,
            net,
            server_control,
            client_control,
    ):
        """
        SCAFFOLD local gradient correction.

        Paper update:
            y_i <- y_i - eta_l * (g_i(y_i) - c_i + c)

        Since p.grad currently stores g_i(y_i),
        we do:
            p.grad <- p.grad - c_i + c
        """
        for name, p in net.named_parameters():
            if p.grad is None:
                continue

            if name not in server_control:
                continue

            c = server_control[name].to(p.grad.device)
            ci = client_control[name].to(p.grad.device)

            p.grad.add_(c - ci)

    @torch.no_grad()
    def _dsnet_sym_kl(self, p, q, eps=1e-6):
        """
        p, q: softmax probability [B, C, H, W, D]
        """
        p = p.clamp_min(eps)
        q = q.clamp_min(eps)
        kl_pq = (p * (p.log() - q.log())).sum(dim=1).mean()
        kl_qp = (q * (q.log() - p.log())).sum(dim=1).mean()
        return 0.5 * (kl_pq + kl_qp)

    @torch.no_grad()
    def _dsnet_agreement(self, p, q):
        """
        p, q: softmax probability [B, C, H, W, D]
        return: voxel-level hard prediction agreement
        """
        return (torch.argmax(p, dim=1) == torch.argmax(q, dim=1)).float().mean()

    @torch.no_grad()
    def _dsnet_feature_stats(
        self,
        sep_feature_bs,
        multi_feature_bs,
        target_bs,
        mask_bs,
        min_voxels=20,
    ):
        """
        返回：
        1. 每个可见模态 feature 与 fused feature 的 foreground pooled cosine
        2. 可见模态之间 same-class prototype cosine
        3. 每个模态前景 feature norm / variance

        sep_feature_bs: tuple/list of 4 tensors, each [1, C, H, W, D]
        multi_feature_bs: tensor [1, C, H, W, D]
        """
        device = target_bs.device
        visible = mask_bs[0].bool()
        gt = torch.argmax(target_bs, dim=1)  # [1, H, W, D]
        fg = gt > 0                         # [1, H, W, D]

        out = {
            "fuse_modal_cos": torch.zeros(4, device=device),
            "modal_fg_norm": torch.zeros(4, device=device),
            "modal_fg_var": torch.zeros(4, device=device),
            "cross_modal_same_class_cos_sum": torch.tensor(0.0, device=device),
            "cross_modal_same_class_cos_count": torch.tensor(0.0, device=device),
        }

        if sep_feature_bs is None or multi_feature_bs is None:
            return out

        fg_flat = fg[0].flatten()  # [N]
        if fg_flat.sum().item() < min_voxels:
            return out

        fuse_flat = multi_feature_bs[0].detach().flatten(1)  # [C, N]
        fuse_fg_proto = fuse_flat[:, fg_flat].mean(dim=1)
        fuse_fg_proto = F.normalize(fuse_fg_proto, dim=0)

        modal_class_proto = [[None for _ in range(self.num_cls)] for _ in range(4)]

        for m in range(4):
            if not bool(visible[m].item()):
                continue

            feat_m = sep_feature_bs[m].detach()
            feat_flat = feat_m[0].flatten(1)  # [C, N]

            fg_feat = feat_flat[:, fg_flat]
            if fg_feat.numel() == 0:
                continue

            fg_proto = fg_feat.mean(dim=1)
            fg_proto_norm = F.normalize(fg_proto, dim=0)

            out["fuse_modal_cos"][m] = F.cosine_similarity(
                fuse_fg_proto.view(1, -1),
                fg_proto_norm.view(1, -1),
                dim=1
            )[0]

            out["modal_fg_norm"][m] = fg_proto.norm(p=2)
            out["modal_fg_var"][m] = fg_feat.var(dim=1).mean()

            for c in range(1, self.num_cls):
                cls_mask = (gt[0].flatten() == c)
                if cls_mask.sum().item() < min_voxels:
                    continue
                proto_c = feat_flat[:, cls_mask].mean(dim=1)
                modal_class_proto[m][c] = F.normalize(proto_c, dim=0)

        # 同一类别、不同可见模态之间的 prototype cosine
        for c in range(1, self.num_cls):
            protos = []
            for m in range(4):
                if bool(visible[m].item()) and modal_class_proto[m][c] is not None:
                    protos.append(modal_class_proto[m][c])
            if len(protos) < 2:
                continue
            for a in range(len(protos)):
                for b in range(a + 1, len(protos)):
                    cos_ab = F.cosine_similarity(
                        protos[a].view(1, -1),
                        protos[b].view(1, -1),
                        dim=1
                    )[0]
                    out["cross_modal_same_class_cos_sum"] += cos_ab
                    out["cross_modal_same_class_cos_count"] += 1.0

        return out

    def _dsnet_class_proto(self, feat, target, min_voxels=20):
        """
        feat:   [1, F, H, W, D]
        target: [1, C, H, W, D]
        return:
            proto: [C, F]
            count: [C]
        """
        device = feat.device
        C = self.num_cls
        Fdim = feat.shape[1]

        proto = torch.zeros(C, Fdim, device=device)
        count = torch.zeros(C, device=device)

        gt = torch.argmax(target, dim=1)  # [1,H,W,D]
        gt_flat = gt[0].flatten()
        feat_flat = feat[0].flatten(1)  # [F,N]

        for c in range(C):
            mask_c = (gt_flat == c)
            n = int(mask_c.sum().item())
            if n < min_voxels:
                continue

            proto[c] = feat_flat[:, mask_c].mean(dim=1)
            count[c] = 1.0

        return proto, count

    def _dsnet_proto_l2(self, p1, p2, valid_mask):
        """
        p1/p2: [C,F]
        valid_mask: [C]
        """
        if valid_mask.sum().item() <= 0:
            return torch.zeros(1, device=p1.device).float()

        diff = (p1 - p2).pow(2).sum(dim=1)
        return (diff * valid_mask.float()).sum() / valid_mask.float().sum().clamp_min(1.0)

    @torch.no_grad()
    def _dsnet_grad_norms(self, net):
        """
        DSNet 参数命名大致为：
        module.dsnet.module.inc...
        module.dsnet.module.down...
        module.dsnet.module.up...
        module.dsnet.module.outc...
        norm_0 / norm_1 / norm_2 / norm_3 是模态特异 GroupNorm。
        """
        groups = {
            "shared_encoder": 0.0,
            "shared_decoder": 0.0,
            "norm_flair": 0.0,
            "norm_t1ce": 0.0,
            "norm_t1": 0.0,
            "norm_t2": 0.0,
            "out_head": 0.0,
            "all": 0.0,
        }

        for name, p in net.named_parameters():
            if p.grad is None:
                continue
            g2 = float(p.grad.detach().float().norm(p=2).item() ** 2)
            groups["all"] += g2

            if "norm_0" in name:
                groups["norm_flair"] += g2
            elif "norm_1" in name:
                groups["norm_t1ce"] += g2
            elif "norm_2" in name:
                groups["norm_t1"] += g2
            elif "norm_3" in name:
                groups["norm_t2"] += g2
            elif ".outc." in name:
                groups["out_head"] += g2
            elif any(k in name for k in [".inc.", ".down1.", ".down2.", ".down3.", ".down4."]):
                groups["shared_encoder"] += g2
            elif any(k in name for k in [".up1.", ".up2.", ".up3.", ".up4."]):
                groups["shared_decoder"] += g2

        for k in groups:
            groups[k] = groups[k] ** 0.5

        norm_values = [
            groups["norm_flair"],
            groups["norm_t1ce"],
            groups["norm_t1"],
            groups["norm_t2"],
        ]
        nonzero = [v for v in norm_values if v > 0]
        if len(nonzero) > 0:
            groups["norm_balance_max_min"] = max(nonzero) / (min(nonzero) + 1e-12)
        else:
            groups["norm_balance_max_min"] = 0.0

        return groups

    def _dsnet_shared_grad_params(self, net):
        """
        只取 DSNet shared 参数来比较梯度方向。
        排除 norm_0~norm_3，避免模态特异 GroupNorm 干扰余弦相似度。
        """
        params = []

        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue

            # 排除模态特异 norm 参数
            if "norm_" in name:
                continue

            # 只保留 DSNet 参数，避免误把其他模块加进来
            if "dsnet" not in name:
                continue

            params.append(p)

        return params

    def _flatten_grad_from_loss(self, loss, params):
        """
        loss: scalar tensor
        params: list of parameters

        返回 flatten 后的梯度向量。
        注意：这里不会写入 p.grad，不影响后面的 loss.backward()。
        """
        grads = torch.autograd.grad(
            loss,
            params,
            retain_graph=True,
            allow_unused=True
        )

        vecs = []
        for g, p in zip(grads, params):
            if g is None:
                vecs.append(torch.zeros_like(p).reshape(-1))
            else:
                vecs.append(g.detach().reshape(-1))

        if len(vecs) == 0:
            return None

        return torch.cat(vecs, dim=0)

    def _assign_flat_grad_to_params(self, params, flat_grad):
        """
        将一个 flatten 后的梯度向量写回 params.grad。
        """
        offset = 0

        for p in params:
            n = p.numel()
            g = flat_grad[offset: offset + n].view_as(p).to(p.device)

            if p.grad is None:
                p.grad = torch.zeros_like(p)

            p.grad.copy_(g)

            offset += n

        assert offset == flat_grad.numel(), \
            f"flat_grad size mismatch: used {offset}, total {flat_grad.numel()}"

    def _dsnet_apply_modal_grad_coeffs(self, net, coeffs):
        """
        coeffs: tensor/list, length=4
            coeffs[0] -> flair / norm_0
            coeffs[1] -> t1ce / norm_1
            coeffs[2] -> t1 / norm_2
            coeffs[3] -> t2 / norm_3

        默认只缩放模态特异 norm 参数。
        """
        if not torch.is_tensor(coeffs):
            coeffs = torch.tensor(coeffs).float()

        for name, p in net.named_parameters():
            if p.grad is None:
                continue

            if "norm_0" in name:
                p.grad.mul_(coeffs[0].to(p.grad.device))
            elif "norm_1" in name:
                p.grad.mul_(coeffs[1].to(p.grad.device))
            elif "norm_2" in name:
                p.grad.mul_(coeffs[2].to(p.grad.device))
            elif "norm_3" in name:
                p.grad.mul_(coeffs[3].to(p.grad.device))

    def _dsnet_ogm_coeffs(self, sep_preds, target_bs, mask_bs):
        """
        使用 OGM.py 里的 ogm_ge_alphas。
        sep_preds: list length=4, each probability [B,C,H,W,D]
        target_bs: one-hot [B,C,H,W,D]
        mask_bs: [B,4]
        """
        alphas, present = ogm_ge_alphas(
            aux_probs_dict=sep_preds,
            target=target_bs,
            mask=mask_bs,
        )

        names = ["flair", "t1ce", "t1", "t2"]

        coeffs = torch.ones(4, device=target_bs.device)

        for i, n in enumerate(names):
            if n in alphas:
                coeffs[i] = alphas[n].to(target_bs.device).float()

        return coeffs.detach()

    @torch.no_grad()
    def _dsnet_agm_coeffs(self, net, x_bs, target_bs, mask_bs, rnd):
        """
        AGM-style modality modulation coefficient.

        先用 Shapley-like phi_m_prob 得到每个模态贡献输出，
        再用每个模态的 loss 和历史 s_hat 计算 kmt。
        """
        visible = mask_bs[0].bool()
        coeffs = torch.ones(4, device=x_bs.device)

        if visible.sum().item() <= 1:
            return coeffs

        alpha = float(getattr(self.args, "agm_alpha", 0.5))

        phi_full_prob, phi_m_prob = compute_phi_m_from_x_and_mask(
            net,
            x_bs,
            mask_bs,
        )

        smt = torch.zeros(4, device=x_bs.device)

        count_mod = 0
        st_avg = torch.zeros(1, device=x_bs.device)
        st_hat_avg = torch.zeros(1, device=x_bs.device)

        for m in range(4):
            if bool(visible[m].item()):
                smt[m] = self._dsnet_seg_loss(phi_m_prob[m], target_bs).detach()
                st_avg += smt[m]
                st_hat_avg += float(self.AGM_s_hat[m])
                count_mod += 1

        if count_mod <= 1:
            return coeffs

        st_avg = st_avg / count_mod
        st_hat_avg = st_hat_avg / count_mod

        for m in range(4):
            if bool(visible[m].item()):
                rmt = torch.exp((smt[m] - st_avg) * count_mod / (count_mod - 1))
                tao_mt = torch.exp(
                    (torch.tensor(float(self.AGM_s_hat[m]), device=x_bs.device) - st_hat_avg)
                    * count_mod / (count_mod - 1)
                )

                coeffs[m] = torch.exp(-alpha * (rmt - tao_mt)).clamp(0.1, 2.0)

                # EMA-like historical estimate
                self.AGM_s_hat[m] = (
                        float(self.AGM_s_hat[m]) * (rnd / (rnd + 1.0))
                        + float(smt[m].detach().cpu().item()) * (1.0 / (rnd + 1.0))
                )

        return coeffs.detach()

    def _dsnet_modality_grad_params(self, net, modal_id):
        """
        MMPareto 原文作用在第 k 个 unimodal encoder 参数 theta_k 上。

        DSNet 没有完全独立的 unimodal encoder，因此这里将：
            norm_0 -> flair
            norm_1 -> t1ce
            norm_2 -> t1
            norm_3 -> t2

        作为每个模态的模态专属参数。
        """
        params = []

        key = f"norm_{modal_id}"

        for name, p in net.named_parameters():
            if not p.requires_grad:
                continue

            if key in name:
                params.append(p)

        return params

    def _mmpareto_two_task_alpha(self, g_m, g_u, eps=1e-12):
        """
        解二任务 Pareto convex hull min-norm:
            min_a || a*g_m + (1-a)*g_u ||^2
            s.t. a in [0,1]

        return:
            alpha_m, alpha_u
        """
        gmgm = torch.dot(g_m, g_m)
        gugu = torch.dot(g_u, g_u)
        gmgu = torch.dot(g_m, g_u)

        denom = gmgm + gugu - 2.0 * gmgu

        if denom.abs().item() < eps:
            alpha_m = torch.tensor(0.5, device=g_m.device, dtype=g_m.dtype)
        else:
            alpha_m = (gugu - gmgu) / denom
            alpha_m = torch.clamp(alpha_m, min=0.0, max=1.0)

        alpha_u = 1.0 - alpha_m

        return alpha_m, alpha_u

    def _dsnet_mmpareto_merge_pair(self, g_m, g_u, gamma=1.1, eps=1e-12):
        """
        MMPareto for one modality-specific parameter group.

        g_m:
            gradient of multimodal objective L_m
        g_u:
            gradient of unimodal objective L_u^k

        Return:
            h: merged gradient
            stats: dict for logging
        """
        if g_m is None or g_u is None:
            return None, {
                "cos": 0.0,
                "alpha_m": 0.5,
                "alpha_u": 0.5,
                "norm_m": 0.0,
                "norm_u": 0.0,
                "norm_h": 0.0,
            }

        norm_m = g_m.norm(p=2)
        norm_u = g_u.norm(p=2)

        if norm_m.item() < eps and norm_u.item() < eps:
            return torch.zeros_like(g_m), {
                "cos": 0.0,
                "alpha_m": 0.5,
                "alpha_u": 0.5,
                "norm_m": 0.0,
                "norm_u": 0.0,
                "norm_h": 0.0,
            }

        if norm_m.item() < eps:
            h = gamma * g_u
            return h.detach(), {
                "cos": 0.0,
                "alpha_m": 0.0,
                "alpha_u": 1.0,
                "norm_m": 0.0,
                "norm_u": float(norm_u.detach().cpu().item()),
                "norm_h": float(h.norm().detach().cpu().item()),
            }

        if norm_u.item() < eps:
            h = gamma * g_m
            return h.detach(), {
                "cos": 0.0,
                "alpha_m": 1.0,
                "alpha_u": 0.0,
                "norm_m": float(norm_m.detach().cpu().item()),
                "norm_u": 0.0,
                "norm_h": float(h.norm().detach().cpu().item()),
            }

        cos_beta = torch.dot(g_m, g_u) / (norm_m * norm_u + eps)

        # Non-conflict case: cos beta >= 0
        # paper: 2 alpha_m = 2 alpha_u = 1
        if cos_beta.item() >= 0:
            alpha_m = torch.tensor(0.5, device=g_m.device, dtype=g_m.dtype)
            alpha_u = torch.tensor(0.5, device=g_m.device, dtype=g_m.dtype)

        # Conflict case: solve Pareto problem
        else:
            alpha_m, alpha_u = self._mmpareto_two_task_alpha(g_m, g_u, eps=eps)

        h_prime = 2.0 * alpha_m * g_m + 2.0 * alpha_u * g_u

        h_prime_norm = h_prime.norm(p=2)
        uniform_norm = (g_m + g_u).norm(p=2)

        if h_prime_norm.item() < eps or uniform_norm.item() < eps:
            h = h_prime
        else:
            h = h_prime / (h_prime_norm + eps) * (float(gamma) * uniform_norm)

        stats = {
            "cos": float(cos_beta.detach().cpu().item()),
            "alpha_m": float(alpha_m.detach().cpu().item()),
            "alpha_u": float(alpha_u.detach().cpu().item()),
            "norm_m": float(norm_m.detach().cpu().item()),
            "norm_u": float(norm_u.detach().cpu().item()),
            "norm_h": float(h.norm().detach().cpu().item()),
        }

        return h.detach(), stats

    def _dsnet_init_passion_state(self, iter_per_epoch):
        """
        Strictly follow PASSION code:
            modal_num = number of available samples for each modality
            modal_weight = iter_per_epoch / modal_num
            imb_beta initialized as [1,1,1,1]

        In FL, this is computed on each client's local dataset.
        """
        if self.passion_imb_beta is not None:
            return

        modal_num = torch.zeros(4).float()

        for idx in range(len(self.dataset)):
            item = self.dataset[idx]

            # Most BraTS dataset returns:
            #   x, target, mask, name
            if isinstance(item, (list, tuple)) and len(item) >= 3:
                mask = item[2]
            elif isinstance(item, dict) and "mask" in item:
                mask = item["mask"]
            else:
                raise RuntimeError(
                    "Cannot find modality mask from local dataset item. "
                    "Please check dataset __getitem__ output."
                )

            mask = torch.as_tensor(mask).float().view(-1)
            modal_num += mask[:4].cpu()

        modal_num = modal_num.clamp_min(1.0)

        modal_weight = torch.tensor(
            [float(iter_per_epoch)] * 4
        ).float() / modal_num

        self.passion_modal_num = modal_num.cuda()
        self.passion_modal_weight = modal_weight.cuda()
        self.passion_imb_beta = torch.ones(4).cuda().float()
        self.passion_eta = 0.01

        logging.info(
            f"Client {self.id} | PASSION modal_num={modal_num.tolist()}, "
            f"modal_weight={modal_weight.tolist()}"
        )

    def _dsnet_passion_kl_logits(
            self,
            student_logits,
            teacher_logits,
            temp=1.0,
            eps=1e-8,
    ):
        """
        PASSION pixel-wise self-distillation for logits.

        student_logits: uni-modal logits
        teacher_logits: multi-modal logits, detached
        """
        if student_logits.shape[2:] != teacher_logits.shape[2:]:
            student_logits = F.interpolate(
                student_logits,
                size=teacher_logits.shape[2:],
                mode="trilinear",
                align_corners=False,
            )

        s_log_prob = F.log_softmax(student_logits / temp, dim=1)
        s_prob = F.softmax(student_logits / temp, dim=1)
        t_prob = F.softmax(teacher_logits.detach() / temp, dim=1).clamp_min(eps)
        t_log_prob = torch.log(t_prob)

        # KL(student || teacher), consistent with Eq.(3)'s KL[student || teacher]
        loss = (s_prob * (s_log_prob - t_log_prob)).sum(dim=1).mean()

        return (temp ** 2) * loss

    def _dsnet_passion_kl_prob(
            self,
            student_prob,
            teacher_prob,
            eps=1e-8,
    ):
        """
        PASSION pixel-wise KL for probability predictions.
        Used for DSNet prm predictions if they are already softmax probabilities.
        """
        if student_prob.shape[2:] != teacher_prob.shape[2:]:
            student_prob = F.interpolate(
                student_prob,
                size=teacher_prob.shape[2:],
                mode="trilinear",
                align_corners=False,
            )

        s = student_prob.clamp_min(eps)
        t = teacher_prob.detach().clamp_min(eps)

        return (s * (s.log() - t.log())).sum(dim=1).mean()

    def _dsnet_passion_proto_loss(
            self,
            student_feat,
            teacher_feat,
            target,
            min_voxels=20,
            eps=1e-8,
    ):
        """
        DSNet adaptation of PASSION semantic-wise self-distillation.

        student_feat: [1,F,H,W,D], uni-modal fused feature
        teacher_feat: [1,F,H,W,D], multi-modal fused feature, detached
        target:       [1,C,H,W,D]

        Return:
            proto_loss: differentiable loss
            dist:       detached semantic distance D_m for relative preference
        """
        device = student_feat.device

        teacher_feat = teacher_feat.detach()

        gt = torch.argmax(target, dim=1)  # [1,H,W,D]
        gt_flat = gt[0].flatten()  # [N]

        s_flat = student_feat[0].flatten(1).transpose(0, 1)  # [N,F]
        t_flat = teacher_feat[0].flatten(1).transpose(0, 1)  # [N,F]

        losses = []

        for c in range(self.num_cls):
            cls_mask = (gt_flat == c)

            if int(cls_mask.sum().item()) < min_voxels:
                continue

            proto_s = s_flat[cls_mask].mean(dim=0)  # [F]
            proto_t = t_flat[cls_mask].mean(dim=0)  # [F]

            proto_s = F.normalize(proto_s, dim=0)
            proto_t = F.normalize(proto_t, dim=0)

            s_norm = F.normalize(s_flat, dim=1)
            t_norm = F.normalize(t_flat, dim=1)

            sim_s = torch.matmul(s_norm, proto_s)  # [N]
            sim_t = torch.matmul(t_norm, proto_t).detach()  # [N]

            losses.append((sim_s - sim_t).pow(2).mean())

        if len(losses) == 0:
            loss = torch.zeros(1, device=device).float()
        else:
            loss = torch.stack(losses).mean()

        dist = loss.detach()

        return loss, dist

    def _dsnet_passion_geo_loss_for_sample(
            self,
            net,
            x_bs,
            target_bs,
            mask_bs,
            global_geo=None,
            rnd=0,
    ):
        """
        DSNet adaptation of PASSION + Geo.

        Strictly follows PASSION training code:
            - pixel-wise self-distillation: kl_loss_m
            - semantic-wise self-distillation: proto_loss_m and dist_m
            - relative preference: rp_iter = dist / dist_avg - 1
            - task-wise mask: rp_mask = rp_iter > 0
            - gradient-wise beta: self.passion_imb_beta, updated per round
            - warm-up controlled by region_fusion_start_epoch

        Extra:
            + geo_loss, for your Geo + PASSION comparison.
        """
        device = x_bs.device
        temp = float(getattr(self.args, "temp", 1.0))
        start_epoch = int(getattr(self.args, "region_fusion_start_epoch", 0))

        imb_beta = self.passion_imb_beta.to(device)
        modal_weight = self.passion_modal_weight.to(device)

        visible = mask_bs[0].bool()

        # ------------------------------------------------------------
        # 1. Full available-modality forward: multi-modal teacher
        # ------------------------------------------------------------
        fuse_pred, sep_preds, prm_preds, kd_pred, sep_logits, fuse_logits, sep_feature, _, multi_feature = net(
            x_bs,
            mask_bs,
        )

        fuse_loss = self._dsnet_seg_loss(fuse_pred, target_bs)

        prm_loss = torch.zeros(1, device=device).float()
        weight_prm = 1.0

        for prm_pred in prm_preds:
            weight_prm /= 2.0
            prm_loss += weight_prm * self._dsnet_seg_loss(
                prm_pred,
                target_bs,
            )

        sep_loss_m = torch.zeros(4, device=device).float()
        kl_loss_m = torch.zeros(4, device=device).float()
        proto_loss_m = torch.zeros(4, device=device).float()
        dist_m = torch.zeros(4, device=device).float()

        # ------------------------------------------------------------
        # 2. Geo loss from full forward
        # ------------------------------------------------------------
        geo_loss = torch.zeros(1, device=device).float()

        if bool(getattr(self.args, "dsnet_geo_perturb", 0)) and global_geo is not None:
            geo_loss = self._dsnet_geo_perturb_loss(
                net=net,
                sep_feature_bs=sep_feature,
                fuse_logits=fuse_logits,
                target_bs=target_bs,
                mask_bs=mask_bs,
                global_geo=global_geo,
            )

        # ------------------------------------------------------------
        # 3. For each visible modality:
        #    compute sep loss, pixel-wise KL, semantic-wise proto loss
        # ------------------------------------------------------------
        for m in range(4):
            if not bool(visible[m].item()):
                continue

            # 3.1 uni-modal segmentation loss from DSNet sep branch
            if not isinstance(sep_preds[m], int):
                sep_loss_m[m] = self._dsnet_seg_loss(
                    sep_preds[m],
                    target_bs,
                )

            # 3.2 one-hot modality forward
            one_mask = torch.zeros_like(mask_bs).bool()
            one_mask[0, m] = True

            fuse_pred_m, sep_preds_m, prm_preds_m, kd_pred_m, sep_logits_m, fuse_logits_m, sep_feature_m, _, multi_feature_m = net(
                x_bs,
                one_mask,
            )

            # 3.3 pixel-wise self-distillation: final logits
            # kl_loss_m[m] += self._dsnet_passion_kl_logits(
            #     student_logits=fuse_logits_m,
            #     teacher_logits=fuse_logits.detach(),
            #     temp=temp,
            # )
            if hasattr(criterions, "temp_kl_loss"):
                kl_loss_m[m] += criterions.temp_kl_loss(
                    fuse_logits_m,
                    fuse_logits.detach(),
                    target_bs,
                    num_cls=self.num_cls,
                    temp=temp,
                )
            else:
                kl_loss_m[m] += self._dsnet_passion_kl_logits(
                    student_logits=fuse_logits_m,
                    teacher_logits=fuse_logits.detach(),
                    temp=temp,
                )

            # 3.4 pixel-wise self-distillation: deep predictions
            weight_prm = 1.0
            for prm_pred, prm_pred_m in zip(prm_preds, prm_preds_m):
                weight_prm /= 2.0
                kl_loss_m[m] += weight_prm * self._dsnet_passion_kl_prob(
                    student_prob=prm_pred_m,
                    teacher_prob=prm_pred.detach(),
                )

            # 3.5 semantic-wise prototype self-distillation
            # proto_m, dist_val = self._dsnet_passion_proto_loss(
            #     student_feat=multi_feature_m,
            #     teacher_feat=multi_feature.detach(),
            #     target=target_bs,
            #     min_voxels=int(getattr(self.args, "dsnet_feature_min_voxels", 20)),
            # )
            if hasattr(criterions, "prototype_passion_loss"):
                proto_m, dist_val = criterions.prototype_passion_loss(
                    multi_feature_m,
                    multi_feature.detach(),
                    target_bs,
                    fuse_logits_m,
                    fuse_logits.detach(),
                    num_cls=self.num_cls,
                    temp=temp,
                )
            else:
                proto_m, dist_val = self._dsnet_passion_proto_loss(
                    student_feat=multi_feature_m,
                    teacher_feat=multi_feature.detach(),
                    target=target_bs,
                    min_voxels=int(getattr(self.args, "dsnet_feature_min_voxels", 20)),
                )

            proto_loss_m[m] = proto_m
            dist_m[m] = dist_val

        # ------------------------------------------------------------
        # 4. Relative preference
        # Original code:
        #   dist_avg_bs = sum(dist_m_bs) / sum(mask[0])
        #   rp_iter += mask * (dist_m_bs / dist_avg_bs - 1)
        #   rp_mask = rp_iter > 0
        #
        # Note:
        #   rp_iter > 0 means D_m > D_avg, i.e., neglected modality.
        # ------------------------------------------------------------
        visible_float = visible.float()
        visible_count = visible_float.sum().clamp_min(1.0)

        dist_avg = (dist_m * visible_float).sum() / visible_count

        if dist_avg.item() <= 1e-8:
            rp_iter = torch.zeros(4, device=device).float()
        else:
            rp_iter = visible_float * (dist_m / dist_avg - 1.0)

        rp_mask = rp_iter > 0

        # ------------------------------------------------------------
        # 5. PASSION loss composition
        # Original IDT code:
        #   kl_loss = (imb_beta * modal_weight * kl_loss_m).sum()
        #   proto_loss = (rp_mask * modal_weight * proto_loss_m).sum()
        #
        # Warm-up:
        #   loss = sep_loss only
        #
        # After warm-up:
        #   loss = fuse + sep + prm + 0.5*kl + 0.1*proto
        # ------------------------------------------------------------
        kl_loss = (imb_beta * modal_weight * kl_loss_m).sum()
        proto_loss = (rp_mask.float() * modal_weight * proto_loss_m).sum()

        if rnd < start_epoch:
            sep_loss = (imb_beta * modal_weight * sep_loss_m).sum()

            # Original PASSION warmup only uses sep_loss.
            # For Geo + PASSION, we add geo_loss externally.
            passion_loss = sep_loss

        else:
            sep_loss = (
                    rp_mask.float()
                    * imb_beta
                    * modal_weight
                    * sep_loss_m
            ).sum()

            passion_loss = (
                    fuse_loss
                    + sep_loss
                    + prm_loss
                    + 0.5 * kl_loss
                    + 0.1 * proto_loss
            )

        # Geo + PASSION
        loss = passion_loss + geo_loss

        info = {
            "loss": loss,
            "passion_loss": passion_loss.detach(),
            "fuse_loss": fuse_loss.detach(),
            "sep_loss": sep_loss.detach(),
            "prm_loss": prm_loss.detach(),
            "kl_loss": kl_loss.detach(),
            "proto_loss": proto_loss.detach(),
            "geo_loss": geo_loss.detach(),
            "sep_loss_m": sep_loss_m.detach(),
            "kl_loss_m": kl_loss_m.detach(),
            "proto_loss_m": proto_loss_m.detach(),
            "dist_m": dist_m.detach(),
            "rp_iter": rp_iter.detach(),
            "rp_mask": rp_mask.detach(),
            "visible": visible.detach(),
        }

        return loss, info

    def _dsnet_geo_base_loss_for_sample(
            self,
            net,
            x_bs,
            target_bs,
            mask_bs,
            global_geo=None,
    ):
        """
        单样本损失：
            fuse_loss + sep_loss + prm_loss + geo_loss

        return:
            loss, info
        """
        fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
            x_bs,
            mask_bs,
        )

        visible = mask_bs[0].bool()
        combo_id = self._dsnet_mask_to_combo_id(mask_bs)

        fuse_loss = self._dsnet_seg_loss(fuse_pred_bs, target_bs)

        sep_loss_m = torch.zeros(4, device=x_bs.device)
        sep_loss_m_list = [
            torch.zeros(1, device=x_bs.device).float()
            for _ in range(4)
        ]

        for m, sep_pred in enumerate(sep_preds_bs):
            if bool(visible[m].item()) and not isinstance(sep_pred, int):
                sep_j = self._dsnet_seg_loss(sep_pred, target_bs)
                sep_loss_m[m] = sep_j
                sep_loss_m_list[m] = sep_j

        sep_loss = sep_loss_m.sum()

        prm_loss = torch.zeros(1, device=x_bs.device).float()
        weight_prm = 1.0

        for prm_pred in prm_preds_bs:
            weight_prm /= 2.0
            prm_loss += weight_prm * self._dsnet_seg_loss(prm_pred, target_bs)

        geo_loss = torch.zeros(1, device=x_bs.device).float()

        if bool(getattr(self.args, "dsnet_geo_perturb", 0)) and global_geo is not None:
            geo_loss = self._dsnet_geo_perturb_loss(
                net=net,
                sep_feature_bs=sep_feature_bs,
                fuse_logits=fuse_logits,
                target_bs=target_bs,
                mask_bs=mask_bs,
                global_geo=global_geo,
            )

        loss = fuse_loss + sep_loss + prm_loss + geo_loss
        multi_loss = fuse_loss + prm_loss + geo_loss

        info = {
            "combo_id": combo_id,
            "visible": visible,
            "fuse_loss": fuse_loss,
            "sep_loss": sep_loss,
            "prm_loss": prm_loss,
            "geo_loss": geo_loss,
            "multi_loss": multi_loss,
            "sep_loss_m": sep_loss_m,
            "sep_loss_m_list": sep_loss_m_list,
            "sep_preds": sep_preds_bs,
            "target": target_bs,
            "mask": mask_bs,
        }

        return loss, info

    def _dsnet_combine_task_grads(self, method, task_grads, task_losses=None):
        """
        task_grads: list of flat grad tensors
        method: mgda / pcgrad / cagrad / nashmtl / fairgrad
        """
        if len(task_grads) == 1:
            return task_grads[0]

        G = torch.stack(task_grads, dim=0)
        method = method.lower()
        n_tasks = G.size(0)

        if method == "pcgrad":
            return _project_conflicting(
                [g.clone() for g in task_grads],
                reduction="mean",
            )

        if method == "cagrad":
            return cagrad(G, n_tasks)

        if method == "fairgrad":
            return fairgrad(G, n_tasks)

        if method == "mgda":
            mgda_vecs = [
                g.detach().float()
                for g in task_grads
            ]

            sol, _ = MinNormSolver.find_min_norm_element(
                mgda_vecs
            )

            sol = np.asarray(sol, dtype=np.float32)

            w = torch.as_tensor(
                sol,
                device=G.device,
                dtype=G.dtype,
            )

            w = w / w.sum().clamp_min(1e-8)

            return (G * w.view(-1, 1)).sum(dim=0).detach()

        if method == "nashmtl":
            try:
                solver = NashMTL(
                    n_tasks=n_tasks,
                    device=G.device,
                )

                alpha = solver.get_weighted_loss(G=G)

                if not torch.is_tensor(alpha):
                    alpha = torch.tensor(alpha)

                alpha = alpha.to(G.device).float()
                alpha = alpha / alpha.sum().clamp_min(1e-8)

                return (G * alpha.view(-1, 1)).sum(dim=0).detach()

            except Exception as e:
                logging.info(f"NashMTL failed, fallback to mean grad: {e}")
                return G.mean(dim=0).detach()

        raise ValueError(f"Unknown local gradient method: {method}")

    def _dsnet_logits_from_features(self, net, feature_list):
        """
        将扰动后的 decoder feature 重新映射成单模态 logits。

        你的 DSNet 里 outc 是 parallel head：
            input:  feature_list = [feat_0, feat_1, feat_2, feat_3]
            output: logits_list  = [logit_0, logit_1, logit_2, logit_3]

        因此必须一次性把整个 feature_list 传给 outc，
        不能对每个 feat 单独调用 outc(feat)。
        """
        outc = net.module.dsnet.module.outc

        # 正确：一次性输入四个模态 feature
        logits_list = outc(feature_list)

        if isinstance(logits_list, tuple):
            logits_list = list(logits_list)

        if not isinstance(logits_list, list):
            raise RuntimeError(
                f"Expected outc(feature_list) to return list, but got {type(logits_list)}"
            )

        if len(logits_list) != 4:
            raise RuntimeError(
                f"Expected 4 modality logits, but got {len(logits_list)}"
            )

        for m, z in enumerate(logits_list):
            if not torch.is_tensor(z):
                raise RuntimeError(
                    f"logits_list[{m}] should be Tensor, but got {type(z)}"
                )

        return logits_list

    def _dsnet_apply_geo_perturb(
            self,
            sep_feature_bs,
            target_bs,
            mask_bs,
            global_geo,
    ):
        """
        对每个样本中每个可见模态、每个类别的所有 voxel feature 加同一个 beta。

        sep_feature_bs: list length=4, each [1,F,H,W,D]
        target_bs:      [1,C,H,W,D]
        mask_bs:        [1,4]
        global_geo:
            eigvals: [4,C,K]
            eigvecs: [4,C,F,K]
            count:   [4,C]
        """
        if global_geo is None or sep_feature_bs is None:
            return None

        GEO_TOPK = 5
        GEO_MIN_VOXELS = 20

        device = target_bs.device
        scale = float(getattr(self.args, "dsnet_geo_scale", 0.05))

        eigvals_all = global_geo["eigvals"].to(device).float()
        eigvecs_all = global_geo["eigvecs"].to(device).float()
        count_all = global_geo["count"].to(device).float()

        gt = torch.argmax(target_bs, dim=1)  # [1,H,W,D]
        gt_flat = gt[0].flatten()  # [N]
        visible = mask_bs[0].bool()

        pert_features = []

        for m in range(4):
            feat_m = sep_feature_bs[m]

            if (not bool(visible[m].item())) or feat_m is None or isinstance(feat_m, int):
                pert_features.append(feat_m)
                continue

            add_map = torch.zeros_like(feat_m)  # [1,F,H,W,D]
            add_flat = add_map[0].flatten(1)  # [F,N]

            K = min(GEO_TOPK, eigvals_all.shape[-1])

            for c in range(self.num_cls):
                cls_mask = (gt_flat == c)

                if int(cls_mask.sum().item()) < GEO_MIN_VOXELS:
                    continue

                # 服务器端该模态-类别样本级 prototype 太少，则不扰动
                if count_all[m, c].item() < 2:
                    continue

                eigvals = eigvals_all[m, c, :K].clamp_min(0.0)  # [K]
                eigvecs = eigvecs_all[m, c, :, :K]  # [F,K]

                eps = torch.randn(K, device=device)

                # 论文式扰动：beta = sum eps_i * lambda_i * xi_i
                coeff = eps * eigvals
                beta = torch.matmul(eigvecs, coeff)  # [F]
                beta = scale * beta

                # 同一个样本、同一个类别的所有 voxel feature 加同一个 beta
                add_flat[:, cls_mask] += beta.view(-1, 1)

            pert_features.append(feat_m + add_map.detach())

        return pert_features

    def _dsnet_average_fuse_logits(self, logits_list, mask_bs):
        """
        对可见模态的 logits 做平均融合。

        logits_list: list length=4，每个元素是 [B,C,H,W,D]
        mask_bs:     [B,4] bool

        return:
            fuse_logits: [B,C,H,W,D]
        """
        valid_logits = []

        for m in range(4):
            if not bool(mask_bs[0, m].item()):
                continue

            if m >= len(logits_list):
                continue

            if not torch.is_tensor(logits_list[m]):
                continue

            valid_logits.append(logits_list[m])

        if len(valid_logits) == 0:
            return None

        if len(valid_logits) == 1:
            return valid_logits[0]

        logits_stack = torch.stack(valid_logits, dim=0)  # [M_visible,B,C,H,W,D]
        fuse_logits = logits_stack.mean(dim=0)  # [B,C,H,W,D]

        return fuse_logits

    def _dsnet_geo_perturb_loss(
            self,
            net,
            sep_feature_bs,
            fuse_logits,
            target_bs,
            mask_bs,
            global_geo,
    ):
        """
        1. 对 sep_feature_bs 做 global geometry-guided perturbation；
        2. 用 outc 得到 perturbed sep logits；
        3. 用 region_fusion 得到 perturbed fused logits；
        4. 对 perturbed fused prediction 加 segmentation loss + 原 fused teacher consistency。
        """
        if global_geo is None:
            return torch.zeros(1, device=target_bs.device).float()

        pert_features = self._dsnet_apply_geo_perturb(
            sep_feature_bs=sep_feature_bs,
            target_bs=target_bs,
            mask_bs=mask_bs,
            global_geo=global_geo,
        )

        if pert_features is None:
            return torch.zeros(1, device=target_bs.device).float()

        pert_sep_logits = self._dsnet_logits_from_features(net, pert_features)

        use_region_fusion = bool(getattr(self.args, "dsnet_region_fusion", 0))

        if use_region_fusion:
            pert_fuse_logits, _, _ = net.module.dsnet.region_fusion(
                pert_sep_logits,
                pert_features,
                mask_bs
            )
        else:
            pert_fuse_logits = self._dsnet_average_fuse_logits(
                pert_sep_logits,
                mask_bs
            )
            if pert_fuse_logits is None:
                return torch.zeros(1, device=target_bs.device).float()

        pert_fuse_pred = F.softmax(pert_fuse_logits, dim=1)

        # hard supervision
        loss_seg = self._dsnet_seg_loss(pert_fuse_pred, target_bs)
        # consistency with original fused logits
        T = 1.0
        teacher_prob = F.softmax(fuse_logits.detach() / T, dim=1)
        student_log_prob = F.log_softmax(pert_fuse_logits / T, dim=1)

        kd_map = F.kl_div(
            student_log_prob,
            teacher_prob,
            reduction='none'
        ).sum(dim=1, keepdim=True)

        gt_label = torch.argmax(target_bs.detach(), dim=1, keepdim=True)
        weight = 1.0 + (gt_label > 0).float()

        loss_kd = (kd_map * weight).sum() / weight.sum().clamp_min(1.0)


        # return loss_seg + 1.0 * (T ** 2) * loss_kd
        return loss_seg

    @torch.no_grad()
    def _dsnet_collect_local_geo_stats(self, net):
        """
        本地训练结束后，重新前向所有本地样本。
        对每个样本、每个可用模态、每个类别计算一个平均 feature prototype。
        再基于这些样本级 prototype 计算 local mean / covariance。

        返回:
            mean:  [4,C,F]
            cov:   [4,C,F,F]
            count: [4,C]   # 样本级 prototype 数，不是 voxel 数
        """
        GEO_MIN_VOXELS = 20

        device = next(net.parameters()).device
        net.eval()
        net.module.is_training = True

        geo_loader = DataLoader(
            dataset=self.dataset,
            batch_size=1,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            worker_init_fn=init_fn
        )

        sum_feat = None
        sum_outer = None
        count = None

        for data in geo_loader:
            # 你的 idt 数据一般是 x, target, mask, name
            x, target, mask, name = data
            x = x.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            # mask = mask.to(device).bool()

            # 这里取“最大可用模态集”
            # 如果缺失模态是 zero padding，这个方式比直接信任 meta mask 更稳。
            x_abs = x.detach().abs()
            mask_max = (x_abs.flatten(2).sum(dim=2) > 0)  # [B,4]
            mask = mask_max.to(device).bool()

            for bs in range(x.size(0)):
                x_bs = x[bs:bs + 1]
                target_bs = target[bs:bs + 1]
                mask_bs = mask[bs:bs + 1]

                fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                    x_bs, mask_bs
                )

                if sep_feature_bs is None:
                    continue

                if sum_feat is None:
                    feat_dim = sep_feature_bs[0].shape[1]
                    sum_feat = torch.zeros(4, self.num_cls, feat_dim).cpu().float()
                    sum_outer = torch.zeros(4, self.num_cls, feat_dim, feat_dim).cpu().float()
                    count = torch.zeros(4, self.num_cls).cpu().float()

                visible = mask_bs[0].bool()
                gt = torch.argmax(target_bs, dim=1)  # [1,H,W,D]
                gt_flat = gt[0].flatten()

                for m in range(4):
                    if not bool(visible[m].item()):
                        continue

                    feat_m = sep_feature_bs[m]
                    if feat_m is None or isinstance(feat_m, int):
                        continue

                    feat_flat = feat_m[0].detach().flatten(1)  # [F,N]

                    for c in range(self.num_cls):
                        cls_mask = (gt_flat == c)

                        if int(cls_mask.sum().item()) < GEO_MIN_VOXELS:
                            continue

                        # 每个样本内该模态-类别的平均 feature
                        proto = feat_flat[:, cls_mask].mean(dim=1).detach().cpu().float()  # [F]

                        sum_feat[m, c] += proto
                        sum_outer[m, c] += torch.outer(proto, proto)
                        count[m, c] += 1.0

        if sum_feat is None:
            return None

        mean = torch.zeros_like(sum_feat)
        cov = torch.zeros_like(sum_outer)

        for m in range(4):
            for c in range(self.num_cls):
                if count[m, c].item() < 2:
                    continue

                mu = sum_feat[m, c] / count[m, c].clamp_min(1.0)
                second = sum_outer[m, c] / count[m, c].clamp_min(1.0)

                cov_mc = second - torch.outer(mu, mu)
                cov_mc = 0.5 * (cov_mc + cov_mc.t())
                cov_mc = cov_mc + torch.eye(cov_mc.size(0)) * 1e-6

                mean[m, c] = mu
                cov[m, c] = cov_mc

        return {
            "mean": mean,
            "cov": cov,
            "count": count,
        }

    def _dsnet_fedamm_loss(
            self,
            sep_feature_bs,
            multi_feature_bs,
            target_bs,
            mask_bs,
            global_combo_proto=None,
            combo_id=-1,
    ):
        """
        FedAMM-adapted:
        1. intra-client modal balance: unimodal proto -> multimodal proto
        2. inter-client modal-combination balance: combo proto -> global combo proto
        """
        device = target_bs.device
        visible = mask_bs[0].bool()

        if sep_feature_bs is None or multi_feature_bs is None:
            return torch.zeros(1, device=device).float()

        teacher_proto, teacher_count = self._dsnet_class_proto(
            multi_feature_bs,
            target_bs,
            min_voxels=20,
        )

        proto_list = []
        dist_list = []
        valid_modal_ids = []

        for m in range(4):
            if not bool(visible[m].item()):
                continue

            student_proto, student_count = self._dsnet_class_proto(
                sep_feature_bs[m],
                target_bs,
                min_voxels=20,
            )

            valid = (teacher_count > 0) & (student_count > 0)
            if valid.sum().item() <= 0:
                continue

            d_m = self._dsnet_proto_l2(student_proto, teacher_proto.detach(), valid)
            proto_list.append(student_proto)
            dist_list.append(d_m)
            valid_modal_ids.append(m)

        if len(dist_list) == 0:
            return torch.zeros(1, device=device).float()

        # FedAMM: D_m 越大说明越慢，权重越大。
        D = torch.stack(dist_list)
        weights = D.detach() / D.detach().sum().clamp_min(1e-8)

        loss_mb = torch.zeros(1, device=device).float()
        for w, d in zip(weights, dist_list):
            loss_mb += w * d

        loss = float(getattr(self.args, "fedamm_lambda_mb", 1.0)) * loss_mb

        # inter-client modal-combination prototype regularization
        if global_combo_proto is not None and combo_id >= 0:
            g_proto = global_combo_proto["proto"][combo_id].to(device).float()
            g_count = global_combo_proto["count"][combo_id].to(device).float()

            valid = (teacher_count > 0) & (g_count > 0)
            if valid.sum().item() > 0:
                loss_mc = self._dsnet_proto_l2(teacher_proto, g_proto.detach(), valid)
                loss = loss + float(getattr(self.args, "fedamm_lambda_mc", 1.0)) * loss_mc

        return loss

    def _dsnet_fedcmi_loss(self, sep_logits, target_bs, mask_bs):
        """
        FedCMI-adapted response distillation:
        - 当前 batch 中表现更好的模态作为 dominant teacher
        - 其他可见模态作为 weak students
        - 用 teacher soft prediction 蒸馏 weak modalities
        """
        device = target_bs.device
        visible = mask_bs[0].bool()

        gt = torch.argmax(target_bs, dim=1)  # [B,H,W,D]

        scores = []
        modal_ids = []

        for m in range(4):
            if not bool(visible[m].item()):
                continue

            logit_m = sep_logits[m]
            prob_m = F.softmax(logit_m, dim=1)
            gt_prob = prob_m.gather(1, gt.unsqueeze(1)).mean()

            scores.append(gt_prob.detach())
            modal_ids.append(m)

        if len(scores) <= 1:
            return torch.zeros(1, device=device).float()

        scores_t = torch.stack(scores)
        teacher_idx = torch.argmax(scores_t).item()
        teacher_m = modal_ids[teacher_idx]

        teacher_prob = F.softmax(sep_logits[teacher_m].detach(), dim=1)

        loss = torch.zeros(1, device=device).float()
        cnt = 0

        # FedCMI paper uses kappa=1e-3.
        kappa = float(getattr(self.args, "fedcmi_kappa", 1e-3))

        for m in modal_ids:
            if m == teacher_m:
                continue

            student_log_prob = F.log_softmax(sep_logits[m], dim=1)

            kd_map = F.kl_div(
                student_log_prob,
                teacher_prob,
                reduction='none'
            ).sum(dim=1, keepdim=True)

            # segmentation 里前景更重要
            fg = (gt.unsqueeze(1) > 0).float()
            weight = 1.0 + fg

            kd = (kd_map * weight).sum() / weight.sum().clamp_min(1.0)

            loss += kd
            cnt += 1

        if cnt > 0:
            loss = loss / cnt

        return kappa * loss

    def _dsnet_select_weak_modality(self, sep_loss_sample_m, visible):
        """
        BMSFed-style modality selection:
        当前可见模态中 sep loss 最大的模态视为 weak modality。
        """
        losses = sep_loss_sample_m.detach().clone()
        losses[~visible.bool()] = -1.0

        if visible.sum().item() <= 0:
            return -1

        return int(torch.argmax(losses).item())

    def _dsnet_bmsfed_modal_enhancement_loss(
            self,
            feat,
            target,
            global_modal_proto,
            modal_id,
            tau=1.0,
            min_voxels=20,
    ):
        """
        BMSFed modal enhancement loss, DSNet segmentation version.

        feat: [1,F,H,W,D]
        target: [1,C,H,W,D]
        global_modal_proto:
            {
                "proto": [4,C,F],
                "count": [4,C]
            }

        对当前样本中每个真实类别 c 的 feature prototype p_c，
        用 global prototypes 构造距离分类器：
            logits_j = - || normalize(p_c) - normalize(g_j) ||^2 / tau
            label = c

        这比 L2 pull 更接近 BMSFed 原文的 modal enhancement。
        """
        device = feat.device

        if global_modal_proto is None:
            return torch.zeros(1, device=device).float()

        g_proto = global_modal_proto["proto"][modal_id].to(device).float()  # [C,F]
        g_count = global_modal_proto["count"][modal_id].to(device).float()  # [C]

        proto, count = self._dsnet_class_proto(
            feat,
            target,
            min_voxels=min_voxels,
        )  # proto [C,F], count [C]

        # 只用前景类别，避免 background prototype 主导
        valid_global = g_count > 0
        if valid_global.numel() > 1:
            valid_global[0] = False

        if valid_global.sum().item() <= 1:
            return torch.zeros(1, device=device).float()

        g_norm = F.normalize(g_proto, dim=1)

        losses = []
        for c in range(1, self.num_cls):
            if count[c].item() <= 0:
                continue
            if not bool(valid_global[c].item()):
                continue

            p = proto[c:c + 1]
            p = F.normalize(p, dim=1)

            # [1,C]
            logits = -torch.cdist(p, g_norm, p=2).pow(2) / max(tau, 1e-6)

            # 没有 global prototype 的类不参与分类器
            logits[:, ~valid_global] = -1e4

            label = torch.tensor([c], device=device).long()
            losses.append(F.cross_entropy(logits, label))

        if len(losses) == 0:
            return torch.zeros(1, device=device).float()

        return torch.stack(losses).mean()

    def _dsnet_forward_base_loss(self, net, x, target, mask):
        """
        DSNet forward + base segmentation loss.

        return:
            out dict with:
                loss
                fuse_loss
                sep_loss_m
                prm_loss
                sep_logits
                sep_feature
                multi_feature
        """
        fuse_pred, sep_preds, prm_preds, kd_pred, sep_logits, fuse_logits, sep_feature, _, multi_feature = net(
            x, mask
        )

        fuse_loss = self._dsnet_seg_loss(fuse_pred, target)

        sep_loss_m = torch.zeros(4, device=x.device).float()
        for m, sep_pred in enumerate(sep_preds):
            if not isinstance(sep_pred, int):
                sep_loss_m[m] += self._dsnet_seg_loss(sep_pred, target)

        prm_loss = torch.zeros(1, device=x.device).float()
        weight_prm = 1.0
        for prm_pred in prm_preds:
            weight_prm /= 2.0
            prm_loss += weight_prm * self._dsnet_seg_loss(prm_pred, target)

        loss = fuse_loss + sep_loss_m.sum() + prm_loss

        return {
            "loss": loss,
            "fuse_loss": fuse_loss,
            "sep_loss_m": sep_loss_m,
            "prm_loss": prm_loss,
            "sep_logits": sep_logits,
            "fuse_logits": fuse_logits,
            "sep_feature": sep_feature,
            "multi_feature": multi_feature,
            "fuse_pred": fuse_pred,
        }

    @torch.no_grad()
    def _dsnet_bmsfed_modal_scores(self, sep_logits, target, visible):
        """
        计算每个可见模态的 true-class confidence。

        sep_logits[m]: [1,C,H,W,D]
        target: [1,C,H,W,D]
        visible: [4] bool

        return:
            scores: [4], unavailable modality = nan
        """
        device = target.device
        gt = torch.argmax(target, dim=1)  # [1,H,W,D]

        # 优先只看前景；如果没有前景，就退化到所有体素
        fg = gt > 0
        if fg.sum().item() <= 0:
            region = torch.ones_like(gt).bool()
        else:
            region = fg

        scores = torch.full((4,), float("nan"), device=device)

        for m in range(4):
            if not bool(visible[m].item()):
                continue
            if isinstance(sep_logits[m], int):
                continue

            prob = F.softmax(sep_logits[m], dim=1)
            gt_prob = prob.gather(1, gt.unsqueeze(1)).squeeze(1)  # [1,H,W,D]
            scores[m] = gt_prob[region].mean()

        return scores

    @torch.no_grad()
    def _dsnet_bmsfed_choose_weak(self, scores, visible, eps=1e-8):
        """
        scores: [4], nan for unavailable
        visible: [4] bool

        return:
            weak_m: int
            imbalance: float tensor
            beta: float tensor in [0,1]
        """
        valid = visible.bool() & torch.isfinite(scores)

        if valid.sum().item() <= 0:
            return -1, torch.tensor(1.0, device=scores.device), torch.tensor(0.0, device=scores.device)

        tmp_min = scores.clone()
        tmp_min[~valid] = float("inf")
        weak_m = int(torch.argmin(tmp_min).item())

        tmp_max = scores.clone()
        tmp_max[~valid] = -float("inf")
        best_m = int(torch.argmax(tmp_max).item())

        weak_score = scores[weak_m].clamp_min(eps)
        best_score = scores[best_m].clamp_min(eps)

        imbalance = best_score / weak_score
        beta = torch.clamp(imbalance - 1.0, min=0.0, max=1.0)

        return weak_m, imbalance.detach(), beta.detach()

    def _dsnet_bmsfed_accumulate_modal_proto(
            self,
            sep_feature,
            target,
            visible,
            proto_sum,
            proto_count,
    ):
        """
        Accumulate modality-class prototypes.

        proto_sum:   None or [4,C,F] CPU
        proto_count: None or [4,C] CPU
        """
        if sep_feature is None:
            return proto_sum, proto_count

        if proto_sum is None:
            Fdim = sep_feature[0].shape[1]
            proto_sum = torch.zeros(4, self.num_cls, Fdim).cpu().float()
            proto_count = torch.zeros(4, self.num_cls).cpu().float()

        for m in range(4):
            if not bool(visible[m].item()):
                continue
            if sep_feature[m] is None or isinstance(sep_feature[m], int):
                continue

            p_m, c_m = self._dsnet_class_proto(
                sep_feature[m],
                target,
                min_voxels=20,
            )

            proto_sum[m] += p_m.detach().cpu() * c_m.detach().cpu().unsqueeze(-1)
            proto_count[m] += c_m.detach().cpu()

        return proto_sum, proto_count

    def train_dsnet_bmsfed_probe(
            self,
            rnd,
            net,
            writer,
            global_modal_proto=None,
    ):
        """
        BMSFed probe stage:
        - 不真正更新并返回模型
        - 只估计：
            multi-modal gradient vector
            uni-modal enhancement gradient vector
            local modal prototypes
            weak modality
            imbalance score
            beta
            modal_counter

        return:
            probe_info dict
        """
        logging.info(f"Client {self.id} | BMSFed probe")

        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True

        probe_batches = int(getattr(self.args, "bmsfed_probe_batches", 1))
        tau = float(getattr(self.args, "bmsfed_tau", 1.0))

        train_iter = iter(self.ldr_train)
        params = self._dsnet_shared_grad_params(net)

        modal_counter = torch.zeros(4).cpu().float()
        proto_sum = None
        proto_count = None

        multi_grad_list = []
        uni_grad_list = []
        weak_list = []
        imbalance_list = []
        beta_list = []

        for _ in range(probe_batches):
            try:
                data = next(train_iter)
            except StopIteration:
                train_iter = iter(self.ldr_train)
                data = next(train_iter)

            x, target, mask, name = data
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()

            # 默认 batch_size=1；如果 batch>1，逐样本处理
            for bs in range(x.size(0)):
                x_bs = x[bs:bs + 1]
                target_bs = target[bs:bs + 1]
                mask_bs = mask[bs:bs + 1]
                visible = mask_bs[0].bool()

                modal_counter += visible.detach().cpu().float()

                out_multi = self._dsnet_forward_base_loss(
                    net,
                    x_bs,
                    target_bs,
                    mask_bs,
                )

                scores = self._dsnet_bmsfed_modal_scores(
                    out_multi["sep_logits"],
                    target_bs,
                    visible,
                )

                weak_m, imbalance, beta = self._dsnet_bmsfed_choose_weak(scores, visible)

                # accumulate prototypes from multi forward
                proto_sum, proto_count = self._dsnet_bmsfed_accumulate_modal_proto(
                    out_multi["sep_feature"],
                    target_bs,
                    visible,
                    proto_sum,
                    proto_count,
                )

                # multi-modal gradient: base loss + beta * ME(weak)
                multi_loss = out_multi["loss"]
                if weak_m >= 0 and global_modal_proto is not None:
                    me_loss = self._dsnet_bmsfed_modal_enhancement_loss(
                        feat=out_multi["sep_feature"][weak_m],
                        target=target_bs,
                        global_modal_proto=global_modal_proto,
                        modal_id=weak_m,
                        tau=tau,
                    )
                    multi_loss = multi_loss + beta.to(multi_loss.device) * me_loss

                net.zero_grad(set_to_none=True)
                g_multi = self._flatten_grad_from_loss(multi_loss, params)
                if g_multi is not None:
                    multi_grad_list.append(g_multi.detach().cpu())

                # uni-modal enhancing gradient: only weak modality
                if weak_m >= 0 and bool(visible[weak_m].item()):
                    weak_mask = torch.zeros_like(mask_bs).bool()
                    weak_mask[0, weak_m] = True

                    out_uni = self._dsnet_forward_base_loss(
                        net,
                        x_bs,
                        target_bs,
                        weak_mask,
                    )

                    uni_loss = out_uni["loss"]
                    if global_modal_proto is not None:
                        me_uni = self._dsnet_bmsfed_modal_enhancement_loss(
                            feat=out_uni["sep_feature"][weak_m],
                            target=target_bs,
                            global_modal_proto=global_modal_proto,
                            modal_id=weak_m,
                            tau=tau,
                        )
                        uni_loss = uni_loss + beta.to(uni_loss.device) * me_uni

                    net.zero_grad(set_to_none=True)
                    g_uni = self._flatten_grad_from_loss(uni_loss, params)
                    if g_uni is not None:
                        uni_grad_list.append(g_uni.detach().cpu())

                weak_list.append(weak_m)
                imbalance_list.append(float(imbalance.detach().cpu().item()))
                beta_list.append(float(beta.detach().cpu().item()))

        if len(multi_grad_list) > 0:
            multi_grad = torch.stack(multi_grad_list, dim=0).mean(dim=0)
        else:
            multi_grad = None

        if len(uni_grad_list) > 0:
            uni_grad = torch.stack(uni_grad_list, dim=0).mean(dim=0)
        else:
            uni_grad = multi_grad

        if len(weak_list) > 0:
            valid_weak = [w for w in weak_list if w >= 0]
            if len(valid_weak) > 0:
                weak_m = max(set(valid_weak), key=valid_weak.count)
            else:
                weak_m = -1
        else:
            weak_m = -1

        imbalance_score = float(np.mean(imbalance_list)) if len(imbalance_list) > 0 else 1.0
        beta_score = float(np.mean(beta_list)) if len(beta_list) > 0 else 0.0

        local_modal_proto = None
        if proto_sum is not None:
            local_modal_proto = {
                "sum": proto_sum,
                "count": proto_count,
            }

        return {
            "client_id": self.id,
            "multi_grad": multi_grad,
            "uni_grad": uni_grad,
            "weak_m": weak_m,
            "imbalance": imbalance_score,
            "beta": beta_score,
            "modal_counter": modal_counter,
            "modal_proto": local_modal_proto,
            "num_samples": len(self.dataset),
        }

    def train_dsnet_bmsfed_selected(
            self,
            rnd,
            net,
            writer,
            train_mode="multi",
            selected_modal=-1,
            global_modal_proto=None,
    ):
        """
        BMSFed selected local training.

        train_mode:
            "multi": use original available modality mask
            "uni":   use only selected_modal

        return:
            state_dict, local_mod_progress, modal_counter, local_aux
        """
        logging.info(
            f"Client {self.id} | BMSFed selected train | mode={train_mode}, selected_modal={selected_modal}"
        )

        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True

        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)

        self.optimizer = torch.optim.AdamW(
            [{'params': net.parameters(),
              'lr': self.args.lr,
              'weight_decay': self.args.weight_decay}],
            betas=(0.9, 0.999),
            eps=1e-08,
            amsgrad=True,
        )

        tau = float(getattr(self.args, "bmsfed_tau", 1.0))

        iter_per_epoch = len(self.ldr_train)
        train_iter = iter(self.ldr_train)

        epoch_losses = torch.zeros(1).cpu().float()
        epoch_me_losses = torch.zeros(1).cpu().float()
        epoch_base_losses = torch.zeros(1).cpu().float()

        modal_counter = torch.zeros(4).cpu().float()
        selected_modal_counter = torch.zeros(4).cpu().float()

        proto_sum = None
        proto_count = None

        for i in range(iter_per_epoch):
            step_lr = lr_schedule(self.optimizer, rnd)
            writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd + 1))

            try:
                data = next(train_iter)
            except StopIteration:
                train_iter = iter(self.ldr_train)
                data = next(train_iter)

            x, target, mask, name = data
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()

            loss_all = torch.zeros(1, device=x.device).float()
            base_all = torch.zeros(1, device=x.device).float()
            me_all = torch.zeros(1, device=x.device).float()
            valid_sample_cnt = 0

            for bs in range(x.size(0)):
                x_bs = x[bs:bs + 1]
                target_bs = target[bs:bs + 1]
                mask_bs = mask[bs:bs + 1]

                effective_mode = train_mode

                if train_mode == "uni":
                    if selected_modal >= 0 and bool(mask_bs[0, selected_modal].item()):
                        train_mask = torch.zeros_like(mask_bs).bool()
                        train_mask[0, selected_modal] = True
                    else:
                        # 当前样本没有该 selected modality，退回 multi-modal 训练，避免空 backward
                        train_mask = mask_bs
                        effective_mode = "multi"
                else:
                    train_mask = mask_bs

                visible = train_mask[0].bool()
                modal_counter += visible.detach().cpu().float()

                out = self._dsnet_forward_base_loss(
                    net,
                    x_bs,
                    target_bs,
                    train_mask,
                )

                base_loss = out["loss"]

                # determine weak modality for enhancement
                if effective_mode == "uni":
                    weak_m = selected_modal
                    beta = torch.tensor(1.0, device=x.device)
                else:
                    scores = self._dsnet_bmsfed_modal_scores(
                        out["sep_logits"],
                        target_bs,
                        visible,
                    )
                    weak_m, imbalance, beta = self._dsnet_bmsfed_choose_weak(
                        scores,
                        visible,
                    )

                me_loss = torch.zeros(1, device=x.device).float()
                if weak_m >= 0 and global_modal_proto is not None:
                    if out["sep_feature"] is not None and not isinstance(out["sep_feature"][weak_m], int):
                        me_loss = self._dsnet_bmsfed_modal_enhancement_loss(
                            feat=out["sep_feature"][weak_m],
                            target=target_bs,
                            global_modal_proto=global_modal_proto,
                            modal_id=weak_m,
                            tau=tau,
                        )

                # Eq.(8)/(9) style:
                # multi: base multi-modal loss + beta * ME(weak)
                # uni:   base uni-modal loss + beta * ME(selected)
                sample_loss = base_loss + beta.to(x.device) * me_loss

                loss_all += sample_loss
                base_all += base_loss.detach()
                me_all += me_loss.detach()
                valid_sample_cnt += 1

                # prototype upload from selected training
                proto_sum, proto_count = self._dsnet_bmsfed_accumulate_modal_proto(
                    out["sep_feature"],
                    target_bs,
                    visible,
                    proto_sum,
                    proto_count,
                )

                if effective_mode == "uni":
                    selected_modal_counter[selected_modal] += 1.0
                else:
                    selected_modal_counter += visible.detach().cpu().float()

            if valid_sample_cnt > 0 and loss_all.requires_grad:
                self.optimizer.zero_grad()
                loss_all.backward()
                self.optimizer.step()

                epoch_losses += (loss_all / max(iter_per_epoch, 1)).detach().cpu()
                epoch_base_losses += (base_all / max(iter_per_epoch, 1)).detach().cpu()
                epoch_me_losses += (me_all / max(iter_per_epoch, 1)).detach().cpu()
            else:
                # 当前 batch 没有包含 selected_modal 的样本，跳过这个 iteration
                continue

        writer.add_scalar(
            f"DSNet/Client{self.id}/BMSFed/loss",
            epoch_losses.item(),
            global_step=(rnd + 1),
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/BMSFed/base_loss",
            epoch_base_losses.item(),
            global_step=(rnd + 1),
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/BMSFed/me_loss",
            epoch_me_losses.item(),
            global_step=(rnd + 1),
        )

        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": selected_modal_counter,
            "train_mode": train_mode,
            "selected_modal": selected_modal,
        }

        if proto_sum is not None:
            local_aux["modal_proto"] = {
                "sum": proto_sum,
                "count": proto_count,
            }

        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]

        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_geo_local_compare(
            self,
            rnd,
            net,
            writer,
            global_geo=None,
    ):
        """
        用于对比：
            OGM / AGM / MGDA / PCGrad / CAGrad / NashMTL / FairGrad

        统一损失：
            fuse_loss + sep_loss + prm_loss + geo_loss

        OGM / AGM：
            正常 backward 后，对模态特异参数做梯度调制。

        MTL methods：
            将不同模态组合样本视为不同 task，
            对 shared params 做梯度校正；
            非 shared params 用 mean loss 的普通梯度。
        """
        logging.info(
            f"Client {self.id} | DSNet Geo Local Compare | method={getattr(self.args, 'geo_local_method', 'ogm')}"
        )

        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True

        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)

        self.optimizer = torch.optim.AdamW(
            [{
                'params': net.parameters(),
                'lr': self.args.lr,
                'weight_decay': self.args.weight_decay
            }],
            betas=(0.9, 0.999),
            eps=1e-08,
            amsgrad=True,
        )

        method = getattr(self.args, "geo_local_method", "ogm").lower()

        iter_per_epoch = len(self.ldr_train)
        train_iter = iter(self.ldr_train)

        modal_counter = torch.zeros(4).cpu().float()

        epoch_loss = torch.zeros(1).cpu().float()
        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_geo = torch.zeros(1).cpu().float()

        # ============================================================
        # A. OGM / AGM: normal one-batch training + modal grad modulation
        # ============================================================
        if method in ["ogm", "agm", "mmpareto"]:

            for it in range(iter_per_epoch):
                step_lr = lr_schedule(self.optimizer, rnd)
                writer.add_scalar(
                    f'lr_{self.id}',
                    step_lr,
                    global_step=(rnd + 1)
                )

                try:
                    data = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)

                x, target, mask, name = data

                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True).bool()

                total_loss = torch.zeros(1, device=x.device).float()
                total_fuse = torch.zeros(1, device=x.device).float()
                total_sep = torch.zeros(1, device=x.device).float()
                total_prm = torch.zeros(1, device=x.device).float()
                total_geo = torch.zeros(1, device=x.device).float()

                # batch size 通常为 1，这里仍保留逐样本兼容
                last_coeffs = torch.ones(4, device=x.device)
                # MMPareto uses:
                #   L_m = fuse_loss + prm_loss + geo_loss
                #   L_u^k = sep_loss_m[k]
                total_multi_loss = torch.zeros(1, device=x.device).float()
                total_sep_loss_m_list = [
                    torch.zeros(1, device=x.device).float()
                    for _ in range(4)
                ]
                visible_modal_count = torch.zeros(4, device=x.device).float()

                for bs in range(x.size(0)):
                    x_bs = x[bs:bs + 1]
                    target_bs = target[bs:bs + 1]
                    mask_bs = mask[bs:bs + 1]

                    modal_counter += mask_bs[0].detach().cpu().float()

                    loss_bs, info = self._dsnet_geo_base_loss_for_sample(
                        net=net,
                        x_bs=x_bs,
                        target_bs=target_bs,
                        mask_bs=mask_bs,
                        global_geo=global_geo,
                    )

                    total_loss += loss_bs
                    total_fuse += info["fuse_loss"].detach()
                    total_sep += info["sep_loss"].detach()
                    total_prm += info["prm_loss"].detach()
                    total_geo += info["geo_loss"].detach()

                    if method == "ogm":
                        last_coeffs = self._dsnet_ogm_coeffs(
                            sep_preds=info["sep_preds"],
                            target_bs=target_bs,
                            mask_bs=mask_bs,
                        )
                    elif method == "agm":
                        last_coeffs = self._dsnet_agm_coeffs(
                            net=net,
                            x_bs=x_bs,
                            target_bs=target_bs,
                            mask_bs=mask_bs,
                            rnd=rnd,
                        )
                    if method == "mmpareto":
                        total_multi_loss = total_multi_loss + info["multi_loss"]

                        for m in range(4):
                            if bool(info["visible"][m].item()):
                                total_sep_loss_m_list[m] = (
                                        total_sep_loss_m_list[m] + info["sep_loss_m_list"][m]
                                )
                                visible_modal_count[m] += 1.0

                self.optimizer.zero_grad()

                if method in ["ogm", "agm"]:
                    total_loss.backward()

                    self._dsnet_apply_modal_grad_coeffs(
                        net=net,
                        coeffs=last_coeffs,
                    )

                    self.optimizer.step()

                elif method == "mmpareto":
                    gamma = float(getattr(self.args, "mmpareto_gamma", 1.1))

                    modal_override_grads = []
                    modal_stats = {}

                    # 先对每个模态专属参数组计算 MMPareto 梯度
                    for m in range(4):
                        if visible_modal_count[m].item() <= 0:
                            continue

                        params_m = self._dsnet_modality_grad_params(
                            net=net,
                            modal_id=m,
                        )

                        if len(params_m) == 0:
                            continue

                        # g_m: multimodal objective gradient
                        g_m = self._flatten_grad_from_loss(
                            total_multi_loss,
                            params_m,
                        )

                        # g_u: unimodal objective gradient for modality m
                        g_u = self._flatten_grad_from_loss(
                            total_sep_loss_m_list[m],
                            params_m,
                        )

                        h_mmp, stats = self._dsnet_mmpareto_merge_pair(
                            g_m=g_m,
                            g_u=g_u,
                            gamma=gamma,
                        )

                        if h_mmp is not None:
                            modal_override_grads.append((params_m, h_mmp, m))
                            modal_stats[m] = stats

                    # theta_other: 按论文，不做梯度集成，正常用总 loss 更新
                    total_loss.backward()

                    # theta_k: 用 MMPareto 梯度覆盖模态专属参数梯度
                    for params_m, h_mmp, m in modal_override_grads:
                        self._assign_flat_grad_to_params(
                            params=params_m,
                            flat_grad=h_mmp,
                        )

                    self.optimizer.step()

                    # logging
                    for m, stats in modal_stats.items():
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/GeoCompare/mmpareto/modal{m}_cos",
                            stats["cos"],
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/GeoCompare/mmpareto/modal{m}_alpha_m",
                            stats["alpha_m"],
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/GeoCompare/mmpareto/modal{m}_alpha_u",
                            stats["alpha_u"],
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/GeoCompare/mmpareto/modal{m}_norm_m",
                            stats["norm_m"],
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/GeoCompare/mmpareto/modal{m}_norm_u",
                            stats["norm_u"],
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/GeoCompare/mmpareto/modal{m}_norm_h",
                            stats["norm_h"],
                            global_step=rnd + 1,
                        )

                epoch_loss += (total_loss / max(iter_per_epoch, 1)).detach().cpu()
                epoch_fuse += (total_fuse / max(iter_per_epoch, 1)).detach().cpu()
                epoch_sep += (total_sep / max(iter_per_epoch, 1)).detach().cpu()
                epoch_prm += (total_prm / max(iter_per_epoch, 1)).detach().cpu()
                epoch_geo += (total_geo / max(iter_per_epoch, 1)).detach().cpu()

                if method in ["ogm", "agm"]:
                    logging.info(
                        f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_epoch} "
                        f"method={method} loss={total_loss.item():.4f} "
                        f"geo={total_geo.item():.4f} coeffs={last_coeffs.detach().cpu().numpy()}"
                    )

                elif method == "mmpareto":
                    stat_msg = []
                    for m, s in modal_stats.items():
                        stat_msg.append(
                            f"m{m}:cos={s['cos']:.3f},am={s['alpha_m']:.3f},au={s['alpha_u']:.3f}"
                        )

                    logging.info(
                        f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_epoch} "
                        f"method=mmpareto loss={total_loss.item():.4f} "
                        f"geo={total_geo.item():.4f} "
                        + " | ".join(stat_msg)
                    )
        # ============================================================
        # A2. PASSION + Geo:
        #     pixel-wise SD + semantic-wise SD + preference regularization
        # ============================================================
        elif method == "passion":
            self._dsnet_init_passion_state(
                iter_per_epoch=iter_per_epoch
            )

            epoch_kl = torch.zeros(1).cpu().float()
            epoch_proto = torch.zeros(1).cpu().float()
            epoch_dist_m = torch.zeros(4).cpu().float()
            epoch_rp_m = torch.zeros(4).cpu().float()
            epoch_beta_m = torch.zeros(4).cpu().float()

            for it in range(iter_per_epoch):
                step_lr = lr_schedule(self.optimizer, rnd)

                writer.add_scalar(
                    f'lr_{self.id}',
                    step_lr,
                    global_step=(rnd + 1)
                )

                try:
                    data = next(train_iter)
                except StopIteration:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)

                x, target, mask, name = data

                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True).bool()

                total_loss = torch.zeros(1, device=x.device).float()
                total_fuse = torch.zeros(1, device=x.device).float()
                total_sep = torch.zeros(1, device=x.device).float()
                total_prm = torch.zeros(1, device=x.device).float()
                total_geo = torch.zeros(1, device=x.device).float()
                total_kl = torch.zeros(1, device=x.device).float()
                total_proto = torch.zeros(1, device=x.device).float()

                batch_dist_m = torch.zeros(4, device=x.device).float()
                batch_rp_m = torch.zeros(4, device=x.device).float()

                for bs in range(x.size(0)):
                    x_bs = x[bs:bs + 1]
                    target_bs = target[bs:bs + 1]
                    mask_bs = mask[bs:bs + 1]

                    modal_counter += mask_bs[0].detach().cpu().float()

                    loss_bs, info = self._dsnet_passion_geo_loss_for_sample(
                        net=net,
                        x_bs=x_bs,
                        target_bs=target_bs,
                        mask_bs=mask_bs,
                        global_geo=global_geo,
                        rnd=rnd,
                    )

                    total_loss += loss_bs

                    total_fuse += info["fuse_loss"]
                    total_sep += info["sep_loss"]
                    total_prm += info["prm_loss"]
                    total_geo += info["geo_loss"]
                    total_kl += info["kl_loss"]
                    total_proto += info["proto_loss"]

                    batch_dist_m += info["dist_m"]
                    batch_rp_m += info["rp_iter"]

                    # Original PASSION accumulates dist_m / modal_num under IDT
                    epoch_dist_m += (
                            info["dist_m"].detach().cpu()
                            / self.passion_modal_num.detach().cpu().clamp_min(1.0)
                    )

                self.optimizer.zero_grad()
                total_loss.backward()
                self.optimizer.step()

                epoch_loss += (total_loss / max(iter_per_epoch, 1)).detach().cpu()
                epoch_fuse += (total_fuse / max(iter_per_epoch, 1)).detach().cpu()
                epoch_sep += (total_sep / max(iter_per_epoch, 1)).detach().cpu()
                epoch_prm += (total_prm / max(iter_per_epoch, 1)).detach().cpu()
                epoch_geo += (total_geo / max(iter_per_epoch, 1)).detach().cpu()

                epoch_kl += (total_kl / max(iter_per_epoch, 1)).detach().cpu()
                epoch_proto += (total_proto / max(iter_per_epoch, 1)).detach().cpu()
                epoch_rp_m += (batch_rp_m.detach().cpu() / max(iter_per_epoch, 1))

                logging.info(
                    f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_epoch} "
                    f"method=passion loss={total_loss.item():.4f}, "
                    f"fuse={total_fuse.item():.4f}, sep={total_sep.item():.4f}, "
                    f"prm={total_prm.item():.4f}, geo={total_geo.item():.4f}, "
                    f"kl={total_kl.item():.4f}, proto={total_proto.item():.4f}, "
                    f"dist={batch_dist_m.detach().cpu().numpy()}, "
                    f"beta={self.passion_imb_beta.detach().cpu().numpy()}"
                )

            # --------------------------------------------------------
            # End-of-round beta update, following original PASSION code
            # --------------------------------------------------------
            epoch_dist_avg = epoch_dist_m.sum() / 4.0

            if epoch_dist_avg.item() > 1e-8:
                rp_epoch = (
                                   epoch_dist_avg - epoch_dist_m
                           ) / epoch_dist_avg.clamp_min(1e-8)
            else:
                rp_epoch = torch.zeros_like(epoch_dist_m)

            start_epoch = int(getattr(self.args, "region_fusion_start_epoch", 0))

            if rnd < start_epoch:
                self.passion_imb_beta = self.passion_imb_beta.cuda()

            else:
                if rnd % 100 == 0 and rnd > 0:
                    self.passion_eta = self.passion_eta * 1.5

                beta_cpu = self.passion_imb_beta.detach().cpu()
                beta_cpu = beta_cpu - self.passion_eta * rp_epoch

                beta_cpu = torch.clamp(
                    beta_cpu,
                    min=0.1,
                    max=4.0,
                )

                beta_cpu = 2.0 * beta_cpu / (
                    torch.sum(beta_cpu ** 2).sqrt().clamp_min(1e-8)
                )

                self.passion_imb_beta = beta_cpu.cuda()

            epoch_beta_m = self.passion_imb_beta.detach().cpu()

            logging.info(
                f"Client {self.id} | PASSION rp_epoch="
                f"[{rp_epoch[0].item():.4f},{rp_epoch[1].item():.4f},"
                f"{rp_epoch[2].item():.4f},{rp_epoch[3].item():.4f}]"
            )

            logging.info(
                f"Client {self.id} | PASSION imb_beta="
                f"[{epoch_beta_m[0].item():.4f},{epoch_beta_m[1].item():.4f},"
                f"{epoch_beta_m[2].item():.4f},{epoch_beta_m[3].item():.4f}]"
            )

            for m in range(4):
                writer.add_scalar(
                    f"DSNet/Client{self.id}/GeoCompare/passion/beta_m{m}",
                    epoch_beta_m[m].item(),
                    global_step=rnd + 1,
                )

                writer.add_scalar(
                    f"DSNet/Client{self.id}/GeoCompare/passion/rp_epoch_m{m}",
                    rp_epoch[m].item(),
                    global_step=rnd + 1,
                )

                writer.add_scalar(
                    f"DSNet/Client{self.id}/GeoCompare/passion/dist_m{m}",
                    epoch_dist_m[m].item(),
                    global_step=rnd + 1,
                )

            writer.add_scalar(
                f"DSNet/Client{self.id}/GeoCompare/passion/kl_loss",
                epoch_kl.item(),
                global_step=rnd + 1,
            )

            writer.add_scalar(
                f"DSNet/Client{self.id}/GeoCompare/passion/proto_loss",
                epoch_proto.item(),
                global_step=rnd + 1,
            )

        # ============================================================
        # B. MTL gradient methods: group samples by modality-combination task
        # ============================================================
        elif method in ["mgda", "pcgrad", "cagrad", "nashmtl", "fairgrad"]:

            task_per_step = int(getattr(self.args, "gc_task_per_step", 4))
            task_per_step = max(task_per_step, 1)

            num_steps = max(1, iter_per_epoch // task_per_step)

            shared_params = self._dsnet_shared_grad_params(net)

            for it in range(num_steps):
                step_lr = lr_schedule(self.optimizer, rnd)
                writer.add_scalar(
                    f'lr_{self.id}',
                    step_lr,
                    global_step=(rnd + 1)
                )

                task_loss_dict = {}
                stat_loss = torch.zeros(1).cuda().float()
                stat_fuse = torch.zeros(1).cuda().float()
                stat_sep = torch.zeros(1).cuda().float()
                stat_prm = torch.zeros(1).cuda().float()
                stat_geo = torch.zeros(1).cuda().float()

                for _ in range(task_per_step):
                    try:
                        data = next(train_iter)
                    except StopIteration:
                        train_iter = iter(self.ldr_train)
                        data = next(train_iter)

                    x, target, mask, name = data

                    x = x.cuda(non_blocking=True)
                    target = target.cuda(non_blocking=True)
                    mask = mask.cuda(non_blocking=True).bool()

                    for bs in range(x.size(0)):
                        x_bs = x[bs:bs + 1]
                        target_bs = target[bs:bs + 1]
                        mask_bs = mask[bs:bs + 1]

                        modal_counter += mask_bs[0].detach().cpu().float()

                        combo_id = self._dsnet_mask_to_combo_id(mask_bs)

                        loss_bs, info = self._dsnet_geo_base_loss_for_sample(
                            net=net,
                            x_bs=x_bs,
                            target_bs=target_bs,
                            mask_bs=mask_bs,
                            global_geo=global_geo,
                        )

                        if combo_id < 0:
                            continue

                        if combo_id not in task_loss_dict:
                            task_loss_dict[combo_id] = []

                        task_loss_dict[combo_id].append(loss_bs)

                        stat_loss += loss_bs.detach()
                        stat_fuse += info["fuse_loss"].detach()
                        stat_sep += info["sep_loss"].detach()
                        stat_prm += info["prm_loss"].detach()
                        stat_geo += info["geo_loss"].detach()

                if len(task_loss_dict) == 0:
                    continue

                task_losses = []

                for cid in sorted(task_loss_dict.keys()):
                    task_losses.append(
                        torch.stack(task_loss_dict[cid]).mean()
                    )

                # 只有一个 task 时，不做梯度校正，直接普通训练
                if len(task_losses) == 1:
                    mean_loss = task_losses[0]

                    self.optimizer.zero_grad()
                    mean_loss.backward()
                    self.optimizer.step()

                else:
                    task_grads = []

                    for tl in task_losses:
                        g = self._flatten_grad_from_loss(
                            tl,
                            shared_params,
                        )

                        if g is not None:
                            task_grads.append(g)

                    mean_loss = torch.stack(task_losses).mean()

                    if len(task_grads) <= 1:
                        self.optimizer.zero_grad()
                        mean_loss.backward()
                        self.optimizer.step()

                    else:
                        merged_grad = self._dsnet_combine_task_grads(
                            method=method,
                            task_grads=task_grads,
                            task_losses=task_losses,
                        )

                        self.optimizer.zero_grad()

                        # 非 shared params 用 mean loss 的普通梯度
                        mean_loss.backward()

                        # shared params 覆盖成梯度均衡后的方向
                        self._assign_flat_grad_to_params(
                            shared_params,
                            merged_grad,
                        )

                        self.optimizer.step()

                epoch_loss += (stat_loss / max(num_steps, 1)).detach().cpu()
                epoch_fuse += (stat_fuse / max(num_steps, 1)).detach().cpu()
                epoch_sep += (stat_sep / max(num_steps, 1)).detach().cpu()
                epoch_prm += (stat_prm / max(num_steps, 1)).detach().cpu()
                epoch_geo += (stat_geo / max(num_steps, 1)).detach().cpu()

                logging.info(
                    f"Client {self.id} Round {rnd + 1} Step {it + 1}/{num_steps} "
                    f"method={method} tasks={list(task_loss_dict.keys())} "
                    f"loss={float(stat_loss.item()):.4f} geo={float(stat_geo.item()):.4f}"
                )

        else:
            raise ValueError(f"Unknown geo_local_method: {method}")

        writer.add_scalar(
            f"DSNet/Client{self.id}/GeoCompare/{method}/loss",
            epoch_loss.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/GeoCompare/{method}/fuse_loss",
            epoch_fuse.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/GeoCompare/{method}/sep_loss",
            epoch_sep.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/GeoCompare/{method}/prm_loss",
            epoch_prm.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/GeoCompare/{method}/geo_loss",
            epoch_geo.item(),
            global_step=rnd + 1,
        )

        local_geo_stats = None

        if bool(getattr(self.args, "dsnet_geo_perturb", 0)):
            local_geo_stats = self._dsnet_collect_local_geo_stats(net)

        local_aux = {
            "geo_stats": local_geo_stats,
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
        }

        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]

        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_seqback_regionweight_sd_fedprox(
            self,
            rnd,
            net,
            writer,
    ):
        """
        FedProx + seqback + regionweight + sd for DSNet.

        Local objective:
            F_k(w) =
                fuse_loss + sep_loss + prm_loss + sd_loss

        FedProx objective:
            h_k(w; w_t) =
                F_k(w) + mu / 2 * ||w - w_t||^2
        """
        logging.info(
            f"Client {self.id} | DSNet seqback-regionweight-sd + FedProx"
        )
        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True
        if not bool(getattr(self.args, "sequence", 0)):
            raise RuntimeError(
                "This FedProx branch is designed for seqback. "
                "Please run with --sequence 1."
            )
        # regionweight 检查：不强行中断，避免你模型内部命名不同
        if not hasattr(net.module.dsnet, "region_fusion"):
            logging.warning(
                "Current DSNet does not expose region_fusion. "
                "Please confirm you are using the regionweight DSNet."
            )
        lr_schedule = LR_Scheduler(
            self.args.lr,
            self.args.num_epochs
        )
        self.optimizer = torch.optim.AdamW(
            [{
                'params': net.parameters(),
                'lr': self.args.lr,
                'weight_decay': self.args.weight_decay,
            }],
            betas=(0.9, 0.999),
            eps=1e-08,
            amsgrad=True,
        )
        # FedProx reference model w^t
        global_params = [
            p.detach().clone()
            for p in net.parameters()
        ]
        mu = float(getattr(self.args, "fedprox_mu", 0.01))
        meta_iters = [
            iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
            for i in range(15)
        ]
        sampler = MetaSampler(
            n_sources=15,
            strategy='fixed',
            groups=[
                [0, 1, 2, 3],
                [4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13],
                [14],
            ],
        )
        # 和你现有 seqback 分支保持一致
        iter_per_round = 219
        count = 0
        first_mask = None
        phi_tilde = [
            p.detach().clone().cpu()
            for p in net.parameters()
        ]
        epsilon = 0.1 + 0.9 * (rnd / max(float(self.args.num_epochs), 1.0))
        epoch_loss = torch.zeros(1).cpu().float()
        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_sd = torch.zeros(1).cpu().float()
        epoch_prox = torch.zeros(1).cpu().float()
        epoch_sep_m = torch.zeros(4).cpu().float()
        modal_counter = torch.zeros(4).cpu().float()
        for it in range(iter_per_round):
            count += 1
            step_lr = lr_schedule(
                self.optimizer,
                rnd,
            )
            writer.add_scalar(
                f'lr_{self.id}',
                step_lr,
                global_step=(rnd + 1),
            )
            meta_mask_value = next(sampler)
            while meta_iters[meta_mask_value] is None:
                meta_mask_value = next(sampler)
            if it == 0:
                first_mask = meta_mask_value
            try:
                data = next(meta_iters[meta_mask_value])
            except StopIteration:
                meta_iters[meta_mask_value] = iter(self.meta_loader[meta_mask_value])
                data = next(meta_iters[meta_mask_value])
            # seqback 回退逻辑，沿用你原 train_dsnet 的思想
            if it != 0 and meta_mask_value == first_mask:
                with torch.no_grad():
                    for p, g in zip(net.parameters(), phi_tilde):
                        g_gpu = g.to(p.device, non_blocking=True)
                        p.data.copy_(
                            g_gpu + epsilon * (p - g_gpu)
                        )
                        g.copy_(p.detach().cpu())
            x, target, mask, name = data
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()
            net.module.is_training = True
            fuse_loss = torch.zeros(1).cuda().float()
            sep_loss_m = torch.zeros(4).cuda().float()
            prm_loss = torch.zeros(1).cuda().float()
            sd_loss = torch.zeros(1).cuda().float()
            for bs in range(x.size(0)):
                x_bs = x[bs:bs + 1]
                target_bs = target[bs:bs + 1]
                mask_bs = mask[bs:bs + 1]
                fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                    x_bs,
                    mask_bs,
                )
                visible = mask_bs[0].bool()
                modal_counter += visible.detach().cpu().float()
                # 1. fuse loss
                fuse_loss_sample = self._dsnet_seg_loss(
                    fuse_pred_bs,
                    target_bs,
                )
                fuse_loss += fuse_loss_sample
                # 2. sep loss
                for m, sep_pred in enumerate(sep_preds_bs):
                    if bool(visible[m].item()) and not isinstance(sep_pred, int):
                        sep_m = self._dsnet_seg_loss(
                            sep_pred,
                            target_bs,
                        )
                        sep_loss_m[m] += sep_m
                # 3. prm loss
                weight_prm = 1.0
                for prm_pred in prm_preds_bs:
                    weight_prm /= 2.0
                    prm_loss += weight_prm * self._dsnet_seg_loss(
                        prm_pred,
                        target_bs,
                    )
                # 4. simple self-distillation:
                #    teacher = fused prediction
                #    student = available uni-modal sep prediction
                teacher_prob = fuse_pred_bs.detach()
                eps = 1e-8
                sd_sum = torch.zeros(1, device=x_bs.device).float()
                sd_cnt = 0
                for m, sep_pred in enumerate(sep_preds_bs):
                    if bool(visible[m].item()) and not isinstance(sep_pred, int):
                        student_log_prob = torch.log(
                            sep_pred.clamp_min(eps)
                        )
                        sd_m = F.kl_div(
                            student_log_prob,
                            teacher_prob,
                            reduction='none',
                        ).sum(dim=1).mean()
                        sd_sum += sd_m
                        sd_cnt += 1
                if sd_cnt > 0:
                    sd_loss += sd_sum / sd_cnt
            sep_loss = sep_loss_m.sum()
            base_loss = (
                    fuse_loss
                    + sep_loss
                    + prm_loss
                    + sd_loss
            )
            prox_raw = self._fedprox_prox_loss(
                net=net,
                global_params=global_params,
            )
            prox_loss = 0.5 * mu * prox_raw
            loss = base_loss + prox_loss
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            epoch_loss += (loss / iter_per_round).detach().cpu()
            epoch_fuse += (fuse_loss / iter_per_round).detach().cpu()
            epoch_sep += (sep_loss / iter_per_round).detach().cpu()
            epoch_prm += (prm_loss / iter_per_round).detach().cpu()
            epoch_sd += (sd_loss / iter_per_round).detach().cpu()
            epoch_prox += (prox_loss / iter_per_round).detach().cpu()
            epoch_sep_m += (sep_loss_m / iter_per_round).detach().cpu()
            logging.info(
                f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_round} "
                f"FedProx loss={loss.item():.4f}, "
                f"base={base_loss.item():.4f}, "
                f"prox={prox_loss.item():.4f}, "
                f"fuse={fuse_loss.item():.4f}, "
                f"sep={sep_loss.item():.4f}, "
                f"prm={prm_loss.item():.4f}, "
                f"sd={sd_loss.item():.4f}, "
                f"sep_m=[{sep_loss_m[0].item():.4f},"
                f"{sep_loss_m[1].item():.4f},"
                f"{sep_loss_m[2].item():.4f},"
                f"{sep_loss_m[3].item():.4f}]"
            )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedProx/loss",
            epoch_loss.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedProx/fuse_loss",
            epoch_fuse.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedProx/sep_loss",
            epoch_sep.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedProx/prm_loss",
            epoch_prm.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedProx/sd_loss",
            epoch_sd.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedProx/prox_loss",
            epoch_prox.item(),
            global_step=rnd + 1,
        )

        for m in range(4):
            writer.add_scalar(
                f"DSNet/Client{self.id}/HeteroFL/FedProx/sep_m{m}",
                epoch_sep_m[m].item(),
                global_step=rnd + 1,
            )

        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
        }

        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]

        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_seqback_regionweight_sd_feddyn(
            self,
            rnd,
            net,
            writer,
            client_dyn_grad,
            feddyn_alpha,
    ):
        """
        FedDyn + seqback + regionweight + sd for DSNet.

        Local base objective:
            L_k(theta) =
                fuse_loss + sep_loss + prm_loss + sd_loss

        FedDyn local objective:
            L_k(theta)
            - <grad_k_old, theta>
            + alpha / 2 * ||theta - theta_server||^2
        """
        logging.info(
            f"Client {self.id} | DSNet seqback-regionweight-sd + FedDyn"
        )

        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True

        if not bool(getattr(self.args, "sequence", 0)):
            raise RuntimeError(
                "This FedDyn branch is designed for seqback. "
                "Please run with --sequence 1."
            )

        if not hasattr(net.module.dsnet, "region_fusion"):
            logging.warning(
                "Current DSNet does not expose region_fusion. "
                "Please confirm you are using the regionweight DSNet."
            )
        lr_schedule = LR_Scheduler(
            self.args.lr,
            self.args.num_epochs
        )

        self.optimizer = torch.optim.AdamW(
            [{
                'params': net.parameters(),
                'lr': self.args.lr,
                'weight_decay': 0.0,
            }],
            betas=(0.9, 0.999),
            eps=1e-08,
            amsgrad=True,
        )
        alpha = float(feddyn_alpha)

        # theta^{t-1}: server model at the beginning of this round
        global_state = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in net.state_dict().items()
        })

        old_client_dyn_grad = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in client_dyn_grad.items()
        })
        meta_iters = [
            iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
            for i in range(15)
        ]
        sampler = MetaSampler(
            n_sources=15,
            strategy='fixed',
            groups=[
                [0, 1, 2, 3],
                [4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13],
                [14],
            ],
        )
        # 和你现有 seqback 分支保持一致
        iter_per_round = 219
        count = 0
        first_mask = None
        phi_tilde = [
            p.detach().clone().cpu()
            for p in net.parameters()
        ]
        epsilon = 0.1 + 0.9 * (rnd / max(float(self.args.num_epochs), 1.0))
        epoch_loss = torch.zeros(1).cpu().float()
        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_sd = torch.zeros(1).cpu().float()
        epoch_dyn = torch.zeros(1).cpu().float()
        epoch_sep_m = torch.zeros(4).cpu().float()
        modal_counter = torch.zeros(4).cpu().float()
        for it in range(iter_per_round):
            count += 1
            step_lr = lr_schedule(
                self.optimizer,
                rnd,
            )
            writer.add_scalar(
                f'lr_{self.id}',
                step_lr,
                global_step=(rnd + 1),
            )
            meta_mask_value = next(sampler)
            while meta_iters[meta_mask_value] is None:
                meta_mask_value = next(sampler)
            if it == 0:
                first_mask = meta_mask_value
            try:
                data = next(meta_iters[meta_mask_value])
            except StopIteration:
                meta_iters[meta_mask_value] = iter(self.meta_loader[meta_mask_value])
                data = next(meta_iters[meta_mask_value])
            # seqback 回退逻辑，沿用你原 train_dsnet 的思想
            if it != 0 and meta_mask_value == first_mask:
                with torch.no_grad():
                    for p, g in zip(net.parameters(), phi_tilde):
                        g_gpu = g.to(p.device, non_blocking=True)
                        p.data.copy_(
                            g_gpu + epsilon * (p - g_gpu)
                        )
                        g.copy_(p.detach().cpu())
            x, target, mask, name = data
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()
            net.module.is_training = True
            fuse_loss = torch.zeros(1).cuda().float()
            sep_loss_m = torch.zeros(4).cuda().float()
            prm_loss = torch.zeros(1).cuda().float()
            sd_loss = torch.zeros(1).cuda().float()
            for bs in range(x.size(0)):
                x_bs = x[bs:bs + 1]
                target_bs = target[bs:bs + 1]
                mask_bs = mask[bs:bs + 1]
                fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                    x_bs,
                    mask_bs,
                )
                visible = mask_bs[0].bool()
                modal_counter += visible.detach().cpu().float()
                # 1. fuse loss
                fuse_loss_sample = self._dsnet_seg_loss(
                    fuse_pred_bs,
                    target_bs,
                )
                fuse_loss += fuse_loss_sample
                # 2. sep loss
                for m, sep_pred in enumerate(sep_preds_bs):
                    if bool(visible[m].item()) and not isinstance(sep_pred, int):
                        sep_m = self._dsnet_seg_loss(
                            sep_pred,
                            target_bs,
                        )
                        sep_loss_m[m] += sep_m
                # 3. prm loss
                weight_prm = 1.0
                for prm_pred in prm_preds_bs:
                    weight_prm /= 2.0
                    prm_loss += weight_prm * self._dsnet_seg_loss(
                        prm_pred,
                        target_bs,
                    )
                # 4. simple self-distillation:
                #    teacher = fused prediction
                #    student = available uni-modal sep prediction
                teacher_prob = fuse_pred_bs.detach()
                eps = 1e-8
                sd_sum = torch.zeros(1, device=x_bs.device).float()
                sd_cnt = 0
                for m, sep_pred in enumerate(sep_preds_bs):
                    if bool(visible[m].item()) and not isinstance(sep_pred, int):
                        student_log_prob = torch.log(
                            sep_pred.clamp_min(eps)
                        )
                        sd_m = F.kl_div(
                            student_log_prob,
                            teacher_prob,
                            reduction='none',
                        ).sum(dim=1).mean()
                        sd_sum += sd_m
                        sd_cnt += 1
                if sd_cnt > 0:
                    sd_loss += sd_sum / sd_cnt
            sep_loss = sep_loss_m.sum()
            base_loss = (
                    fuse_loss
                    + sep_loss
                    + prm_loss
                    + sd_loss
            )
            dyn_reg = self._feddyn_dynamic_regularizer(
                net=net,
                global_state=global_state,
                client_dyn_grad=old_client_dyn_grad,
                alpha=alpha,
            )
            loss = base_loss + dyn_reg
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            epoch_loss += (loss / iter_per_round).detach().cpu()
            epoch_fuse += (fuse_loss / iter_per_round).detach().cpu()
            epoch_sep += (sep_loss / iter_per_round).detach().cpu()
            epoch_prm += (prm_loss / iter_per_round).detach().cpu()
            epoch_sd += (sd_loss / iter_per_round).detach().cpu()
            epoch_dyn += (dyn_reg / iter_per_round).detach().cpu()
            epoch_sep_m += (sep_loss_m / iter_per_round).detach().cpu()
            logging.info(
                f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_round} "
                f"FedProx loss={loss.item():.4f}, "
                f"base={base_loss.item():.4f}, "
                f"dyn={dyn_reg.item():.4f}, "
                f"fuse={fuse_loss.item():.4f}, "
                f"sep={sep_loss.item():.4f}, "
                f"prm={prm_loss.item():.4f}, "
                f"sd={sd_loss.item():.4f}, "
                f"sep_m=[{sep_loss_m[0].item():.4f},"
                f"{sep_loss_m[1].item():.4f},"
                f"{sep_loss_m[2].item():.4f},"
                f"{sep_loss_m[3].item():.4f}]"
            )
        new_client_dyn_grad = self._feddyn_update_client_dyn_grad(
            net=net,
            global_state=global_state,
            client_dyn_grad=old_client_dyn_grad,
            alpha=alpha,
        )
        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
            "new_client_dyn_grad": new_client_dyn_grad,
        }
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDyn/loss",
            epoch_loss.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDyn/fuse_loss",
            epoch_fuse.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDyn/sep_loss",
            epoch_sep.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDyn/prm_loss",
            epoch_prm.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDyn/sd_loss",
            epoch_sd.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDyn/dyn_reg",
            epoch_dyn.item(),
            global_step=rnd + 1,
        )

        for m in range(4):
            writer.add_scalar(
                f"DSNet/Client{self.id}/HeteroFL/FedDyn/sep_m{m}",
                epoch_sep_m[m].item(),
                global_step=rnd + 1,
            )

        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]
        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_seqback_regionweight_sd_fedsam(
            self,
            rnd,
            net,
            writer,
    ):
        """
        FedSAM + seqback + regionweight + sd for DSNet.

        Local base objective:
            F_i(w) =
                fuse_loss + sep_loss + prm_loss + sd_loss

        FedSAM local optimizer:
            1. g = grad F_i(w)
            2. w_tilde = w + rho * g / ||g||
            3. g_tilde = grad F_i(w_tilde)
            4. w <- w - eta_l * g_tilde
        """
        logging.info(
            f"Client {self.id} | DSNet seqback-regionweight-sd + FedSAM"
        )
        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True
        if not bool(getattr(self.args, "sequence", 0)):
            raise RuntimeError(
                "This FedSAM branch is designed for seqback. "
                "Please run with --sequence 1."
            )
        if not hasattr(net.module.dsnet, "region_fusion"):
            logging.warning(
                "Current DSNet does not expose region_fusion. "
                "Please confirm you are using the regionweight DSNet."
            )
        lr_schedule = LR_Scheduler(
            self.args.lr,
            self.args.num_epochs,
        )
        # Strict FedSAM uses SGD-style local SAM update.
        # Do not use AdamW here, otherwise it becomes an adaptive SAM variant.
        self.optimizer = torch.optim.AdamW(
        [{
        'params': net.parameters(),
        'lr': self.args.lr,
        'weight_decay': self.args.weight_decay,
        }],
        betas=(0.9, 0.999),
        eps=1e-08,
        amsgrad=True,
        )
        rho = float(getattr(self.args, "fedsam_rho", 0.05))
        meta_iters = [
            iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
            for i in range(15)
        ]
        sampler = MetaSampler(
            n_sources=15,
            strategy='fixed',
            groups=[
                [0, 1, 2, 3],
                [4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13],
                [14],
            ],
        )
        iter_per_round = 219
        count = 0
        first_mask = None
        phi_tilde = [
            p.detach().clone().cpu()
            for p in net.parameters()
        ]
        epsilon = 0.1 + 0.9 * (
                rnd / max(float(self.args.num_epochs), 1.0)
        )
        epoch_loss = torch.zeros(1).cpu().float()
        epoch_pert_loss = torch.zeros(1).cpu().float()
        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_sd = torch.zeros(1).cpu().float()
        epoch_grad_norm = torch.zeros(1).cpu().float()
        epoch_sep_m = torch.zeros(4).cpu().float()
        modal_counter = torch.zeros(4).cpu().float()
        for it in range(iter_per_round):
            count += 1
            step_lr = lr_schedule(
                self.optimizer,
                rnd,
            )
            writer.add_scalar(
                f'lr_{self.id}',
                step_lr,
                global_step=(rnd + 1),
            )
            meta_mask_value = next(sampler)
            while meta_iters[meta_mask_value] is None:
                meta_mask_value = next(sampler)
            if it == 0:
                first_mask = meta_mask_value
            try:
                data = next(meta_iters[meta_mask_value])
            except StopIteration:
                meta_iters[meta_mask_value] = iter(
                    self.meta_loader[meta_mask_value]
                )
                data = next(meta_iters[meta_mask_value])
            # seqback rollback logic
            if it != 0 and meta_mask_value == first_mask:
                with torch.no_grad():
                    for p, g in zip(net.parameters(), phi_tilde):
                        g_gpu = g.to(p.device, non_blocking=True)
                        p.data.copy_(
                            g_gpu + epsilon * (p - g_gpu)
                        )
                        g.copy_(p.detach().cpu())
            x, target, mask, name = data
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()
            net.module.is_training = True
            # ============================================================
            # Step 1: compute g = grad F_i(w)
            # ============================================================
            self.optimizer.zero_grad()
            base_loss, base_info = self._dsnet_seqback_regionweight_sd_base_loss(
                net=net,
                x=x,
                target=target,
                mask=mask,
            )
            base_loss.backward()
            grad_norm = self._sam_grad_norm(net)
            # ============================================================
            # Step 2: w_tilde = w + rho * g / ||g||
            # ============================================================
            e_ws = self._sam_add_perturbation(
                net=net,
                rho=rho,
                grad_norm=grad_norm,
            )
            # ============================================================
            # Step 3: compute g_tilde = grad F_i(w_tilde)
            # ============================================================
            self.optimizer.zero_grad()
            pert_loss, pert_info = self._dsnet_seqback_regionweight_sd_base_loss(
                net=net,
                x=x,
                target=target,
                mask=mask,
            )
            pert_loss.backward()
            # ============================================================
            # Step 4: restore w
            # ============================================================
            self._sam_remove_perturbation(
                net=net,
                e_ws=e_ws,
            )
            # ============================================================
            # Step 5: w <- w - eta_l * g_tilde
            # ============================================================
            self.optimizer.step()
            modal_counter += base_info["modal_counter"]
            epoch_loss += (base_loss / iter_per_round).detach().cpu()
            epoch_pert_loss += (pert_loss / iter_per_round).detach().cpu()
            epoch_fuse += (base_info["fuse_loss"] / iter_per_round).detach().cpu()
            epoch_sep += (base_info["sep_loss"] / iter_per_round).detach().cpu()
            epoch_prm += (base_info["prm_loss"] / iter_per_round).detach().cpu()
            epoch_sd += (base_info["sd_loss"] / iter_per_round).detach().cpu()
            epoch_sep_m += (base_info["sep_loss_m"] / iter_per_round).detach().cpu()
            epoch_grad_norm += (grad_norm.detach().cpu() / iter_per_round)
            logging.info(
                f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_round} "
                f"FedSAM base={base_loss.item():.4f}, "
                f"pert={pert_loss.item():.4f}, "
                f"rho={rho:.4f}, "
                f"grad_norm={grad_norm.item():.4f}, "
                f"fuse={base_info['fuse_loss'].item():.4f}, "
                f"sep={base_info['sep_loss'].item():.4f}, "
                f"prm={base_info['prm_loss'].item():.4f}, "
                f"sd={base_info['sd_loss'].item():.4f}, "
                f"sep_m=[{base_info['sep_loss_m'][0].item():.4f},"
                f"{base_info['sep_loss_m'][1].item():.4f},"
                f"{base_info['sep_loss_m'][2].item():.4f},"
                f"{base_info['sep_loss_m'][3].item():.4f}]"
            )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/base_loss",
            epoch_loss.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/perturbed_loss",
            epoch_pert_loss.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/fuse_loss",
            epoch_fuse.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/sep_loss",
            epoch_sep.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/prm_loss",
            epoch_prm.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/sd_loss",
            epoch_sd.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/grad_norm",
            epoch_grad_norm.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedSAM/rho",
            rho,
            global_step=rnd + 1,
        )
        for m in range(4):
            writer.add_scalar(
                f"DSNet/Client{self.id}/HeteroFL/FedSAM/sep_m{m}",
                epoch_sep_m[m].item(),
                global_step=rnd + 1,
            )
        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
        }
        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]
        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_seqback_regionweight_sd_fedclam(
            self,
            rnd,
            net,
            writer,
            round_idx=None,
            global_geo=None,
    ):
        """
        FedCLAM + seqback + regionweight + sd for DSNet.

        Local objective:
            base = fuse_loss + sep_loss + prm_loss + sd_loss

        Full FedCLAM:
            base + lambda_FIM * FIM_loss

        Client outputs:
            init_val_loss
            trained_val_loss
            train_loss
            val_loss_ratio beta_i
            of_penalty tau_i
        """
        if round_idx is not None:
            self.fedclam_round_idx = int(round_idx)
        else:
            self.fedclam_round_idx = int(getattr(self, "epoch", 0))
        logging.info(
            f"Client {self.id} | DSNet seqback-regionweight-sd + FedCLAM"
        )

        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True

        if not bool(getattr(self.args, "sequence", 0)):
            raise RuntimeError(
                "This FedCLAM branch is designed for seqback. "
                "Please run with --sequence 1."
            )

        if not hasattr(net.module.dsnet, "region_fusion"):
            logging.warning(
                "Current DSNet does not expose region_fusion. "
                "Please confirm you are using the regionweight DSNet."
            )

        use_fim = bool(getattr(self.args, "fedclam_use_fim", 1))

        if bool(getattr(self.args, "fedclam_fim_rampup", 0)):
            fim_lambda = (
                    float(rnd)
                    / max(float(self.args.num_epochs), 1.0)
                    * 0.1
            )
        else:
            if rnd < int(getattr(self.args, "fedclam_fim_warmup", 0)):
                fim_lambda = 0.0
            else:
                fim_lambda = float(getattr(self.args, "fedclam_lambda_fim", 1e-2))

        if not use_fim:
            fim_lambda = 0.0

        add_geo_loss = bool(getattr(self.args, "fedclam_add_geo_loss", 0))
        geo_w = float(getattr(self.args, "fedclam_geo_w", 1.0))

        if add_geo_loss and global_geo is None:
            logging.info(
                f"Client {self.id} | FedCLAM+Geo is enabled, "
                f"but global_geo is None in round {rnd + 1}; geo_loss will be 0."
            )

        # Source-code logic:
        # compute validation loss before local training.
        init_val_loss = self._fedclam_eval_loss(
            net=net,
            use_fim=use_fim,
            fim_lambda=fim_lambda,
        )

        lr_schedule = LR_Scheduler(
            self.args.lr,
            self.args.num_epochs,
        )

        # FedCLAM paper uses Adam with weight decay 1e-4.
        self.optimizer = torch.optim.Adam(
            net.parameters(),
            lr=self.args.lr,
            weight_decay=self.args.weight_decay,
        )

        meta_iters = [
            iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
            for i in range(15)
        ]

        sampler = MetaSampler(
            n_sources=15,
            strategy='fixed',
            groups=[
                [0, 1, 2, 3],
                [4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13],
                [14],
            ],
        )

        iter_per_round = 219
        count = 0
        first_mask = None

        phi_tilde = [
            p.detach().clone().cpu()
            for p in net.parameters()
        ]

        epsilon = 0.1 + 0.9 * (
                rnd / max(float(self.args.num_epochs), 1.0)
        )

        epoch_loss = torch.zeros(1).cpu().float()
        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_sd = torch.zeros(1).cpu().float()
        epoch_fim = torch.zeros(1).cpu().float()
        epoch_sep_m = torch.zeros(4).cpu().float()
        epoch_geo = torch.zeros(1).cpu().float()

        modal_counter = torch.zeros(4).cpu().float()

        for it in range(iter_per_round):
            count += 1

            step_lr = lr_schedule(
                self.optimizer,
                rnd,
            )

            writer.add_scalar(
                f'lr_{self.id}',
                step_lr,
                global_step=(rnd + 1),
            )

            meta_mask_value = next(sampler)

            while meta_iters[meta_mask_value] is None:
                meta_mask_value = next(sampler)

            if it == 0:
                first_mask = meta_mask_value

            try:
                data = next(meta_iters[meta_mask_value])
            except StopIteration:
                meta_iters[meta_mask_value] = iter(
                    self.meta_loader[meta_mask_value]
                )
                data = next(meta_iters[meta_mask_value])

            # seqback rollback logic
            if it != 0 and meta_mask_value == first_mask:
                with torch.no_grad():
                    for p, g in zip(net.parameters(), phi_tilde):
                        g_gpu = g.to(p.device, non_blocking=True)
                        p.data.copy_(
                            g_gpu + epsilon * (p - g_gpu)
                        )
                        g.copy_(p.detach().cpu())

            x, target, mask, name = data

            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()

            net.module.is_training = True

            loss, info = self._dsnet_seqback_regionweight_sd_base_loss(
                net=net,
                x=x,
                target=target,
                mask=mask,
                use_fim=use_fim,
                fim_lambda=fim_lambda,
                global_geo=global_geo,
                add_geo_loss=add_geo_loss,
                geo_w=geo_w,
            )

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            modal_counter += info["modal_counter"]

            epoch_loss += (loss / iter_per_round).detach().cpu()
            epoch_fuse += (info["fuse_loss"] / iter_per_round).detach().cpu()
            epoch_sep += (info["sep_loss"] / iter_per_round).detach().cpu()
            epoch_prm += (info["prm_loss"] / iter_per_round).detach().cpu()
            epoch_sd += (info["sd_loss"] / iter_per_round).detach().cpu()
            epoch_fim += (info["fim_loss"] / iter_per_round).detach().cpu()
            epoch_sep_m += (info["sep_loss_m"] / iter_per_round).detach().cpu()
            epoch_geo += (info["geo_loss"] / iter_per_round).detach().cpu()

            logging.info(
                f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_round} "
                f"FedCLAM loss={loss.item():.4f}, "
                f"fuse={info['fuse_loss'].item():.4f}, "
                f"sep={info['sep_loss'].item():.4f}, "
                f"prm={info['prm_loss'].item():.4f}, "
                f"sd={info['sd_loss'].item():.4f}, "
                f"fim={info['fim_loss'].item():.4f}, "
                f"geo={info['geo_loss'].item():.4f}, "
                f"lambda_fim={fim_lambda:.6f}, "
                f"geo_w={geo_w:.4f}"
            )

        # Source-code logic:
        # compute validation loss after local training.
        trained_val_loss = self._fedclam_eval_loss(
            net=net,
            use_fim=use_fim,
            fim_lambda=fim_lambda,
            add_geo_loss=add_geo_loss,
            global_geo=global_geo,
            geo_w=geo_w,
        )

        train_loss = float(epoch_loss.item())

        beta = float(getattr(self.args, "fedclam_beta", 1.0))
        alpha = float(getattr(self.args, "fedclam_alpha", 1.0))

        val_loss_ratio = 1.0 / (
                1.0 + np.exp(
            -beta
            * (init_val_loss - trained_val_loss)
            / (trained_val_loss + 1e-6)
        )
        )

        of_penalty = 1.0 - np.min([
            np.power(
                train_loss / (trained_val_loss + 1e-6),
                alpha,
            ),
            1.0,
        ])

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/train_loss",
            train_loss,
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/init_val_loss",
            init_val_loss,
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/trained_val_loss",
            trained_val_loss,
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/val_loss_ratio",
            float(val_loss_ratio),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/of_penalty",
            float(of_penalty),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/fim_loss",
            epoch_fim.item(),
            global_step=rnd + 1,
        )

        for m in range(4):
            writer.add_scalar(
                f"DSNet/Client{self.id}/HeteroFL/FedCLAM/sep_m{m}",
                epoch_sep_m[m].item(),
                global_step=rnd + 1,
            )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedCLAM/geo_loss",
            epoch_geo.item(),
            global_step=rnd + 1,
        )

        local_geo_stats = None

        if add_geo_loss:
            logging.info(
                f"Client {self.id} | FedCLAM+Geo collects local geometry stats"
            )
            net = net.cuda()
            local_geo_stats = self._dsnet_collect_local_geo_stats(net)

        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
            "init_val_loss": float(init_val_loss),
            "trained_val_loss": float(trained_val_loss),
            "train_loss": float(train_loss),
            "val_loss_ratio": float(val_loss_ratio),
            "of_penalty": float(of_penalty),
            "fim_lambda": float(fim_lambda),

            # FedCLAM + Geo
            "geo_stats": local_geo_stats,
            "geo_loss": float(epoch_geo.item()),
            "fedclam_add_geo_loss": int(add_geo_loss),
            "fedclam_geo_w": float(geo_w),
        }

        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]

        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_seqback_regionweight_sd_scaffold(
            self,
            rnd,
            net,
            writer,
            server_control,
            client_control,
    ):
        """
        SCAFFOLD + seqback + regionweight + sd for DSNet.

        Local base objective:
            F_i(w) = fuse_loss + sep_loss + prm_loss + sd_loss

        SCAFFOLD local update:
            w <- w - eta_l * (grad F_i(w) - c_i + c)

        Client control update, Option II:
            c_i^+ = c_i - c + 1 / (K * eta_l) * (x - y_i)
        """
        logging.info(
            f"Client {self.id} | DSNet seqback-regionweight-sd + SCAFFOLD"
        )
        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True
        if not bool(getattr(self.args, "sequence", 0)):
            raise RuntimeError(
                "This SCAFFOLD branch is designed for seqback. "
                "Please run with --sequence 1."
            )
        lr_schedule = LR_Scheduler(
            self.args.lr,
            self.args.num_epochs
        )
        # Strict SCAFFOLD uses corrected stochastic gradient steps.
        # Do not use AdamW here, because Adam changes the update rule.
        self.optimizer = torch.optim.AdamW(
        [{
        'params': net.parameters(),
        'lr': self.args.lr,
        'weight_decay': self.args.weight_decay,
        }],
        betas=(0.9, 0.999),
        eps=1e-08,
        amsgrad=True,
        )
        # x in paper: server model at the beginning of this round
        global_state = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in net.state_dict().items()
        })
        old_client_control = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in client_control.items()
        })
        meta_iters = [
            iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
            for i in range(15)
        ]
        sampler = MetaSampler(
            n_sources=15,
            strategy='fixed',
            groups=[
                [0, 1, 2, 3],
                [4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13],
                [14],
            ],
        )
        iter_per_round = 219
        count = 0
        first_mask = None
        phi_tilde = [
            p.detach().clone().cpu()
            for p in net.parameters()
        ]
        epsilon = 0.1 + 0.9 * (
                rnd / max(float(self.args.num_epochs), 1.0)
        )
        epoch_loss = torch.zeros(1).cpu().float()
        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_sd = torch.zeros(1).cpu().float()
        epoch_sep_m = torch.zeros(4).cpu().float()
        epoch_corr_norm = torch.zeros(1).cpu().float()
        modal_counter = torch.zeros(4).cpu().float()
        last_step_lr = float(self.args.lr)
        actual_steps = 0
        for it in range(iter_per_round):
            count += 1
            step_lr = lr_schedule(
                self.optimizer,
                rnd,
            )
            last_step_lr = float(step_lr)
            writer.add_scalar(
                f'lr_{self.id}',
                step_lr,
                global_step=(rnd + 1),
            )
            meta_mask_value = next(sampler)
            while meta_iters[meta_mask_value] is None:
                meta_mask_value = next(sampler)
            if it == 0:
                first_mask = meta_mask_value
            try:
                data = next(meta_iters[meta_mask_value])
            except StopIteration:
                meta_iters[meta_mask_value] = iter(
                    self.meta_loader[meta_mask_value]
                )
                data = next(meta_iters[meta_mask_value])
            # seqback rollback logic
            if it != 0 and meta_mask_value == first_mask:
                with torch.no_grad():
                    for p, g in zip(net.parameters(), phi_tilde):
                        g_gpu = g.to(p.device, non_blocking=True)
                        p.data.copy_(
                            g_gpu + epsilon * (p - g_gpu)
                        )
                        g.copy_(p.detach().cpu())
            x, target, mask, name = data
            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()
            net.module.is_training = True
            fuse_loss = torch.zeros(1).cuda().float()
            sep_loss_m = torch.zeros(4).cuda().float()
            prm_loss = torch.zeros(1).cuda().float()
            sd_loss = torch.zeros(1).cuda().float()
            for bs in range(x.size(0)):
                x_bs = x[bs:bs + 1]
                target_bs = target[bs:bs + 1]
                mask_bs = mask[bs:bs + 1]
                fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                    x_bs,
                    mask_bs,
                )
                visible = mask_bs[0].bool()
                modal_counter += visible.detach().cpu().float()
                # 1. fuse loss
                fuse_loss_sample = self._dsnet_seg_loss(
                    fuse_pred_bs,
                    target_bs,
                )
                fuse_loss += fuse_loss_sample
                # 2. sep loss
                for m, sep_pred in enumerate(sep_preds_bs):
                    if bool(visible[m].item()) and not isinstance(sep_pred, int):
                        sep_m = self._dsnet_seg_loss(
                            sep_pred,
                            target_bs,
                        )
                        sep_loss_m[m] += sep_m
                # 3. prm loss
                weight_prm = 1.0
                for prm_pred in prm_preds_bs:
                    weight_prm /= 2.0
                    prm_loss += weight_prm * self._dsnet_seg_loss(
                        prm_pred,
                        target_bs,
                    )
                # 4. self-distillation:
                #    teacher = fused prediction
                #    student = available uni-modal sep predictions
                teacher_prob = fuse_pred_bs.detach()
                eps = 1e-8
                sd_sum = torch.zeros(1, device=x_bs.device).float()
                sd_cnt = 0
                for m, sep_pred in enumerate(sep_preds_bs):
                    if bool(visible[m].item()) and not isinstance(sep_pred, int):
                        student_log_prob = torch.log(
                            sep_pred.clamp_min(eps)
                        )
                        sd_m = F.kl_div(
                            student_log_prob,
                            teacher_prob,
                            reduction='none',
                        ).sum(dim=1).mean()
                        sd_sum += sd_m
                        sd_cnt += 1
                if sd_cnt > 0:
                    sd_loss += sd_sum / sd_cnt
            sep_loss = sep_loss_m.sum()
            loss = (
                    fuse_loss
                    + sep_loss
                    + prm_loss
                    + sd_loss
            )
            self.optimizer.zero_grad()
            loss.backward()
            # SCAFFOLD correction:
            # grad <- grad - c_i + c
            self._scaffold_correct_gradients(
                net=net,
                server_control=server_control,
                client_control=client_control,
            )
            # logging correction norm
            with torch.no_grad():
                corr_norm_sq = 0.0
                for name, p in net.named_parameters():
                    if name not in server_control:
                        continue
                    corr = (
                            server_control[name].to(p.device)
                            - client_control[name].to(p.device)
                    )
                    corr_norm_sq += float(corr.norm(p=2).item() ** 2)
                epoch_corr_norm += (
                        torch.tensor(corr_norm_sq ** 0.5)
                        / iter_per_round
                )
            self.optimizer.step()
            actual_steps += 1
            epoch_loss += (loss / iter_per_round).detach().cpu()
            epoch_fuse += (fuse_loss / iter_per_round).detach().cpu()
            epoch_sep += (sep_loss / iter_per_round).detach().cpu()
            epoch_prm += (prm_loss / iter_per_round).detach().cpu()
            epoch_sd += (sd_loss / iter_per_round).detach().cpu()
            epoch_sep_m += (sep_loss_m / iter_per_round).detach().cpu()
            logging.info(
                f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_round} "
                f"SCAFFOLD loss={loss.item():.4f}, "
                f"fuse={fuse_loss.item():.4f}, "
                f"sep={sep_loss.item():.4f}, "
                f"prm={prm_loss.item():.4f}, "
                f"sd={sd_loss.item():.4f}, "
                f"corr_norm={(corr_norm_sq ** 0.5):.4f}, "
                f"sep_m=[{sep_loss_m[0].item():.4f},"
                f"{sep_loss_m[1].item():.4f},"
                f"{sep_loss_m[2].item():.4f},"
                f"{sep_loss_m[3].item():.4f}]"
            )
        # ------------------------------------------------------------
        # Update client control variate using Option II:
        #     c_i^+ = c_i - c + 1/(K eta_l) * (x - y_i)
        # ------------------------------------------------------------
        K = max(actual_steps, 1)
        eta_l = max(float(last_step_lr), 1e-12)
        new_client_control = OrderedDict()
        delta_client_control = OrderedDict()
        local_state = net.state_dict()
        for name, p in net.named_parameters():
            if name not in client_control:
                continue
            x_name = global_state[name].detach().cpu()
            y_name = p.detach().cpu()
            ci_old = old_client_control[name].detach().cpu()
            c_server = server_control[name].detach().cpu()
            ci_new = (
                    ci_old
                    - c_server
                    + (x_name - y_name) / (K * eta_l)
            )
            new_client_control[name] = ci_new
            delta_client_control[name] = ci_new - ci_old
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/loss",
            epoch_loss.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/fuse_loss",
            epoch_fuse.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/sep_loss",
            epoch_sep.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/prm_loss",
            epoch_prm.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/sd_loss",
            epoch_sd.item(),
            global_step=rnd + 1,
        )
        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/correction_norm",
            epoch_corr_norm.item(),
            global_step=rnd + 1,
        )
        for m in range(4):
            writer.add_scalar(
                f"DSNet/Client{self.id}/HeteroFL/SCAFFOLD/sep_m{m}",
                epoch_sep_m[m].item(),
                global_step=rnd + 1,
            )
        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
            "new_client_control": new_client_control,
            "delta_client_control": delta_client_control,
            "actual_steps": actual_steps,
        }
        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]
        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet_seqback_regionweight_sd_feddc(
            self,
            rnd,
            net,
            writer,
            local_drift,
            local_update_last,
            global_update_last,
            feddc_alpha,
    ):
        """
        FedDC + seqback + regionweight + sd for DSNet.

        Local base objective:
            L_i(theta) =
                fuse_loss + sep_loss + prm_loss + sd_loss

        FedDC local objective:
            L_i(theta)
            + alpha / 2 * ||h_i + theta_i - w||^2
            + 1 / (eta K) * <theta_i, g_i - g>

        Upload:
            theta_i^+ + h_i^+
        """
        logging.info(
            f"Client {self.id} | DSNet seqback-regionweight-sd + FedDC"
        )

        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True

        if not bool(getattr(self.args, "sequence", 0)):
            raise RuntimeError(
                "This FedDC branch is designed for seqback. "
                "Please run with --sequence 1."
            )

        if not hasattr(net.module.dsnet, "region_fusion"):
            logging.warning(
                "Current DSNet does not expose region_fusion. "
                "Please confirm you are using the regionweight DSNet."
            )

        lr_schedule = LR_Scheduler(
            self.args.lr,
            self.args.num_epochs,
        )

        # FedDC paper updates local parameters using gradient descent.
        # Use SGD to keep the optimizer closest to the paper.
        self.optimizer = torch.optim.AdamW(
        [{
        'params': net.parameters(),
        'lr': self.args.lr,
        'weight_decay': self.args.weight_decay,
        }],
        betas=(0.9, 0.999),
        eps=1e-08,
        amsgrad=True,
        )

        alpha = float(feddc_alpha)

        # w: global model at the beginning of this round
        global_state = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in net.state_dict().items()
        })

        local_drift_old = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in local_drift.items()
        })

        local_update_last_old = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in local_update_last.items()
        })

        global_update_last_old = OrderedDict({
            k: v.detach().clone().cpu()
            for k, v in global_update_last.items()
        })

        meta_iters = [
            iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
            for i in range(15)
        ]

        sampler = MetaSampler(
            n_sources=15,
            strategy='fixed',
            groups=[
                [0, 1, 2, 3],
                [4, 5, 6, 7, 8, 9],
                [10, 11, 12, 13],
                [14],
            ],
        )

        iter_per_round = 219
        count = 0
        first_mask = None

        phi_tilde = [
            p.detach().clone().cpu()
            for p in net.parameters()
        ]

        epsilon = 0.1 + 0.9 * (
                rnd / max(float(self.args.num_epochs), 1.0)
        )

        epoch_loss = torch.zeros(1).cpu().float()
        epoch_base = torch.zeros(1).cpu().float()
        epoch_penalty = torch.zeros(1).cpu().float()
        epoch_corr = torch.zeros(1).cpu().float()

        epoch_fuse = torch.zeros(1).cpu().float()
        epoch_sep = torch.zeros(1).cpu().float()
        epoch_prm = torch.zeros(1).cpu().float()
        epoch_sd = torch.zeros(1).cpu().float()
        epoch_sep_m = torch.zeros(4).cpu().float()

        modal_counter = torch.zeros(4).cpu().float()

        for it in range(iter_per_round):
            count += 1

            step_lr = lr_schedule(
                self.optimizer,
                rnd,
            )

            writer.add_scalar(
                f'lr_{self.id}',
                step_lr,
                global_step=(rnd + 1),
            )

            meta_mask_value = next(sampler)

            while meta_iters[meta_mask_value] is None:
                meta_mask_value = next(sampler)

            if it == 0:
                first_mask = meta_mask_value

            try:
                data = next(meta_iters[meta_mask_value])
            except StopIteration:
                meta_iters[meta_mask_value] = iter(
                    self.meta_loader[meta_mask_value]
                )
                data = next(meta_iters[meta_mask_value])

            # seqback rollback logic
            if it != 0 and meta_mask_value == first_mask:
                with torch.no_grad():
                    for p, g in zip(net.parameters(), phi_tilde):
                        g_gpu = g.to(p.device, non_blocking=True)
                        p.data.copy_(
                            g_gpu + epsilon * (p - g_gpu)
                        )
                        g.copy_(p.detach().cpu())

            x, target, mask, name = data

            x = x.cuda(non_blocking=True)
            target = target.cuda(non_blocking=True)
            mask = mask.cuda(non_blocking=True).bool()

            net.module.is_training = True

            base_loss, base_info = self._dsnet_seqback_regionweight_sd_base_loss(
                net=net,
                x=x,
                target=target,
                mask=mask,
            )

            penalty_loss = self._feddc_penalty_loss(
                net=net,
                global_state=global_state,
                local_drift=local_drift_old,
                alpha=alpha,
            )

            grad_corr_loss = self._feddc_gradient_correction_loss(
                net=net,
                global_state=global_state,
                local_update_last=local_update_last_old,
                global_update_last=global_update_last_old,
                lr=step_lr,
                local_steps=iter_per_round,
            )

            loss = base_loss + penalty_loss + grad_corr_loss

            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

            modal_counter += base_info["modal_counter"]

            epoch_loss += (loss / iter_per_round).detach().cpu()
            epoch_base += (base_loss / iter_per_round).detach().cpu()
            epoch_penalty += (penalty_loss / iter_per_round).detach().cpu()
            epoch_corr += (grad_corr_loss / iter_per_round).detach().cpu()

            epoch_fuse += (base_info["fuse_loss"] / iter_per_round).detach().cpu()
            epoch_sep += (base_info["sep_loss"] / iter_per_round).detach().cpu()
            epoch_prm += (base_info["prm_loss"] / iter_per_round).detach().cpu()
            epoch_sd += (base_info["sd_loss"] / iter_per_round).detach().cpu()
            epoch_sep_m += (base_info["sep_loss_m"] / iter_per_round).detach().cpu()

            logging.info(
                f"Client {self.id} Round {rnd + 1} Iter {it + 1}/{iter_per_round} "
                f"FedDC loss={loss.item():.4f}, "
                f"base={base_loss.item():.4f}, "
                f"penalty={penalty_loss.item():.4f}, "
                f"corr={grad_corr_loss.item():.4f}, "
                f"fuse={base_info['fuse_loss'].item():.4f}, "
                f"sep={base_info['sep_loss'].item():.4f}, "
                f"prm={base_info['prm_loss'].item():.4f}, "
                f"sd={base_info['sd_loss'].item():.4f}, "
                f"sep_m=[{base_info['sep_loss_m'][0].item():.4f},"
                f"{base_info['sep_loss_m'][1].item():.4f},"
                f"{base_info['sep_loss_m'][2].item():.4f},"
                f"{base_info['sep_loss_m'][3].item():.4f}]"
            )

        # ------------------------------------------------------------
        # Update local drift and local update after local training
        # ------------------------------------------------------------
        new_local_drift, new_local_update = self._feddc_update_drift_and_update(
            net=net,
            global_state=global_state,
            local_drift=local_drift_old,
        )

        corrected_state = self._feddc_corrected_state_dict(
            net=net,
            new_drift=new_local_drift,
        )

        # logging drift/update norms
        drift_norm_sq = 0.0
        update_norm_sq = 0.0

        for key in new_local_drift.keys():
            drift_norm_sq += float(
                new_local_drift[key].float().norm(p=2).item() ** 2
            )
            update_norm_sq += float(
                new_local_update[key].float().norm(p=2).item() ** 2
            )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/loss",
            epoch_loss.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/base_loss",
            epoch_base.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/penalty_loss",
            epoch_penalty.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/grad_corr_loss",
            epoch_corr.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/fuse_loss",
            epoch_fuse.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/sep_loss",
            epoch_sep.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/prm_loss",
            epoch_prm.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/sd_loss",
            epoch_sd.item(),
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/drift_norm",
            drift_norm_sq ** 0.5,
            global_step=rnd + 1,
        )

        writer.add_scalar(
            f"DSNet/Client{self.id}/HeteroFL/FedDC/update_norm",
            update_norm_sq ** 0.5,
            global_step=rnd + 1,
        )

        for m in range(4):
            writer.add_scalar(
                f"DSNet/Client{self.id}/HeteroFL/FedDC/sep_m{m}",
                epoch_sep_m[m].item(),
                global_step=rnd + 1,
            )

        local_aux = {
            "modal_proto": None,
            "combo_proto": None,
            "selected_modal_counter": modal_counter,
            "new_local_drift": new_local_drift,
            "new_local_update": new_local_update,
            "corrected_state": corrected_state,
        }

        net = net.to("cpu")
        local_mod_progress = [0., 0., 0., 0.]

        # 返回的 state_dict 是未校正的本地模型，用于 update-cosine 观察；
        # FedDC 聚合时使用 local_aux["corrected_state"]。
        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train_dsnet(self,rnd,net,writer,global_geo=None,global_modal_proto=None,global_combo_proto=None,):
        logging.info(f'Client {self.id} | DSNet basic train')
        torch.set_grad_enabled(True)
        net.train()
        net.module.is_training = True
        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)
        train_params = [{
            'params': net.parameters(),
            'lr': self.args.lr,
            'weight_decay': self.args.weight_decay
        }]
        self.optimizer = torch.optim.AdamW(
            train_params,
            betas=(0.9, 0.999),
            eps=1e-08,
            amsgrad=True
        )
        count = 0
        iter_per_epoch = len(self.ldr_train)
        train_iter = iter(self.ldr_train)
        selected_modal_counter = torch.zeros(4).cpu().float()

        if self.args.sequence:
            local_modal_proto_sum = None
            local_modal_proto_count = None
            local_combo_proto_sum = None
            local_combo_proto_count = None
            meta_iters = [
                iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
                for i in range(15)
            ]
            sampler = MetaSampler(
                n_sources=15,
                strategy='fixed',
                groups=[[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11, 12, 13], [14]]
            )
            step_lr = lr_schedule(self.optimizer, rnd)
            writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd + 1))
            epoch_fuse_losses = torch.zeros(1).cpu().float()
            epoch_sep_losses = torch.zeros(1).cpu().float()
            epoch_prm_losses = torch.zeros(1).cpu().float()
            epoch_losses = torch.zeros(1).cpu().float()
            epoch_sep_m = torch.zeros(4).cpu().float()
            epoch_geo_perturb_loss = torch.zeros(1).cpu().float()
            # dsnet_visual
            observe = bool(getattr(self.args, "dsnet_observe", 1))
            obs_interval = int(getattr(self.args, "dsnet_obs_interval", 20))
            loo_interval = int(getattr(self.args, "dsnet_loo_interval", 50))
            feature_min_voxels = int(getattr(self.args, "dsnet_feature_min_voxels", 20))

            combo_count = torch.zeros(15).cpu().float()
            combo_fuse_loss_sum = torch.zeros(15).cpu().float()
            combo_sep_loss_sum = torch.zeros(15).cpu().float()
            combo_fuse_adv_sum = torch.zeros(15).cpu().float()

            modal_count = torch.zeros(4).cpu().float()
            modal_sep_loss_sum = torch.zeros(4).cpu().float()
            modal_fuse_sep_kl_sum = torch.zeros(4).cpu().float()
            modal_fuse_sep_agree_sum = torch.zeros(4).cpu().float()

            loo_delta_sum = torch.zeros(15, 4).cpu().float()
            loo_delta_count = torch.zeros(15, 4).cpu().float()

            feat_fuse_modal_cos_sum = torch.zeros(4).cpu().float()
            feat_modal_norm_sum = torch.zeros(4).cpu().float()
            feat_modal_var_sum = torch.zeros(4).cpu().float()
            feat_modal_count = torch.zeros(4).cpu().float()
            feat_cross_modal_cls_cos_sum = torch.zeros(1).cpu().float()
            feat_cross_modal_cls_cos_count = torch.zeros(1).cpu().float()

            # ============================================================
            # Region fusion alpha observation
            # alpha shape: [B, 4, num_cls, H, W, D]
            # ============================================================

            # 1) 每个组合下，每个模态的平均融合权重
            fusion_alpha_modal_sum = torch.zeros(15, 4).cpu().float()
            fusion_alpha_modal_count = torch.zeros(15, 4).cpu().float()

            # 2) 每个组合下，每个模态、每个类别通道的平均融合权重
            fusion_alpha_cls_sum = torch.zeros(15, 4, self.num_cls).cpu().float()
            fusion_alpha_cls_count = torch.zeros(15, 4, self.num_cls).cpu().float()

            # 3) 每个组合下，在 GT=c 的区域内，每个模态对类别 c 的平均融合权重
            # 这个比 2) 更有语义，因为它只看真实属于该类的区域
            fusion_alpha_gtcls_sum = torch.zeros(15, 4, self.num_cls).cpu().float()
            fusion_alpha_gtcls_count = torch.zeros(15, 4, self.num_cls).cpu().float()

            # 4) 融合权重熵：判断 gate 是接近平均融合，还是塌缩到某个模态
            fusion_alpha_entropy_sum = torch.zeros(15).cpu().float()
            fusion_alpha_entropy_count = torch.zeros(15).cpu().float()

            # 5) 最大权重：判断某组合是否长期被某个模态主导
            fusion_alpha_max_sum = torch.zeros(15).cpu().float()
            fusion_alpha_max_count = torch.zeros(15).cpu().float()

            grad_norm_sum = {
                "shared_encoder": 0.0,
                "shared_decoder": 0.0,
                "norm_flair": 0.0,
                "norm_t1ce": 0.0,
                "norm_t1": 0.0,
                "norm_t2": 0.0,
                "out_head": 0.0,
                "all": 0.0,
                "norm_balance_max_min": 0.0,
            }
            grad_norm_count = 0.0
            modal_counter = torch.zeros(4, dtype=torch.float)
            b = time.time()
            # 初始化：phi_tilde 保存在 CPU 上
            phi_tilde = [p.detach().clone().cpu() for p in net.parameters()]
            epsilon = 0.1 + 0.9 * (rnd / self.args.num_epochs)
            for epoch in range(77):
                count += 1
                step_lr = lr_schedule(self.optimizer, rnd)
                writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd + 1))
                meta_mask_value = next(sampler)
                while meta_iters[meta_mask_value] is None:
                    meta_mask_value = next(sampler)
                if epoch == 0:
                    first_mask = meta_mask_value
                try:
                    data = next(meta_iters[meta_mask_value])
                except:
                    meta_iters[meta_mask_value] = iter(self.meta_loader[meta_mask_value])
                    data = next(meta_iters[meta_mask_value])
                if epoch != 0 and meta_mask_value == first_mask:
                    with torch.no_grad():  # 禁用梯度
                        for p, g in zip(net.parameters(), phi_tilde):
                            # g 是 CPU 张量，需要移到 GPU
                            g_gpu = g.to(p.device, non_blocking=True)  # 异步传输
                            # 原地更新：p = g + epsilon * (p - g)
                            p.data.copy_(g_gpu + epsilon * (p - g_gpu))
                            # 更新 phi_tilde：把当前 p 拷贝回 CPU
                            g.copy_(p.detach().cpu())  # 原地更新 CPU 副本

                x, target, mask, name = data
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                net.module.is_training = True
                sep_loss_m = torch.zeros(4).cuda().float()
                prm_loss = torch.zeros(1).cuda().float()
                fuse_loss = torch.zeros(1).cuda().float()
                sd_loss = torch.zeros(1).cuda().float()
                fuse_loss_mono = torch.zeros(1).cuda().float()
                geo_perturb_loss = torch.zeros(1).cuda().float()

                γ = 1.0
                if self.args.mask_type == 'idt':
                    for bs in range(x.size(0)):
                        x_bs = x[bs:bs + 1]
                        mask_bs = mask[bs:bs + 1]
                        target_bs = target[bs:bs + 1]
                        fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                            x_bs, mask_bs
                        )
                        modal_counter += mask_bs.squeeze(0).long().cpu()
                        combo_id = self._dsnet_mask_to_combo_id(mask_bs)
                        visible = mask_bs[0].bool()

                        # Region fusion alpha from Ensemble
                        # DataParallel(Model) -> net.module.dsnet is Ensemble
                        fusion_alpha = getattr(net.module.dsnet, "last_fusion_alpha", None)
                        fuse_loss_sample = self._dsnet_seg_loss(fuse_pred_bs, target_bs)
                        fuse_loss += fuse_loss_sample

                        # server method
                        if bool(getattr(self.args, "dsnet_geo_perturb", 0)) and global_geo is not None:
                            geo_perturb_loss += self._dsnet_geo_perturb_loss(
                                net=net,
                                sep_feature_bs=sep_feature_bs,
                                fuse_logits=fuse_logits,
                                target_bs=target_bs,
                                mask_bs=mask_bs,
                                global_geo=global_geo,
                            )

                        sep_loss_sample_m = torch.zeros(4, device=x_bs.device)

                        for j, sep_pred in enumerate(sep_preds_bs):
                            if visible[j] and type(sep_pred) is not int:
                                sep_j = self._dsnet_seg_loss(sep_pred, target_bs)
                                sep_loss_m[j] += sep_j
                                sep_loss_sample_m[j] = sep_j

                        weight_prm = 1.0
                        for prm_pred in prm_preds_bs:
                            weight_prm /= 2.0
                            prm_loss += weight_prm * self._dsnet_seg_loss(prm_pred, target_bs)

                        # ===============================
                        # simple DSNet self-distillation
                        # teacher: fuse prediction
                        # student: visible single-modal predictions
                        # ===============================
                        teacher_prob = fuse_pred_bs.detach()
                        eps = 1e-8
                        sd_cnt = 0

                        for j, sep_pred in enumerate(sep_preds_bs):
                            if visible[j] and type(sep_pred) is not int:
                                student_log_prob = torch.log(sep_pred.clamp_min(eps))
                                sd_loss += F.kl_div(
                                    student_log_prob,
                                    teacher_prob,
                                    reduction='none'
                                ).sum(dim=1).mean()
                                sd_cnt += 1

                        if sd_cnt > 0:
                            sd_loss += sd_loss / sd_cnt

                        if observe and combo_id >= 0:
                            combo_count[combo_id] += 1.0
                            combo_fuse_loss_sum[combo_id] += fuse_loss_sample.detach().cpu()
                            visible_cpu = visible.detach().cpu()
                            modal_count += visible_cpu.float()

                            # ============================================================
                            # Fusion alpha observation + low-alpha compensation KD
                            # alpha: [B, M, C, H, W, D], B=1
                            # ============================================================
                            if fusion_alpha is not None:
                                alpha = fusion_alpha.detach()

                                if alpha.dim() == 6:
                                    # ------------------------------------------------------------
                                    # 1. 原来的 alpha 可视化统计
                                    # ------------------------------------------------------------
                                    alpha_mod_gpu = alpha.mean(dim=(0, 2, 3, 4, 5))  # [M], on GPU
                                    alpha_mod = alpha_mod_gpu.cpu()  # [M], for logging
                                    alpha_cls = alpha.mean(dim=(0, 3, 4, 5)).cpu()  # [M, C]
                                    visible_float = visible_cpu.float()

                                    # 2) combo-level modality-class mean alpha
                                    fusion_alpha_cls_sum[combo_id] += alpha_cls * visible_float[:, None]
                                    fusion_alpha_cls_count[combo_id] += visible_float[:, None]

                                    # 3) GT-class region alpha
                                    # 只统计 GT=c 的区域中，类别 c 通道的 alpha_m,c
                                    gt_label = torch.argmax(target_bs.detach(), dim=1)  # [1,H,W,D]

                                    for cls_id in range(self.num_cls):
                                        cls_mask = (gt_label[0] == cls_id)  # [H,W,D]
                                        if cls_mask.sum().item() <= 0:
                                            continue

                                        # alpha[0, :, cls_id]: [M,H,W,D]
                                        # 在 GT=cls_id 的区域上平均，得到 [M]
                                        alpha_gt_cls = alpha[0, :, cls_id][:, cls_mask].mean(dim=1).cpu()

                                        fusion_alpha_gtcls_sum[combo_id, :, cls_id] += alpha_gt_cls * visible_float
                                        fusion_alpha_gtcls_count[combo_id, :, cls_id] += visible_float

                                    # 4) alpha entropy
                                    # 在模态维度计算熵，反映 gate 是否接近均匀融合
                                    # alpha: [B,M,C,H,W,D]
                                    alpha_eps = alpha.clamp_min(1e-8)
                                    entropy = -(alpha_eps * alpha_eps.log()).sum(dim=1)  # [B,C,H,W,D]

                                    num_visible = visible.float().sum().clamp_min(1.0)

                                    if num_visible.item() > 1:
                                        entropy_norm = entropy.mean() / torch.log(num_visible)
                                    else:
                                        entropy_norm = alpha.new_tensor(0.0)

                                    fusion_alpha_entropy_sum[combo_id] += entropy_norm.detach().cpu()
                                    fusion_alpha_entropy_count[combo_id] += 1.0

                                    # 5) max alpha
                                    # 越大说明越偏向某一个模态
                                    max_alpha = alpha.max(dim=1).values.mean()
                                    fusion_alpha_max_sum[combo_id] += max_alpha.detach().cpu()
                                    fusion_alpha_max_count[combo_id] += 1.0
                            valid_sep_losses = []
                            for m in range(4):
                                if bool(visible[m].item()):
                                    modal_sep_loss_sum[m] += sep_loss_sample_m[m].detach().cpu()
                                    valid_sep_losses.append(sep_loss_sample_m[m].detach())
                                    # fuse 与 sep 的分布距离：判断融合是否在复制某个模态
                                    kl_m = self._dsnet_sym_kl(fuse_pred_bs, sep_preds_bs[m])
                                    agree_m = self._dsnet_agreement(fuse_pred_bs, sep_preds_bs[m])
                                    modal_fuse_sep_kl_sum[m] += kl_m.detach().cpu()
                                    modal_fuse_sep_agree_sum[m] += agree_m.detach().cpu()

                            if len(valid_sep_losses) > 0:
                                best_sep = torch.stack(valid_sep_losses).min()
                                avg_sep = torch.stack(valid_sep_losses).mean()
                                combo_sep_loss_sum[combo_id] += avg_sep.detach().cpu()
                                combo_fuse_adv_sum[combo_id] += (best_sep - fuse_loss_sample.detach()).cpu()

                            # # feature 层面观测：不要每轮都算，避免拖慢
                            # if (count % obs_interval) == 0:
                            feat_stats = self._dsnet_feature_stats(
                                sep_feature_bs,
                                multi_feature_bs,
                                target_bs,
                                mask_bs,
                                min_voxels=feature_min_voxels,
                            )

                            for m in range(4):
                                if bool(visible[m].item()):
                                    feat_fuse_modal_cos_sum[m] += feat_stats["fuse_modal_cos"][m].detach().cpu()
                                    feat_modal_norm_sum[m] += feat_stats["modal_fg_norm"][m].detach().cpu()
                                    feat_modal_var_sum[m] += feat_stats["modal_fg_var"][m].detach().cpu()
                                    feat_modal_count[m] += 1.0

                            feat_cross_modal_cls_cos_sum += feat_stats[
                                "cross_modal_same_class_cos_sum"].detach().cpu()
                            feat_cross_modal_cls_cos_count += feat_stats[
                                "cross_modal_same_class_cos_count"].detach().cpu()

                            # # leave-one-out contribution-guided SD / mono
                            # # delta = drop_loss - full_loss
                            # # delta > 0: 去掉该模态后变差，说明该模态有正贡献 -> 蒸馏该单模态
                            # # delta <= 0: 去掉该模态后不变差，说明该模态无贡献/负贡献 -> mono margin
                            # if int(visible.sum().item()) > 1:
                            #     mono_margin_sum = torch.zeros(1, device=x_bs.device).float()
                            #     mono_margin_count = 0
                            #     sd_loss_pos = torch.zeros(1, device=x_bs.device).float()
                            #     sd_cnt = 0
                            #     teacher_prob = fuse_pred_bs.detach()
                            #     eps = 1e-8
                            #     for m in range(4):
                            #         if not bool(visible[m].item()):
                            #             continue
                            #         drop_mask = mask_bs.clone()
                            #         drop_mask[0, m] = False
                            #         # drop 分支只作为贡献判断和 mono reference，不反传
                            #         with torch.no_grad():
                            #             fuse_pred_drop, _, _, _, _, _, _, _, _ = net(x_bs, drop_mask)
                            #             drop_loss = self._dsnet_seg_loss(fuse_pred_drop, target_bs).detach()
                            #         # 观测用：delta > 0 表示该模态有正贡献
                            #         delta = drop_loss - fuse_loss_sample.detach()
                            #         loo_delta_sum[combo_id, m] += delta.detach().cpu()
                            #         loo_delta_count[combo_id, m] += 1.0
                            #         if delta.item() > 0:
                            #             # 正贡献模态：fusion teacher 蒸馏该单模态
                            #             sep_pred = sep_preds_bs[m]
                            #             student_log_prob = torch.log(sep_pred.clamp_min(eps))
                            #             sd_m = F.kl_div(
                            #                 student_log_prob,
                            #                 teacher_prob,
                            #                 reduction='none'
                            #             ).sum(dim=1).mean()
                            #             sd_loss_pos += sd_m
                            #             sd_cnt += 1
                            #         else:
                            #             # 负贡献/无贡献模态：要求 full 多模态至少比 drop 后更好
                            #             mono_margin = torch.relu(fuse_loss_sample - drop_loss + γ)
                            #             mono_margin_sum += mono_margin
                            #             mono_margin_count += 1
                            #     if sd_cnt > 0:
                            #         sd_loss += sd_loss_pos / sd_cnt
                            #     if mono_margin_count > 0:
                            #         fuse_loss_mono += mono_margin_sum / mono_margin_count

                            # leave-one-out mono-margin loss
                            # 目标：完整多模态预测要比少模态预测更好
                            if int(visible.sum().item()) > 1:
                                mono_margin_sum = torch.zeros(1, device=x_bs.device).float()
                                mono_margin_count = 0
                                for m in range(4):
                                    if not bool(visible[m].item()):
                                        continue
                                    drop_mask = mask_bs.clone()
                                    drop_mask[0, m] = False
                                    # drop 分支只作为参考，不反传
                                    with torch.no_grad():
                                        fuse_pred_drop, _, _, _, _, _, _, _, _ = net(x_bs, drop_mask)
                                        drop_loss = self._dsnet_seg_loss(fuse_pred_drop, target_bs).detach()
                                    # 这句必须放在 no_grad 外面
                                    # 只让 fuse_loss_sample 有梯度，drop_loss 作为 reference
                                    mono_margin = torch.relu(fuse_loss_sample - drop_loss + γ)
                                    mono_margin_sum += mono_margin
                                    mono_margin_count += 1
                                    # 观测用
                                    delta = drop_loss - fuse_loss_sample.detach()
                                    loo_delta_sum[combo_id, m] += delta.detach().cpu()
                                    loo_delta_count[combo_id, m] += 1.0
                                if mono_margin_count > 0:
                                    fuse_loss_mono += mono_margin_sum / mono_margin_count
                sep_loss = sep_loss_m.sum()
                loss = fuse_loss + sep_loss + prm_loss + 0.0 * fuse_loss_mono + sd_loss + geo_perturb_loss
                self.optimizer.zero_grad()
                loss.backward()
                if observe:
                    grad_stats = self._dsnet_grad_norms(net)
                    for k, v in grad_stats.items():
                        grad_norm_sum[k] += float(v)
                    grad_norm_count += 1.0
                self.optimizer.step()
                epoch_losses += (loss / 77).detach().cpu()
                epoch_fuse_losses += (fuse_loss / 77).detach().cpu()
                epoch_prm_losses += (prm_loss / 77).detach().cpu()
                epoch_sep_losses += (sep_loss / 77).detach().cpu()
                epoch_sep_m += (sep_loss_m / 77).detach().cpu()
                epoch_geo_perturb_loss += (geo_perturb_loss / 77).detach().cpu()
                msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format(
                    rnd + 1,
                    self.args.num_epochs,
                    count,
                    77,
                    loss.item()
                )
                msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, '.format(
                    fuse_loss.item(),
                    prm_loss.item()
                )
                msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(
                    sep_loss_m[0].item(),
                    sep_loss_m[1].item(),
                    sep_loss_m[2].item(),
                    sep_loss_m[3].item()
                )
                logging.info(msg)
            b_train = time.time()
            logging.info('DSNet train time per local epoch: {}'.format(b_train - b))
            writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_geo_losses_{self.id}', epoch_geo_perturb_loss.item(), global_step=(rnd + 1))
            for m in range(4):
                writer.add_scalar(
                    'sep_m{}_{}'.format(m, self.id),
                    epoch_sep_m[m].item(),
                    global_step=(rnd + 1)
                )
            if observe:
                global_step = rnd * self.args.local_ep + 1
                cid = self.id
                eps = 1e-8
                # 1. combo-level loss
                for c in range(15):
                    cname = DSNET_COMBO_NAMES[c]
                    cnt = combo_count[c].item()
                    writer.add_scalar(
                        f"DSNet/Client{cid}/ComboCount/{cname}",
                        cnt,
                        global_step=global_step,
                    )

                    if cnt > 0:
                        writer.add_scalar(
                            f"DSNet/Client{cid}/ComboLoss/fuse/{cname}",
                            (combo_fuse_loss_sum[c] / (combo_count[c] + eps)).item(),
                            global_step=global_step,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{cid}/ComboLoss/sep_avg/{cname}",
                            (combo_sep_loss_sum[c] / (combo_count[c] + eps)).item(),
                            global_step=global_step,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{cid}/ComboLoss/fuse_advantage/{cname}",
                            (combo_fuse_adv_sum[c] / (combo_count[c] + eps)).item(),
                            global_step=global_step,
                        )

                # 2. modality-level sep loss and fuse-sep relation
                for m in range(4):
                    mname = DSNET_MODAL_NAMES[m]
                    mcnt = modal_count[m].item()

                    writer.add_scalar(
                        f"DSNet/Client{cid}/ModalCount/{mname}",
                        mcnt,
                        global_step=global_step,
                    )

                    if mcnt > 0:
                        writer.add_scalar(
                            f"DSNet/Client{cid}/ModalLoss/sep/{mname}",
                            (modal_sep_loss_sum[m] / (modal_count[m] + eps)).item(),
                            global_step=global_step,
                        )

                        writer.add_scalar(
                            f"DSNet/Client{cid}/FuseSep/sym_kl/{mname}",
                            (modal_fuse_sep_kl_sum[m] / (modal_count[m] + eps)).item(),
                            global_step=global_step,
                        )

                        writer.add_scalar(
                            f"DSNet/Client{cid}/FuseSep/agreement/{mname}",
                            (modal_fuse_sep_agree_sum[m] / (modal_count[m] + eps)).item(),
                            global_step=global_step,
                        )

                # 3. leave-one-out modality contribution
                for c in range(15):
                    cname = DSNET_COMBO_NAMES[c]
                    for m in range(4):
                        if loo_delta_count[c, m].item() > 0:
                            mname = DSNET_MODAL_NAMES[m]
                            writer.add_scalar(
                                f"DSNet/Client{cid}/LeaveOneOutDelta/{cname}/{mname}",
                                (loo_delta_sum[c, m] / (loo_delta_count[c, m] + eps)).item(),
                                global_step=global_step,
                            )

                # 4. feature-level observation
                for m in range(4):
                    mname = DSNET_MODAL_NAMES[m]
                    if feat_modal_count[m].item() > 0:
                        writer.add_scalar(
                            f"DSNet/Client{cid}/Feature/fuse_modal_cos/{mname}",
                            (feat_fuse_modal_cos_sum[m] / (feat_modal_count[m] + eps)).item(),
                            global_step=global_step,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{cid}/Feature/modal_fg_norm/{mname}",
                            (feat_modal_norm_sum[m] / (feat_modal_count[m] + eps)).item(),
                            global_step=global_step,
                        )
                        writer.add_scalar(
                            f"DSNet/Client{cid}/Feature/modal_fg_var/{mname}",
                            (feat_modal_var_sum[m] / (feat_modal_count[m] + eps)).item(),
                            global_step=global_step,
                        )

                if feat_cross_modal_cls_cos_count.item() > 0:
                    writer.add_scalar(
                        f"DSNet/Client{cid}/Feature/cross_modal_same_class_cos",
                        (feat_cross_modal_cls_cos_sum / (feat_cross_modal_cls_cos_count + eps)).item(),
                        global_step=global_step,
                    )

                # 5. gradient-level observation
                if grad_norm_count > 0:
                    for k, v in grad_norm_sum.items():
                        writer.add_scalar(
                            f"DSNet/Client{cid}/GradNorm/{k}",
                            v / grad_norm_count,
                            global_step=global_step,
                        )

                # ============================================================
                # 6. region fusion alpha observation
                # ============================================================
                modal_names = DSNET_MODAL_NAMES
                combo_names = DSNET_COMBO_NAMES
                eps = 1e-8

                for c in range(15):
                    cname = combo_names[c]

                    # 6.1 每个组合下，每个模态的平均融合权重
                    for m in range(4):
                        if fusion_alpha_modal_count[c, m].item() > 0:
                            mname = modal_names[m]
                            writer.add_scalar(
                                f"DSNet/Client{self.id}/FusionAlpha/modal_mean/{cname}/{mname}",
                                (
                                        fusion_alpha_modal_sum[c, m]
                                        / (fusion_alpha_modal_count[c, m] + eps)
                                ).item(),
                                global_step=(rnd + 1),
                            )

                    # 6.2 每个组合下，每个模态、每个类别通道的平均融合权重
                    for m in range(4):
                        mname = modal_names[m]
                        for cls_id in range(self.num_cls):
                            if fusion_alpha_cls_count[c, m, cls_id].item() > 0:
                                writer.add_scalar(
                                    f"DSNet/Client{self.id}/FusionAlpha/class_channel/{cname}/{mname}/class{cls_id}",
                                    (
                                            fusion_alpha_cls_sum[c, m, cls_id]
                                            / (fusion_alpha_cls_count[c, m, cls_id] + eps)
                                    ).item(),
                                    global_step=(rnd + 1),
                                )

                    # 6.3 在 GT=c 区域内，类别 c 通道的平均融合权重
                    # 这个最建议重点看
                    for m in range(4):
                        mname = modal_names[m]
                        for cls_id in range(self.num_cls):
                            if fusion_alpha_gtcls_count[c, m, cls_id].item() > 0:
                                writer.add_scalar(
                                    f"DSNet/Client{self.id}/FusionAlpha/gt_region/{cname}/{mname}/gt{cls_id}",
                                    (
                                            fusion_alpha_gtcls_sum[c, m, cls_id]
                                            / (fusion_alpha_gtcls_count[c, m, cls_id] + eps)
                                    ).item(),
                                    global_step=(rnd + 1),
                                )

                    # 6.4 融合权重熵
                    if fusion_alpha_entropy_count[c].item() > 0:
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/FusionAlpha/entropy/{cname}",
                            (
                                    fusion_alpha_entropy_sum[c]
                                    / (fusion_alpha_entropy_count[c] + eps)
                            ).item(),
                            global_step=(rnd + 1),
                        )

                    # 6.5 最大权重
                    if fusion_alpha_max_count[c].item() > 0:
                        writer.add_scalar(
                            f"DSNet/Client{self.id}/FusionAlpha/max/{cname}",
                            (
                                    fusion_alpha_max_sum[c]
                                    / (fusion_alpha_max_count[c] + eps)
                            ).item(),
                            global_step=(rnd + 1),
                        )
        else:
            for epoch in range(self.args.local_ep):
                # FL Methods
                method = getattr(self.args, "dsnet_compare_method", "fedavg")
                local_modal_proto_sum = None
                local_modal_proto_count = None
                local_combo_proto_sum = None
                local_combo_proto_count = None
                selected_modal_counter = torch.zeros(4).cpu().float()

                step_lr = lr_schedule(self.optimizer, rnd)
                writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd + 1))
                γ = 1.0 # mono
                epoch_fuse_losses = torch.zeros(1).cpu().float()
                epoch_sep_losses = torch.zeros(1).cpu().float()
                epoch_prm_losses = torch.zeros(1).cpu().float()
                epoch_losses = torch.zeros(1).cpu().float()
                epoch_sep_m = torch.zeros(4).cpu().float()
                epoch_sd_losses = torch.zeros(1).cpu().float()
                epoch_mono_losses = torch.zeros(1).cpu().float()

                # dsnet_visual
                observe = bool(getattr(self.args, "dsnet_observe", 1))
                obs_interval = int(getattr(self.args, "dsnet_obs_interval", 20))
                loo_interval = int(getattr(self.args, "dsnet_loo_interval", 50))
                feature_min_voxels = int(getattr(self.args, "dsnet_feature_min_voxels", 20))

                combo_count = torch.zeros(15).cpu().float()
                combo_fuse_loss_sum = torch.zeros(15).cpu().float()
                combo_sep_loss_sum = torch.zeros(15).cpu().float()
                combo_fuse_adv_sum = torch.zeros(15).cpu().float()

                modal_count = torch.zeros(4).cpu().float()
                modal_sep_loss_sum = torch.zeros(4).cpu().float()
                modal_fuse_sep_kl_sum = torch.zeros(4).cpu().float()
                modal_fuse_sep_agree_sum = torch.zeros(4).cpu().float()

                loo_delta_sum = torch.zeros(15, 4).cpu().float()
                loo_delta_count = torch.zeros(15, 4).cpu().float()

                feat_fuse_modal_cos_sum = torch.zeros(4).cpu().float()
                feat_modal_norm_sum = torch.zeros(4).cpu().float()
                feat_modal_var_sum = torch.zeros(4).cpu().float()
                feat_modal_count = torch.zeros(4).cpu().float()
                feat_cross_modal_cls_cos_sum = torch.zeros(1).cpu().float()
                feat_cross_modal_cls_cos_count = torch.zeros(1).cpu().float()
                # ============================================================
                # Region fusion alpha observation
                # alpha shape: [B, 4, num_cls, H, W, D]
                # ============================================================

                # 1) 每个组合下，每个模态的平均融合权重
                fusion_alpha_modal_sum = torch.zeros(15, 4).cpu().float()
                fusion_alpha_modal_count = torch.zeros(15, 4).cpu().float()

                # 2) 每个组合下，每个模态、每个类别通道的平均融合权重
                fusion_alpha_cls_sum = torch.zeros(15, 4, self.num_cls).cpu().float()
                fusion_alpha_cls_count = torch.zeros(15, 4, self.num_cls).cpu().float()

                # 3) 每个组合下，在 GT=c 的区域内，每个模态对类别 c 的平均融合权重
                # 这个比 2) 更有语义，因为它只看真实属于该类的区域
                fusion_alpha_gtcls_sum = torch.zeros(15, 4, self.num_cls).cpu().float()
                fusion_alpha_gtcls_count = torch.zeros(15, 4, self.num_cls).cpu().float()

                # 4) 融合权重熵：判断 gate 是接近平均融合，还是塌缩到某个模态
                fusion_alpha_entropy_sum = torch.zeros(15).cpu().float()
                fusion_alpha_entropy_count = torch.zeros(15).cpu().float()

                # 5) 最大权重：判断某组合是否长期被某个模态主导
                fusion_alpha_max_sum = torch.zeros(15).cpu().float()
                fusion_alpha_max_count = torch.zeros(15).cpu().float()

                grad_norm_sum = {
                    "shared_encoder": 0.0,
                    "shared_decoder": 0.0,
                    "norm_flair": 0.0,
                    "norm_t1ce": 0.0,
                    "norm_t1": 0.0,
                    "norm_t2": 0.0,
                    "out_head": 0.0,
                    "all": 0.0,
                    "norm_balance_max_min": 0.0,
                }
                grad_norm_count = 0.0
                # 记录：每个 combo 下，fuse_loss 梯度与各可见 sep_loss_m 梯度的 cosine
                grad_cos_combo_modal_sum = torch.zeros(15, 4).cpu().float()
                grad_cos_combo_modal_count = torch.zeros(15, 4).cpu().float()

                # 记录：每个 combo 的可见模态平均 cosine
                grad_cos_combo_mean_sum = torch.zeros(15).cpu().float()
                grad_cos_combo_mean_count = torch.zeros(15).cpu().float()

                # 只取一次参数列表，避免每个 iter 重复构造
                grad_cos_params = self._dsnet_shared_grad_params(net) if observe else None
                modal_counter = torch.zeros(4, dtype=torch.float)
                b = time.time()
                for i in range(iter_per_epoch):
                    count += 1
                    try:
                        data = next(train_iter)
                    except:
                        train_iter = iter(self.ldr_train)
                        data = next(train_iter)
                    x, target, mask, name = data
                    x = x.cuda(non_blocking=True)
                    target = target.cuda(non_blocking=True)
                    mask = mask.cuda(non_blocking=True)
                    net.module.is_training = True
                    sep_loss_m = torch.zeros(4).cuda().float()
                    prm_loss = torch.zeros(1).cuda().float()
                    fuse_loss = torch.zeros(1).cuda().float()
                    sd_loss = torch.zeros(1).cuda().float()
                    fuse_loss_mono = torch.zeros(1).cuda().float()
                    if self.args.mask_type == 'idt':
                        for bs in range(x.size(0)):
                            x_bs = x[bs:bs + 1]
                            mask_bs = mask[bs:bs + 1]
                            target_bs = target[bs:bs + 1]
                            fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                                x_bs, mask_bs
                            )
                            modal_counter += mask_bs.squeeze(0).long().cpu()
                            combo_id = self._dsnet_mask_to_combo_id(mask_bs)
                            visible = mask_bs[0].bool()
                            # Region fusion alpha from Ensemble
                            # DataParallel(Model) -> net.module.dsnet is Ensemble
                            fusion_alpha = getattr(net.module.dsnet, "last_fusion_alpha", None)

                            fuse_loss_sample = self._dsnet_seg_loss(fuse_pred_bs, target_bs)
                            fuse_loss += fuse_loss_sample

                            sep_loss_sample_m = torch.zeros(4, device=x_bs.device)

                            for j, sep_pred in enumerate(sep_preds_bs):
                                if visible[j] and type(sep_pred) is not int:
                                    sep_j = self._dsnet_seg_loss(sep_pred, target_bs)
                                    sep_loss_m[j] += sep_j
                                    sep_loss_sample_m[j] = sep_j

                            weight_prm = 1.0
                            for prm_pred in prm_preds_bs:
                                weight_prm /= 2.0
                                prm_loss += weight_prm * self._dsnet_seg_loss(prm_pred, target_bs)

                            # FL Methods
                            bmsfed_loss = torch.zeros(1, device=x_bs.device).float()

                            if getattr(self.args, "dsnet_compare_method", "fedavg") == "bmsfed":
                                weak_m = self._dsnet_select_weak_modality(sep_loss_sample_m, visible)

                                if weak_m >= 0 and bool(visible[weak_m].item()):
                                    # 只保留弱模态做一次单模态训练
                                    weak_mask = torch.zeros_like(mask_bs).bool()
                                    weak_mask[0, weak_m] = True

                                    fuse_pred_w, sep_preds_w, prm_preds_w, _, sep_logits_w, fuse_logits_w, sep_feature_w, _, multi_feature_w = net(
                                        x_bs, weak_mask
                                    )

                                    # 弱模态增强 segmentation loss
                                    bmsfed_loss += self._dsnet_seg_loss(fuse_pred_w, target_bs)

                                    # 如果有 global modality prototypes，则加 prototype pull
                                    if global_modal_proto is not None and sep_feature_w is not None:
                                        g_proto = global_modal_proto["proto"][weak_m].to(x_bs.device).float()
                                        g_count = global_modal_proto["count"][weak_m].to(x_bs.device).float()

                                        proto_w, count_w = self._dsnet_class_proto(
                                            sep_feature_w[weak_m],
                                            target_bs,
                                            min_voxels=20,
                                        )

                                        valid = (count_w > 0) & (g_count > 0)
                                        if valid.sum().item() > 0:
                                            bmsfed_loss += self._dsnet_proto_l2(
                                                proto_w,
                                                g_proto.detach(),
                                                valid
                                            )

                                    selected_modal_counter[weak_m] += 1.0
                            if method in ["fedamm", "fedcmi", "bmsfed"]:
                                if sep_feature_bs is not None:
                                    if local_modal_proto_sum is None:
                                        Fdim = sep_feature_bs[0].shape[1]
                                        local_modal_proto_sum = torch.zeros(4, self.num_cls, Fdim).cpu().float()
                                        local_modal_proto_count = torch.zeros(4, self.num_cls).cpu().float()
                                        local_combo_proto_sum = torch.zeros(15, self.num_cls, Fdim).cpu().float()
                                        local_combo_proto_count = torch.zeros(15, self.num_cls).cpu().float()

                                    for m in range(4):
                                        if bool(visible[m].item()):
                                            p_m, c_m = self._dsnet_class_proto(
                                                sep_feature_bs[m],
                                                target_bs,
                                                min_voxels=20,
                                            )
                                            local_modal_proto_sum[m] += (
                                                        p_m.detach().cpu() * c_m.detach().cpu().unsqueeze(-1))
                                            local_modal_proto_count[m] += c_m.detach().cpu()

                                    if combo_id >= 0 and multi_feature_bs is not None:
                                        p_t, c_t = self._dsnet_class_proto(
                                            multi_feature_bs,
                                            target_bs,
                                            min_voxels=20,
                                        )
                                        local_combo_proto_sum[combo_id] += (
                                                p_t.detach().cpu() * c_t.detach().cpu().unsqueeze(-1)
                                        )
                                        local_combo_proto_count[combo_id] += c_t.detach().cpu()

                            # ============================================================
                            # Grad cosine observation:
                            # cosine( grad(fuse_loss_sample), grad(sep_loss_m) )
                            # 按 combo_id 和 modality 分别记录
                            # ============================================================
                            if observe and combo_id >= 0 and grad_cos_params is not None:
                                if len(grad_cos_params) > 0:
                                    g_fuse = self._flatten_grad_from_loss(
                                        fuse_loss_sample,
                                        grad_cos_params
                                    )

                                    if g_fuse is not None:
                                        g_fuse_norm = g_fuse.norm(p=2).clamp_min(1e-12)

                                        sample_cos_list = []

                                        for m in range(4):
                                            if not bool(visible[m].item()):
                                                continue

                                            # 当前模态没有 sep loss 就跳过
                                            if sep_loss_sample_m[m].detach().abs().item() <= 1e-12:
                                                continue

                                            g_sep_m = self._flatten_grad_from_loss(
                                                sep_loss_sample_m[m],
                                                grad_cos_params
                                            )

                                            if g_sep_m is None:
                                                continue

                                            g_sep_norm = g_sep_m.norm(p=2).clamp_min(1e-12)

                                            cos_m = torch.dot(g_fuse, g_sep_m) / (g_fuse_norm * g_sep_norm)

                                            grad_cos_combo_modal_sum[combo_id, m] += cos_m.detach().cpu()
                                            grad_cos_combo_modal_count[combo_id, m] += 1.0
                                            sample_cos_list.append(cos_m.detach())

                                        if len(sample_cos_list) > 0:
                                            sample_mean_cos = torch.stack(sample_cos_list).mean()
                                            grad_cos_combo_mean_sum[combo_id] += sample_mean_cos.detach().cpu()
                                            grad_cos_combo_mean_count[combo_id] += 1.0

                            # # ===============================
                            # # simple DSNet self-distillation
                            # # teacher: fuse prediction
                            # # student: visible single-modal predictions
                            # # ===============================
                            # teacher_prob = fuse_pred_bs.detach()
                            # eps = 1e-8
                            # sd_cnt = 0
                            #
                            # for j, sep_pred in enumerate(sep_preds_bs):
                            #     if visible[j] and type(sep_pred) is not int:
                            #         student_log_prob = torch.log(sep_pred.clamp_min(eps))
                            #         sd_loss += F.kl_div(
                            #             student_log_prob,
                            #             teacher_prob,
                            #             reduction='none'
                            #         ).sum(dim=1).mean()
                            #         sd_cnt += 1
                            #
                            # if sd_cnt > 0:
                            #     sd_loss += sd_loss / sd_cnt

                            if observe and combo_id >= 0:
                                combo_count[combo_id] += 1.0
                                combo_fuse_loss_sum[combo_id] += fuse_loss_sample.detach().cpu()
                                visible_cpu = visible.detach().cpu()
                                modal_count += visible_cpu.float()
                                # ============================================================
                                # Fusion alpha observation
                                # alpha: [B, M, C, H, W, D], here B=1 because x_bs is single sample
                                # ============================================================
                                if fusion_alpha is not None:
                                    alpha = fusion_alpha.detach()

                                    # 防御性检查，避免维度不对时报错
                                    if alpha.dim() == 6:
                                        # alpha_mod: [M]
                                        # 当前样本中，每个模态在所有类别和所有空间位置上的平均权重
                                        alpha_mod = alpha.mean(dim=(0, 2, 3, 4, 5)).cpu()

                                        # alpha_cls: [M, C]
                                        # 当前样本中，每个模态、每个类别通道的平均权重
                                        alpha_cls = alpha.mean(dim=(0, 3, 4, 5)).cpu()

                                        visible_float = visible_cpu.float()

                                        # 1) combo-level modality mean alpha
                                        fusion_alpha_modal_sum[combo_id] += alpha_mod * visible_float
                                        fusion_alpha_modal_count[combo_id] += visible_float

                                        # 2) combo-level modality-class mean alpha
                                        fusion_alpha_cls_sum[combo_id] += alpha_cls * visible_float[:, None]
                                        fusion_alpha_cls_count[combo_id] += visible_float[:, None]

                                        # 3) GT-class region alpha
                                        # 只统计 GT=c 的区域中，类别 c 通道的 alpha_m,c
                                        gt_label = torch.argmax(target_bs.detach(), dim=1)  # [1,H,W,D]

                                        for cls_id in range(self.num_cls):
                                            cls_mask = (gt_label[0] == cls_id)  # [H,W,D]
                                            if cls_mask.sum().item() <= 0:
                                                continue

                                            # alpha[0, :, cls_id]: [M,H,W,D]
                                            # 在 GT=cls_id 的区域上平均，得到 [M]
                                            alpha_gt_cls = alpha[0, :, cls_id][:, cls_mask].mean(dim=1).cpu()

                                            fusion_alpha_gtcls_sum[combo_id, :, cls_id] += alpha_gt_cls * visible_float
                                            fusion_alpha_gtcls_count[combo_id, :, cls_id] += visible_float

                                        # 4) alpha entropy
                                        # 在模态维度计算熵，反映 gate 是否接近均匀融合
                                        # alpha: [B,M,C,H,W,D]
                                        alpha_eps = alpha.clamp_min(1e-8)
                                        entropy = -(alpha_eps * alpha_eps.log()).sum(dim=1)  # [B,C,H,W,D]

                                        num_visible = visible.float().sum().clamp_min(1.0)

                                        if num_visible.item() > 1:
                                            entropy_norm = entropy.mean() / torch.log(num_visible)
                                        else:
                                            entropy_norm = alpha.new_tensor(0.0)

                                        fusion_alpha_entropy_sum[combo_id] += entropy_norm.detach().cpu()
                                        fusion_alpha_entropy_count[combo_id] += 1.0

                                        # 5) max alpha
                                        # 越大说明越偏向某一个模态
                                        max_alpha = alpha.max(dim=1).values.mean()
                                        fusion_alpha_max_sum[combo_id] += max_alpha.detach().cpu()
                                        fusion_alpha_max_count[combo_id] += 1.0
                                valid_sep_losses = []
                                for m in range(4):
                                    if bool(visible[m].item()):
                                        modal_sep_loss_sum[m] += sep_loss_sample_m[m].detach().cpu()
                                        valid_sep_losses.append(sep_loss_sample_m[m].detach())
                                        # fuse 与 sep 的分布距离：判断融合是否在复制某个模态
                                        kl_m = self._dsnet_sym_kl(fuse_pred_bs, sep_preds_bs[m])
                                        agree_m = self._dsnet_agreement(fuse_pred_bs, sep_preds_bs[m])
                                        modal_fuse_sep_kl_sum[m] += kl_m.detach().cpu()
                                        modal_fuse_sep_agree_sum[m] += agree_m.detach().cpu()

                                if len(valid_sep_losses) > 0:
                                    best_sep = torch.stack(valid_sep_losses).min()
                                    avg_sep = torch.stack(valid_sep_losses).mean()
                                    combo_sep_loss_sum[combo_id] += avg_sep.detach().cpu()
                                    combo_fuse_adv_sum[combo_id] += (best_sep - fuse_loss_sample.detach()).cpu()

                                # # feature 层面观测：不要每轮都算，避免拖慢
                                # if (count % obs_interval) == 0:
                                feat_stats = self._dsnet_feature_stats(
                                    sep_feature_bs,
                                    multi_feature_bs,
                                    target_bs,
                                    mask_bs,
                                    min_voxels=feature_min_voxels,
                                )

                                for m in range(4):
                                    if bool(visible[m].item()):
                                        feat_fuse_modal_cos_sum[m] += feat_stats["fuse_modal_cos"][m].detach().cpu()
                                        feat_modal_norm_sum[m] += feat_stats["modal_fg_norm"][m].detach().cpu()
                                        feat_modal_var_sum[m] += feat_stats["modal_fg_var"][m].detach().cpu()
                                        feat_modal_count[m] += 1.0

                                feat_cross_modal_cls_cos_sum += feat_stats[
                                    "cross_modal_same_class_cos_sum"].detach().cpu()
                                feat_cross_modal_cls_cos_count += feat_stats[
                                    "cross_modal_same_class_cos_count"].detach().cpu()

                                # leave-one-out contribution-guided SD / mono
                                # delta = drop_loss - full_loss
                                # delta > 0: 去掉该模态后变差，说明该模态有正贡献 -> 蒸馏该单模态
                                # delta <= 0: 去掉该模态后不变差，说明该模态无贡献/负贡献 -> mono margin
                                if int(visible.sum().item()) > 1:
                                    mono_margin_sum = torch.zeros(1, device=x_bs.device).float()
                                    mono_margin_count = 0
                                    sd_loss_pos = torch.zeros(1, device=x_bs.device).float()
                                    sd_cnt = 0
                                    teacher_prob = fuse_pred_bs.detach()
                                    eps = 1e-8
                                    for m in range(4):
                                        if not bool(visible[m].item()):
                                            continue
                                        drop_mask = mask_bs.clone()
                                        drop_mask[0, m] = False
                                        # drop 分支只作为贡献判断和 mono reference，不反传
                                        with torch.no_grad():
                                            fuse_pred_drop, _, _, _, _, _, _, _, _ = net(x_bs, drop_mask)
                                            drop_loss = self._dsnet_seg_loss(fuse_pred_drop, target_bs).detach()
                                        # 观测用：delta > 0 表示该模态有正贡献
                                        delta = drop_loss - fuse_loss_sample.detach()
                                        loo_delta_sum[combo_id, m] += delta.detach().cpu()
                                        loo_delta_count[combo_id, m] += 1.0
                                        if delta.item() > 0:
                                            # 正贡献模态：fusion teacher 蒸馏该单模态
                                            sep_pred = sep_preds_bs[m]
                                            student_log_prob = torch.log(sep_pred.clamp_min(eps))
                                            sd_m = F.kl_div(
                                                student_log_prob,
                                                teacher_prob,
                                                reduction='none'
                                            ).sum(dim=1).mean()
                                            sd_loss_pos += sd_m
                                            sd_cnt += 1
                                        else:
                                            # 负贡献/无贡献模态：要求 full 多模态至少比 drop 后更好
                                            mono_margin = torch.relu(fuse_loss_sample - drop_loss + γ)
                                            mono_margin_sum += mono_margin
                                            mono_margin_count += 1
                                    if sd_cnt > 0:
                                        sd_loss += sd_loss_pos / sd_cnt
                                    if mono_margin_count > 0:
                                        fuse_loss_mono += mono_margin_sum / mono_margin_count

                                # # leave-one-out mono-margin loss
                                # # 目标：完整多模态预测要比少模态预测更好
                                # if int(visible.sum().item()) > 1:
                                #     mono_margin_sum = torch.zeros(1, device=x_bs.device).float()
                                #     mono_margin_count = 0
                                #     for m in range(4):
                                #         if not bool(visible[m].item()):
                                #             continue
                                #         drop_mask = mask_bs.clone()
                                #         drop_mask[0, m] = False
                                #         # drop 分支只作为参考，不反传
                                #         with torch.no_grad():
                                #             fuse_pred_drop, _, _, _, _, _, _, _, _ = net(x_bs, drop_mask)
                                #             drop_loss = self._dsnet_seg_loss(fuse_pred_drop, target_bs).detach()
                                #         # 这句必须放在 no_grad 外面
                                #         # 只让 fuse_loss_sample 有梯度，drop_loss 作为 reference
                                #         mono_margin = torch.relu(fuse_loss_sample - drop_loss + γ)
                                #         mono_margin_sum += mono_margin
                                #         mono_margin_count += 1
                                #         # 观测用
                                #         delta = drop_loss - fuse_loss_sample.detach()
                                #         loo_delta_sum[combo_id, m] += delta.detach().cpu()
                                #         loo_delta_count[combo_id, m] += 1.0
                                #     if mono_margin_count > 0:
                                #         fuse_loss_mono += mono_margin_sum / mono_margin_count
                    else:
                        for bs in range(x.size(0)):
                            x_bs = x[bs:bs + 1]
                            mask_bs = mask[bs:bs + 1]
                            target_bs = target[bs:bs + 1]
                            fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                                x_bs, mask_bs
                            )
                            modal_counter += mask_bs.squeeze(0).long().cpu()
                            combo_id = self._dsnet_mask_to_combo_id(mask_bs)
                            visible = mask_bs[0].bool()

                            fuse_loss_sample = self._dsnet_seg_loss(fuse_pred_bs, target_bs)
                            fuse_loss += fuse_loss_sample

                            sep_loss_sample_m = torch.zeros(4, device=x_bs.device)

                            for j, sep_pred in enumerate(sep_preds_bs):
                                if visible[j] and type(sep_pred) is not int:
                                    sep_j = self._dsnet_seg_loss(sep_pred, target_bs)
                                    sep_loss_m[j] += sep_j
                                    sep_loss_sample_m[j] = sep_j

                            weight_prm = 1.0
                            for prm_pred in prm_preds_bs:
                                weight_prm /= 2.0
                                prm_loss += weight_prm * self._dsnet_seg_loss(prm_pred, target_bs)

                            # ============================================================
                            # Grad cosine observation:
                            # cosine( grad(fuse_loss_sample), grad(sep_loss_m) )
                            # 按 combo_id 和 modality 分别记录
                            # ============================================================
                            if observe and combo_id >= 0 and grad_cos_params is not None:
                                if len(grad_cos_params) > 0:
                                    g_fuse = self._flatten_grad_from_loss(
                                        fuse_loss_sample,
                                        grad_cos_params
                                    )

                                    if g_fuse is not None:
                                        g_fuse_norm = g_fuse.norm(p=2).clamp_min(1e-12)

                                        sample_cos_list = []

                                        for m in range(4):
                                            if not bool(visible[m].item()):
                                                continue

                                            # 当前模态没有 sep loss 就跳过
                                            if sep_loss_sample_m[m].detach().abs().item() <= 1e-12:
                                                continue

                                            g_sep_m = self._flatten_grad_from_loss(
                                                sep_loss_sample_m[m],
                                                grad_cos_params
                                            )

                                            if g_sep_m is None:
                                                continue

                                            g_sep_norm = g_sep_m.norm(p=2).clamp_min(1e-12)

                                            cos_m = torch.dot(g_fuse, g_sep_m) / (g_fuse_norm * g_sep_norm)

                                            grad_cos_combo_modal_sum[combo_id, m] += cos_m.detach().cpu()
                                            grad_cos_combo_modal_count[combo_id, m] += 1.0
                                            sample_cos_list.append(cos_m.detach())

                                        if len(sample_cos_list) > 0:
                                            sample_mean_cos = torch.stack(sample_cos_list).mean()
                                            grad_cos_combo_mean_sum[combo_id] += sample_mean_cos.detach().cpu()
                                            grad_cos_combo_mean_count[combo_id] += 1.0

                            # # ===============================
                            # # simple DSNet self-distillation
                            # # teacher: fuse prediction
                            # # student: visible single-modal predictions
                            # # ===============================
                            # teacher_prob = fuse_pred_bs.detach()
                            # eps = 1e-8
                            # sd_cnt = 0
                            #
                            # for j, sep_pred in enumerate(sep_preds_bs):
                            #     if visible[j] and type(sep_pred) is not int:
                            #         student_log_prob = torch.log(sep_pred.clamp_min(eps))
                            #         sd_loss += F.kl_div(
                            #             student_log_prob,
                            #             teacher_prob,
                            #             reduction='none'
                            #         ).sum(dim=1).mean()
                            #         sd_cnt += 1
                            #
                            # if sd_cnt > 0:
                            #     sd_loss += sd_loss / sd_cnt

                            if observe and combo_id >= 0:
                                combo_count[combo_id] += 1.0
                                combo_fuse_loss_sum[combo_id] += fuse_loss_sample.detach().cpu()
                                visible_cpu = visible.detach().cpu()
                                modal_count += visible_cpu.float()
                                valid_sep_losses = []
                                for m in range(4):
                                    if bool(visible[m].item()):
                                        modal_sep_loss_sum[m] += sep_loss_sample_m[m].detach().cpu()
                                        valid_sep_losses.append(sep_loss_sample_m[m].detach())
                                        # fuse 与 sep 的分布距离：判断融合是否在复制某个模态
                                        kl_m = self._dsnet_sym_kl(fuse_pred_bs, sep_preds_bs[m])
                                        agree_m = self._dsnet_agreement(fuse_pred_bs, sep_preds_bs[m])
                                        modal_fuse_sep_kl_sum[m] += kl_m.detach().cpu()
                                        modal_fuse_sep_agree_sum[m] += agree_m.detach().cpu()

                                if len(valid_sep_losses) > 0:
                                    best_sep = torch.stack(valid_sep_losses).min()
                                    avg_sep = torch.stack(valid_sep_losses).mean()
                                    combo_sep_loss_sum[combo_id] += avg_sep.detach().cpu()
                                    combo_fuse_adv_sum[combo_id] += (best_sep - fuse_loss_sample.detach()).cpu()

                                # # feature 层面观测：不要每轮都算，避免拖慢
                                # if (count % obs_interval) == 0:
                                feat_stats = self._dsnet_feature_stats(
                                    sep_feature_bs,
                                    multi_feature_bs,
                                    target_bs,
                                    mask_bs,
                                    min_voxels=feature_min_voxels,
                                )

                                for m in range(4):
                                    if bool(visible[m].item()):
                                        feat_fuse_modal_cos_sum[m] += feat_stats["fuse_modal_cos"][m].detach().cpu()
                                        feat_modal_norm_sum[m] += feat_stats["modal_fg_norm"][m].detach().cpu()
                                        feat_modal_var_sum[m] += feat_stats["modal_fg_var"][m].detach().cpu()
                                        feat_modal_count[m] += 1.0

                                feat_cross_modal_cls_cos_sum += feat_stats[
                                    "cross_modal_same_class_cos_sum"].detach().cpu()
                                feat_cross_modal_cls_cos_count += feat_stats[
                                    "cross_modal_same_class_cos_count"].detach().cpu()

                                # leave-one-out contribution-guided SD / mono
                                # delta = drop_loss - full_loss
                                # delta > 0: 去掉该模态后变差，说明该模态有正贡献 -> 蒸馏该单模态
                                # delta <= 0: 去掉该模态后不变差，说明该模态无贡献/负贡献 -> mono margin
                                if int(visible.sum().item()) > 1:
                                    mono_margin_sum = torch.zeros(1, device=x_bs.device).float()
                                    mono_margin_count = 0
                                    sd_loss_pos = torch.zeros(1, device=x_bs.device).float()
                                    sd_cnt = 0
                                    teacher_prob = fuse_pred_bs.detach()
                                    eps = 1e-8
                                    for m in range(4):
                                        if not bool(visible[m].item()):
                                            continue
                                        drop_mask = mask_bs.clone()
                                        drop_mask[0, m] = False
                                        # drop 分支只作为贡献判断和 mono reference，不反传
                                        with torch.no_grad():
                                            fuse_pred_drop, _, _, _, _, _, _, _, _ = net(x_bs, drop_mask)
                                            drop_loss = self._dsnet_seg_loss(fuse_pred_drop, target_bs).detach()
                                        # 观测用：delta > 0 表示该模态有正贡献
                                        delta = drop_loss - fuse_loss_sample.detach()
                                        loo_delta_sum[combo_id, m] += delta.detach().cpu()
                                        loo_delta_count[combo_id, m] += 1.0
                                        if delta.item() > 0:
                                            # 正贡献模态：fusion teacher 蒸馏该单模态
                                            sep_pred = sep_preds_bs[m]
                                            student_log_prob = torch.log(sep_pred.clamp_min(eps))
                                            sd_m = F.kl_div(
                                                student_log_prob,
                                                teacher_prob,
                                                reduction='none'
                                            ).sum(dim=1).mean()
                                            sd_loss_pos += sd_m
                                            sd_cnt += 1
                                        else:
                                            # 负贡献/无贡献模态：要求 full 多模态至少比 drop 后更好
                                            mono_margin = torch.relu(fuse_loss_sample - drop_loss + γ)
                                            mono_margin_sum += mono_margin
                                            mono_margin_count += 1
                                    if sd_cnt > 0:
                                        sd_loss += sd_loss_pos / sd_cnt
                                    if mono_margin_count > 0:
                                        fuse_loss_mono += mono_margin_sum / mono_margin_count
                    sep_loss = sep_loss_m.sum()
                    base_loss = fuse_loss + sep_loss + prm_loss
                    method_loss = torch.zeros(1, device=fuse_loss.device).float()
                    method = getattr(self.args, "dsnet_compare_method", "fedavg")
                    if method == "fedamm":
                        method_loss += self._dsnet_fedamm_loss(
                            sep_feature_bs=sep_feature_bs,
                            multi_feature_bs=multi_feature_bs,
                            target_bs=target_bs,
                            mask_bs=mask_bs,
                            global_combo_proto=global_combo_proto,
                            combo_id=combo_id,
                        )
                    elif method == "fedcmi":
                        method_loss += self._dsnet_fedcmi_loss(
                            sep_logits=sep_logits,
                            target_bs=target_bs,
                            mask_bs=mask_bs,
                        )
                    elif method == "bmsfed":
                        method_loss += bmsfed_loss
                    # FedNorm 只改 server aggregation，本地 loss 不变。
                    loss = base_loss + method_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    if observe:
                        grad_stats = self._dsnet_grad_norms(net)
                        for k, v in grad_stats.items():
                            grad_norm_sum[k] += float(v)
                        grad_norm_count += 1.0
                    self.optimizer.step()
                    epoch_losses += (loss / iter_per_epoch).detach().cpu()
                    epoch_fuse_losses += (fuse_loss / iter_per_epoch).detach().cpu()
                    epoch_prm_losses += (prm_loss / iter_per_epoch).detach().cpu()
                    epoch_sep_losses += (sep_loss / iter_per_epoch).detach().cpu()
                    epoch_sd_losses += (sd_loss / iter_per_epoch).detach().cpu()
                    epoch_sep_m += (sep_loss_m / iter_per_epoch).detach().cpu()
                    epoch_mono_losses += (fuse_loss_mono / iter_per_epoch).detach().cpu()
                    msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format(
                        rnd + 1,
                        self.args.num_epochs,
                        count,
                        iter_per_epoch,
                        loss.item()
                    )
                    msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, sd_loss:{:.4f}, mono_loss:{:.4f}, method_loss:{:.4f},'.format(
                        fuse_loss.item(),
                        prm_loss.item(),
                        sd_loss.item(),
                        fuse_loss_mono.item(),
                        method_loss.item()
                    )
                    msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                    msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(
                        sep_loss_m[0].item(),
                        sep_loss_m[1].item(),
                        sep_loss_m[2].item(),
                        sep_loss_m[3].item()
                    )
                    logging.info(msg)
                b_train = time.time()
                logging.info('DSNet train time per local epoch: {}'.format(b_train - b))
                writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_sd_losses_{self.id}', epoch_sd_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_mono_losses_{self.id}', epoch_mono_losses.item(), global_step=(rnd + 1))
                for m in range(4):
                    writer.add_scalar(
                        'sep_m{}_{}'.format(m, self.id),
                        epoch_sep_m[m].item(),
                        global_step=(rnd + 1)
                    )
                if observe:
                    global_step = rnd * self.args.local_ep + epoch + 1
                    cid = self.id
                    eps = 1e-8
                    # 1. combo-level loss
                    for c in range(15):
                        cname = DSNET_COMBO_NAMES[c]
                        cnt = combo_count[c].item()
                        writer.add_scalar(
                            f"DSNet/Client{cid}/ComboCount/{cname}",
                            cnt,
                            global_step=global_step,
                        )

                        if cnt > 0:
                            writer.add_scalar(
                                f"DSNet/Client{cid}/ComboLoss/fuse/{cname}",
                                (combo_fuse_loss_sum[c] / (combo_count[c] + eps)).item(),
                                global_step=global_step,
                            )
                            writer.add_scalar(
                                f"DSNet/Client{cid}/ComboLoss/sep_avg/{cname}",
                                (combo_sep_loss_sum[c] / (combo_count[c] + eps)).item(),
                                global_step=global_step,
                            )
                            writer.add_scalar(
                                f"DSNet/Client{cid}/ComboLoss/fuse_advantage/{cname}",
                                (combo_fuse_adv_sum[c] / (combo_count[c] + eps)).item(),
                                global_step=global_step,
                            )

                    # 2. modality-level sep loss and fuse-sep relation
                    for m in range(4):
                        mname = DSNET_MODAL_NAMES[m]
                        mcnt = modal_count[m].item()

                        writer.add_scalar(
                            f"DSNet/Client{cid}/ModalCount/{mname}",
                            mcnt,
                            global_step=global_step,
                        )

                        if mcnt > 0:
                            writer.add_scalar(
                                f"DSNet/Client{cid}/ModalLoss/sep/{mname}",
                                (modal_sep_loss_sum[m] / (modal_count[m] + eps)).item(),
                                global_step=global_step,
                            )

                            writer.add_scalar(
                                f"DSNet/Client{cid}/FuseSep/sym_kl/{mname}",
                                (modal_fuse_sep_kl_sum[m] / (modal_count[m] + eps)).item(),
                                global_step=global_step,
                            )

                            writer.add_scalar(
                                f"DSNet/Client{cid}/FuseSep/agreement/{mname}",
                                (modal_fuse_sep_agree_sum[m] / (modal_count[m] + eps)).item(),
                                global_step=global_step,
                            )

                    # 3. leave-one-out modality contribution
                    for c in range(15):
                        cname = DSNET_COMBO_NAMES[c]
                        for m in range(4):
                            if loo_delta_count[c, m].item() > 0:
                                mname = DSNET_MODAL_NAMES[m]
                                writer.add_scalar(
                                    f"DSNet/Client{cid}/LeaveOneOutDelta/{cname}/{mname}",
                                    (loo_delta_sum[c, m] / (loo_delta_count[c, m] + eps)).item(),
                                    global_step=global_step,
                                )

                    # 4. feature-level observation
                    for m in range(4):
                        mname = DSNET_MODAL_NAMES[m]
                        if feat_modal_count[m].item() > 0:
                            writer.add_scalar(
                                f"DSNet/Client{cid}/Feature/fuse_modal_cos/{mname}",
                                (feat_fuse_modal_cos_sum[m] / (feat_modal_count[m] + eps)).item(),
                                global_step=global_step,
                            )
                            writer.add_scalar(
                                f"DSNet/Client{cid}/Feature/modal_fg_norm/{mname}",
                                (feat_modal_norm_sum[m] / (feat_modal_count[m] + eps)).item(),
                                global_step=global_step,
                            )
                            writer.add_scalar(
                                f"DSNet/Client{cid}/Feature/modal_fg_var/{mname}",
                                (feat_modal_var_sum[m] / (feat_modal_count[m] + eps)).item(),
                                global_step=global_step,
                            )

                    if feat_cross_modal_cls_cos_count.item() > 0:
                        writer.add_scalar(
                            f"DSNet/Client{cid}/Feature/cross_modal_same_class_cos",
                            (feat_cross_modal_cls_cos_sum / (feat_cross_modal_cls_cos_count + eps)).item(),
                            global_step=global_step,
                        )

                    # 5. gradient-level observation
                    if grad_norm_count > 0:
                        for k, v in grad_norm_sum.items():
                            writer.add_scalar(
                                f"DSNet/Client{cid}/GradNorm/{k}",
                                v / grad_norm_count,
                                global_step=global_step,
                            )

                    # ============================================================
                    # TensorBoard: combo-wise gradient cosine
                    # ============================================================
                    modal_names = DSNET_MODAL_NAMES
                    combo_names = DSNET_COMBO_NAMES
                    eps = 1e-8

                    for c in range(15):
                        cname = combo_names[c]

                        # 当前组合下，可见模态平均梯度余弦
                        if grad_cos_combo_mean_count[c].item() > 0:
                            writer.add_scalar(
                                f"DSNet/Client{cid}/GradCosFuseSepMean/{cname}",
                                (grad_cos_combo_mean_sum[c] / (grad_cos_combo_mean_count[c] + eps)).item(),
                                global_step=global_step,
                            )

                        # 当前组合下，每个单模态 sep loss 梯度与 fuse loss 梯度的余弦
                        for m in range(4):
                            if grad_cos_combo_modal_count[c, m].item() > 0:
                                mname = modal_names[m]
                                writer.add_scalar(
                                    f"DSNet/Client{cid}/GradCosFuseSep/{cname}/{mname}",
                                    (
                                            grad_cos_combo_modal_sum[c, m]
                                            / (grad_cos_combo_modal_count[c, m] + eps)
                                    ).item(),
                                    global_step=global_step,
                                )
                    # ============================================================
                    # 6. region fusion alpha observation
                    # ============================================================
                    modal_names = DSNET_MODAL_NAMES
                    combo_names = DSNET_COMBO_NAMES
                    eps = 1e-8

                    for c in range(15):
                        cname = combo_names[c]

                        # 6.1 每个组合下，每个模态的平均融合权重
                        for m in range(4):
                            if fusion_alpha_modal_count[c, m].item() > 0:
                                mname = modal_names[m]
                                writer.add_scalar(
                                    f"DSNet/Client{self.id}/FusionAlpha/modal_mean/{cname}/{mname}",
                                    (
                                            fusion_alpha_modal_sum[c, m]
                                            / (fusion_alpha_modal_count[c, m] + eps)
                                    ).item(),
                                    global_step=(rnd + 1),
                                )

                        # 6.2 每个组合下，每个模态、每个类别通道的平均融合权重
                        for m in range(4):
                            mname = modal_names[m]
                            for cls_id in range(self.num_cls):
                                if fusion_alpha_cls_count[c, m, cls_id].item() > 0:
                                    writer.add_scalar(
                                        f"DSNet/Client{self.id}/FusionAlpha/class_channel/{cname}/{mname}/class{cls_id}",
                                        (
                                                fusion_alpha_cls_sum[c, m, cls_id]
                                                / (fusion_alpha_cls_count[c, m, cls_id] + eps)
                                        ).item(),
                                        global_step=(rnd + 1),
                                    )

                        # 6.3 在 GT=c 区域内，类别 c 通道的平均融合权重
                        # 这个最建议重点看
                        for m in range(4):
                            mname = modal_names[m]
                            for cls_id in range(self.num_cls):
                                if fusion_alpha_gtcls_count[c, m, cls_id].item() > 0:
                                    writer.add_scalar(
                                        f"DSNet/Client{self.id}/FusionAlpha/gt_region/{cname}/{mname}/gt{cls_id}",
                                        (
                                                fusion_alpha_gtcls_sum[c, m, cls_id]
                                                / (fusion_alpha_gtcls_count[c, m, cls_id] + eps)
                                        ).item(),
                                        global_step=(rnd + 1),
                                    )

                        # 6.4 融合权重熵
                        if fusion_alpha_entropy_count[c].item() > 0:
                            writer.add_scalar(
                                f"DSNet/Client{self.id}/FusionAlpha/entropy/{cname}",
                                (
                                        fusion_alpha_entropy_sum[c]
                                        / (fusion_alpha_entropy_count[c] + eps)
                                ).item(),
                                global_step=(rnd + 1),
                            )

                        # 6.5 最大权重
                        if fusion_alpha_max_count[c].item() > 0:
                            writer.add_scalar(
                                f"DSNet/Client{self.id}/FusionAlpha/max/{cname}",
                                (
                                        fusion_alpha_max_sum[c]
                                        / (fusion_alpha_max_count[c] + eps)
                                ).item(),
                                global_step=(rnd + 1),
                            )
        local_geo_stats = None
        if bool(getattr(self.args, "dsnet_geo_perturb", 0)):
            logging.info(f"Client {self.id} | collect local geometry stats")
            net = net.cuda()
            local_geo_stats = self._dsnet_collect_local_geo_stats(net)
        net = net.to('cpu')
        local_mod_progress = [0., 0., 0., 0.]

        # FL Methods
        local_aux = {}
        # 如果你还保留 geometry perturb
        local_aux["geo_stats"] = local_geo_stats
        if local_modal_proto_sum is not None:
            local_aux["modal_proto"] = {
                "sum": local_modal_proto_sum,
                "count": local_modal_proto_count,
            }
            local_aux["combo_proto"] = {
                "sum": local_combo_proto_sum,
                "count": local_combo_proto_count,
            }
        else:
            local_aux["modal_proto"] = None
            local_aux["combo_proto"] = None
        local_aux["selected_modal_counter"] = selected_modal_counter
        return net.state_dict(), local_mod_progress, modal_counter, local_aux

    def train(self, rnd, mod_progress_glob_fl, global_proto_dict, global_combo_proto_list, global_combo_counter_list, net, writer, mode):
        mode_dis = torch.tensor([[ 12., 136., 120., 140.],
        [  4.,  16., 148.,  88.],
        [ 44., 156.,  88.,  48.],
        [192., 128., 148.,  84.]])  # 8531
        local_mod_progress = [0., 0., 0., 0.]
        local_mod_count = [1e-8, 1e-8, 1e-8, 1e-8]
        logging.info(f'Client {self.id}')
        torch.set_grad_enabled(True)
        net.train()
        mode.train()
        ##########Setting learning schedule and optimizer
        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)
        train_params = [{'params': net.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}]
        train_mod_params = [{'params': mode.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}]
        self.optimizer = torch.optim.AdamW(train_params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)
        count = 0
        if self.args.sequence:

            # meta_iters = [iter(self.meta_loader[i]) for i in range(15)]
            meta_iters = [
                iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
                for i in range(15)
            ]
            sampler = MetaSampler(
                n_sources=15,
                strategy='fixed',
                groups=[[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11, 12, 13], [14]]
            )
            epoch_fuse_losses = torch.zeros(1).cpu().float()
            epoch_sep_losses = torch.zeros(1).cpu().float()
            epoch_prm_losses = torch.zeros(1).cpu().float()
            epoch_losses = torch.zeros(1).cpu().float()
            epoch_sep_m = torch.zeros(4).cpu().float()
            epoch_mono_losses = torch.zeros(1).cpu().float()
            epoch_kd_losses = torch.zeros(1).cpu().float()
            epoch_proto_losses = torch.zeros(1).cpu().float()
            epoch_mode_losses = torch.zeros(1).cpu().float()
            epoch_sd_losses = torch.zeros(1).cpu().float()
            modal_counter = torch.zeros(4, dtype=torch.float)
            for epoch in range(105):
                tau = 1.0
                count += 1
                step_lr = lr_schedule(self.optimizer, rnd)
                writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd + 1))
                γ = 0.8  # larger->emph multi-modal
                b = time.time()
                meta_mask_value = next(sampler)
                while meta_iters[meta_mask_value] is None:
                    meta_mask_value = next(sampler)
                try:
                    data = next(meta_iters[meta_mask_value])
                except:
                    meta_iters[meta_mask_value] = iter(self.meta_loader[meta_mask_value])
                    data = next(meta_iters[meta_mask_value])
                x, target, mask, name = data
                print(name)
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                net.module.is_training = True
                mode.is_training = True

                sep_loss_m = torch.zeros(4).cuda().float()
                prm_loss = torch.zeros(1).cuda().float()
                fuse_loss = torch.zeros(1).cuda().float()
                fuse_loss_mono = torch.zeros(1).cuda().float()
                kd_loss = torch.zeros(1).cuda().float()
                proto_reg_loss = torch.zeros(1).cuda().float()
                mode_loss = torch.zeros(1).cuda().float()
                sd_loss = torch.zeros(1).cuda().float()
                print(x.size())
                if self.args.mask_type == 'idt':
                    for bs in range(x.size(0)):
                        x_bs = x[bs:bs + 1]
                        mask_bs = mask[bs:bs + 1]
                        target_bs = target[bs:bs + 1]
                        fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(x_bs, mask_bs)
                        modal_counter += mask_bs.squeeze(0).long().cpu()
                        if rnd != 0:
                            flair_proto = global_proto_dict['flair_proto']
                            t1ce_proto = global_proto_dict['t1ce_proto']
                            t1_proto = global_proto_dict['t1_proto']
                            t2_proto = global_proto_dict['t2_proto']
                            proto_list = [flair_proto, t1ce_proto, t1_proto, t2_proto]
                            gt_label_bs = torch.argmax(target_bs, dim=1)
                            # for m in range(4):  # multi-model contrastive loss
                            #     if not bool(mask_bs[0, m].item()):
                            #         continue
                            #     feat_m = sep_feature_bs[m]  # [1,8,D,H,W]
                            #     feat_m_flat = feat_m.permute(0, 2, 3, 4, 1)  # [1,D,H,W,8]
                            #     for c in range(4):
                            #         cls_mask = (gt_label_bs == c)  # [1,D,H,W]
                            #         if cls_mask.sum().item() == 0:
                            #             continue
                            #         # 当前类别的 anchor 特征: [N,8]
                            #         feat_anchor = feat_m_flat[cls_mask]
                            #         feat_anchor = F.normalize(feat_anchor, p=2, dim=1)
                            #         pos_proto_list = []
                            #         neg_proto_list = []
                            #         # 收集所有模态的 prototype
                            #         for m2 in range(4):
                            #             proto_m2 = proto_list[m2].to(feat_m.device, dtype=feat_m.dtype)[:, :, 0,
                            #                        0, 0]  # [4,8]
                            #             proto_m2 = F.normalize(proto_m2, p=2, dim=1)
                            #             # 同类原型 -> 正样本
                            #             pos_proto_list.append(proto_m2[c:c + 1])  # [1,8]
                            #             # 异类原型 -> 负样本
                            #             neg_ids = [k for k in range(4) if k != c]
                            #             neg_proto_list.append(proto_m2[neg_ids])  # [3,8]
                            #         pos_proto = torch.cat(pos_proto_list, dim=0)  # [P,8]
                            #         neg_proto = torch.cat(neg_proto_list, dim=0)  # [Nneg,8]
                            #         all_proto = torch.cat([pos_proto, neg_proto], dim=0)  # [P+Nneg,8]
                            #         # logits: [N_voxel, P+Nneg]
                            #         logits = torch.matmul(feat_anchor, all_proto.t()) / tau
                            #         # 多正样本 InfoNCE
                            #         # 正样本是前 P 列
                            #         pos_logits = logits[:, :pos_proto.size(0)]  # [N_voxel, P]
                            #         log_pos = torch.logsumexp(pos_logits, dim=1)  # [N_voxel]
                            #         log_all = torch.logsumexp(logits, dim=1)  # [N_voxel]
                            #         loss_c = -(log_pos - log_all).mean()
                            #         proto_reg_loss += loss_c

                            for m in range(4):
                                if not bool(mask_bs[0, m].item()):
                                    continue
                                feat_m = sep_feature_bs[m]  # [1,8,D,H,W]
                                pred_m = sep_preds_bs[m]  # [1,4,D,H,W]
                                pred_label_m = torch.argmax(pred_m, dim=1)
                                # 当前模态原型: [4,8,1,1,1] -> [4,8]
                                proto_m = proto_list[m].to(feat_m.device, dtype=feat_m.dtype)[:, :, 0, 0, 0]
                                proto_m = F.normalize(proto_m, p=2, dim=1)  # 先归一化原型
                                # feat拉平为 [N_all, 8]
                                feat_m_flat = feat_m.permute(0, 2, 3, 4, 1)  # [1,D,H,W,8]
                                for c in range(4):
                                    # correct_cls_mask = ((gt_label_bs == c) & (pred_label_m == c))  # [1,D,H,W]
                                    correct_cls_mask = (gt_label_bs == c)
                                    if correct_cls_mask.sum().item() == 0:
                                        continue
                                    feat_correct = feat_m_flat[correct_cls_mask]
                                    feat_correct = F.normalize(feat_correct, p=2, dim=1)

                                    # contrastive learning
                                    logits = torch.matmul(feat_correct, proto_m.t()) / tau
                                    # 正确类别标签全是c
                                    labels = torch.full(
                                        (feat_correct.size(0),),
                                        fill_value=c,
                                        dtype=torch.long,
                                        device=feat_correct.device
                                    )
                                    # prototype contrastive loss
                                    loss_c = F.cross_entropy(logits, labels, reduction='sum')
                                    proto_reg_loss += loss_c/feat_correct.size(0)

                                    # # pure align
                                    # proto_c = proto_m[c].unsqueeze(0).expand_as(feat_correct)
                                    # sim = F.cosine_similarity(feat_correct, proto_c, dim=1)  # [N]
                                    # # ---------- 原型正则损失 ----------
                                    # # L1 version: |1 - sim|
                                    # loss_c = torch.abs(1.0 - sim).sum()
                                    # # L2 version: (1 - sim)^2
                                    # # loss_c = ((1.0 - sim) ** 2).sum()
                                    # proto_reg_loss += loss_c / sim.numel()

                        # mixup
                        sep_teacher_list = []
                        q_list = []
                        num = 0
                        for mod_teacher in sep_preds_bs:
                            if mod_teacher is not 0:
                                num += 1
                                sep_teacher_list.append(mod_teacher)
                                pred_label = torch.argmax(mod_teacher, dim=1)
                                one_hot = F.one_hot(pred_label, num_classes=4)
                                one_hot = one_hot.permute(0, 4, 1, 2, 3).float()
                                q_list.append(one_hot)
                        # avgkd new
                        fused, n_mask, m_mask, o_mask = fuse_predictions(target_bs, sep_teacher_list, q_list)

                        # avgkd old
                        # stacked = torch.stack(sep_teacher_list, dim=0)
                        # fused = stacked.mean(dim=0)

                        teacher_prob = fused.detach()
                        kl_full = F.kl_div(kd_pred, teacher_prob, reduction='none')  # (B,C,D,H,W)
                        kl_per_voxel = kl_full.sum(dim=1)
                        kd_loss += kl_per_voxel.mean()

                        ###Loss compute
                        fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                           num_cls=self.num_cls)
                        fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)
                        # fuse_loss += fuse_cross_loss + fuse_dice_loss

                        # mode loss
                        logits = mode(x5_inter)  # [B, 4]
                        criterion = LogitAdjust_Multilabel(cls_num_list=mode_dis[self.id],
                                                           num=mode_dis[self.id].sum().item())
                        logits = torch.sigmoid(logits).cuda()
                        mode_loss += criterion(logits, mask_bs.float())

                        for j, sep_pred in enumerate(sep_preds_bs):
                            if mask[bs, j]:
                                sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                  num_cls=self.num_cls) + criterions.dice_loss(
                                    sep_pred, target_bs, num_cls=self.num_cls)

                        weight_prm = 1.0
                        for prm_pred in prm_preds_bs:
                            weight_prm /= 2.0
                            prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                       num_cls=self.num_cls) + criterions.dice_loss(
                                prm_pred, target_bs, num_cls=self.num_cls))

                        if torch.sum(mask_bs).item() > 1:
                            fuse_loss += fuse_cross_loss + fuse_dice_loss
                            print(fuse_loss)
                            # mask_bs_mono = self.make_subset_mask(mask_bs)
                            mask_bs_mono, d_all, drop_prob = self.make_subset_mask_by_d(mask_bs, fuse_pred_bs,
                                                                                        sep_preds_bs, target_bs,
                                                                                        use_fg_only=True, gamma=5.0)
                            logging.info(f"mask_bs      =    {mask_bs.int()}", )
                            logging.info(f"d_all        =    {d_all}")
                            logging.info(f"drop_prob    =    {drop_prob}")
                            logging.info(f"mask_bs_mono =    {mask_bs_mono.int()}")
                            modal_counter += mask_bs_mono.squeeze(0).long().cpu()
                            changed = (mask_bs_mono != mask_bs).nonzero(as_tuple=False)
                            fuse_pred_bs_mono, sep_preds_bs2, prm_preds_bs_mono, kd_pred2, sep_logits2, fuse_logits, sep_feature_bs, x5_inter_2, multi_feature_bs = net(
                                x_bs, mask_bs_mono)
                            fuse_cross_loss_mono = criterions.softmax_weighted_loss(fuse_pred_bs_mono, target_bs,
                                                                                    num_cls=self.num_cls)
                            fuse_dice_loss_mono = criterions.dice_loss(fuse_pred_bs_mono, target_bs,
                                                                       num_cls=self.num_cls)

                            if sep_loss_m[mask_bs.squeeze(0).bool()].min() > fuse_loss:  # good sample
                                # self distill
                                teacher_prob2 = fuse_pred_bs.detach()
                                sd = F.kl_div(kd_pred2, teacher_prob2, reduction='none')  # (B,C,D,H,W)
                                sd_per_voxel = sd.sum(dim=1)
                                sd_loss += sd_per_voxel.mean()
                            # # mono old
                            fuse_loss_mono += torch.relu(
                                (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + γ)

                            # mono new
                            # fuse_loss_mono += torch.relu(
                            #             (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + mod_progress_glob_fl[changed[:, 1].item()])
                            # mode loss
                            logits_2 = mode(x5_inter_2)  # [B, 4]
                            logits_2 = torch.sigmoid(logits_2).cuda()
                            mode_loss += criterion(logits_2, mask_bs_mono.float())
                            fuse_loss += fuse_cross_loss_mono + fuse_dice_loss_mono
                            local_mod_progress[changed[:, 1].item()] += (
                                    (fuse_cross_loss_mono + fuse_dice_loss_mono) - (
                                    fuse_cross_loss + fuse_dice_loss)).item()
                            local_mod_count[changed[:, 1].item()] += 1.
                            modal_counter[changed[:, 1].item()] += 1.
                        else:
                            fuse_loss += fuse_cross_loss + fuse_dice_loss
                        if torch.sum(mask_bs).item() > 1:
                            weight_prm = 1.0
                            for prm_pred in prm_preds_bs_mono:
                                weight_prm /= 2.0
                                prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                           num_cls=self.num_cls) + criterions.dice_loss(
                                    prm_pred, target_bs, num_cls=self.num_cls))

                else:
                    if torch.sum(mask).item() > 1:
                        mask_bs_mono = self.make_subset_mask(mask)
                        fuse_pred_bs_mono, _, _, kd_pred, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(x, mask_bs_mono)
                    fuse_pred, sep_preds, prm_preds, kd_pred, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(x, mask)
                    ###Loss compute
                    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_dice_loss = criterions.dice_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_loss += fuse_cross_loss + fuse_dice_loss

                    if torch.sum(mask).item() > 1:
                        fuse_cross_loss_mono = criterions.softmax_weighted_loss(fuse_pred_bs_mono, target,
                                                                                num_cls=self.num_cls)
                        fuse_dice_loss_mono = criterions.dice_loss(fuse_pred_bs_mono, target, num_cls=self.num_cls)
                        fuse_loss_mono += torch.relu(
                            (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + γ)

                    for j, sep_pred in enumerate(sep_preds):
                        if type(sep_pred) is not int:
                            sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target,
                                                                              num_cls=self.num_cls) + criterions.dice_loss(
                                sep_pred, target, num_cls=self.num_cls)
                    weight_prm = 1.0
                    for prm_pred in prm_preds:
                        weight_prm /= 2.0
                        prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target,
                                                                                   num_cls=self.num_cls) + criterions.dice_loss(
                            prm_pred, target, num_cls=self.num_cls))
                sep_loss = sep_loss_m.sum()
                if epoch < self.args.region_fusion_start_epoch:
                    loss = fuse_loss * 0.0 + sep_loss + prm_loss * 0.0
                else:
                    loss = fuse_loss + sep_loss + prm_loss + 0.0 * fuse_loss_mono + kd_loss + 0.0 * proto_reg_loss + 0.0 * mode_loss + sd_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_losses += (loss / 105).detach().cpu()
                epoch_fuse_losses += (fuse_loss / 105).detach().cpu()
                epoch_prm_losses += (prm_loss / 105).detach().cpu()
                epoch_sep_losses += (sep_loss / 105).detach().cpu()
                epoch_sep_m += (sep_loss_m / 105).detach().cpu()
                epoch_mono_losses += (fuse_loss_mono / 105).detach().cpu()
                epoch_kd_losses += (kd_loss / 105).detach().cpu()
                epoch_proto_losses += (proto_reg_loss / 105).detach().cpu()
                epoch_mode_losses += (mode_loss / 105).detach().cpu()
                epoch_sd_losses += (sd_loss / 105).detach().cpu()

                msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format((rnd + 1), self.args.num_epochs, count,
                                                                      105, loss.item())
                msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, '.format(fuse_loss.item(), prm_loss.item())
                msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                msg += 'mono_loss:{:.4f}, '.format(fuse_loss_mono.item())
                msg += 'kd_loss:{:.4f}, '.format(kd_loss.item())
                msg += 'proto_loss:{:.4f}, '.format(proto_reg_loss.item())
                msg += 'mode_loss:{:.4f}, '.format(mode_loss.item())
                msg += 'sd_loss:{:.4f}, '.format(sd_loss.item())
                msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(sep_loss_m[0].item(), sep_loss_m[1].item(),
                                                                       sep_loss_m[2].item(), sep_loss_m[3].item())
                logging.info(msg)
            b_train = time.time()
            logging.info('train time per epoch: {}'.format(b_train - b))

            writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_mono_losses_{self.id}', epoch_mono_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_kd_losses_{self.id}', epoch_kd_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_proto_losses_{self.id}', epoch_proto_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_mode_losses_{self.id}', epoch_mode_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_sd_losses_{self.id}', epoch_sd_losses.item(), global_step=(rnd + 1))

            for m in range(4):
                writer.add_scalar('sep_m{}_{}'.format(m, self.id), epoch_sep_m[m].item(), global_step=(rnd + 1))

            # =========================================================
            # 统计 15 种模态组合下，每个类别的融合类原型
            # combo_proto_list[combo_idx][c]: [8,1,1,1]
            # combo_counter_list[combo_idx][c]: voxel 数
            # =========================================================
            feat_dim = 8
            num_combos = 15
            num_classes = 4

            combo_proto_list = [
                [torch.zeros(feat_dim, 1, 1, 1) for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            combo_counter_list = [
                [0 for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            combo_prob_vec_list = [
                [torch.zeros(num_classes) for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            combo_prob_counter_list = [
                [0 for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            # cal loc_protos using correctly predicted voxels only
            flair_counter = torch.zeros(4, dtype=torch.float, device='cpu')  # 每类“预测正确体素”总数
            t1ce_counter = torch.zeros(4, dtype=torch.float, device='cpu')
            t1_counter = torch.zeros(4, dtype=torch.float, device='cpu')
            t2_counter = torch.zeros(4, dtype=torch.float, device='cpu')

            flair_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')  # [cls,C,1,1,1]
            t1ce_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')
            t1_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')
            t2_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')
            prob_vec_list = [[torch.zeros(4) for _ in range(4)] for _ in range(4)]
            prob_counter_list = [[0 for _ in range(4)] for _ in range(4)]

            proto_list = [flair_proto, t1ce_proto, t1_proto, t2_proto]
            counter_list = [flair_counter, t1ce_counter, t1_counter, t2_counter]
            iter_per_epoch = len(self.ldr_train)
            train_iter = iter(self.ldr_train)
            for i in range(iter_per_epoch):
                try:
                    data = next(train_iter)
                except:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)

                x, target, mask, name = data
                # logging.info(name)
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)  # [B,4,80,80,80] one-hot
                mask = mask.cuda(non_blocking=True)  # [B,4] bool

                for bs in range(x.size(0)):
                    x_bs = x[bs:bs + 1]
                    mask_bs = mask[bs:bs + 1]
                    target_bs = target[bs:bs + 1]
                    combo_id, combo_idx = mask_to_combo_idx(mask_bs)
                    fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                        x_bs, mask_bs
                    )
                    gt_label_bs = torch.argmax(target_bs, dim=1)
                    # fuse feature
                    for c in range(num_classes):
                        cls_mask = (gt_label_bs == c).float().unsqueeze(1)  # [1,1,D,H,W]
                        voxel_num = cls_mask.sum().item()
                        if voxel_num == 0:
                            continue
                        cls_feat_sum = (multi_feature_bs * cls_mask).sum(dim=(0, 2, 3, 4))  # [8]
                        combo_proto_list[combo_idx][c] += cls_feat_sum.detach().cpu().view(feat_dim, 1, 1, 1)
                        combo_counter_list[combo_idx][c] += voxel_num

                        prob_sum = (fuse_pred_bs * cls_mask).sum(dim=(0, 2, 3, 4))  # [4]
                        combo_prob_vec_list[combo_idx][c] += prob_sum.detach().cpu()
                        combo_prob_counter_list[combo_idx][c] += voxel_num
                    # sep feature
                    for m in range(4):
                        if not bool(mask_bs[0, m].item()):
                            continue
                        feat_m = sep_feature_bs[m]  # [1,8,D,H,W]
                        pred_m = sep_preds_bs[m]  # [1,4,D,H,W] softmax output
                        pred_label_m = torch.argmax(pred_m, dim=1)
                        for c in range(4):
                            # 仅保留“GT为c且预测也为c”的正确体素
                            # correct_cls_mask = ((gt_label_bs == c) & (pred_label_m == c)).float().unsqueeze(
                            #     1)  # [1,1,D,H,W]
                            correct_cls_mask = (gt_label_bs == c).float().unsqueeze(1)
                            voxel_num = correct_cls_mask.sum().item()
                            if voxel_num == 0:
                                continue
                            cls_feat_sum = (feat_m * correct_cls_mask).sum(dim=(0, 2, 3, 4))  # [8]
                            proto_list[m][c] += cls_feat_sum.detach().cpu().view(8, 1, 1, 1)
                            counter_list[m][c] += voxel_num
                            prob_sum = (pred_m * correct_cls_mask).sum(dim=(0, 2, 3, 4))  # [4]
                            prob_vec_list[m][c] += prob_sum.detach().cpu()
                            prob_counter_list[m][c] += voxel_num
            # sep avg
            for m in range(4):
                for c in range(4):
                    if counter_list[m][c] > 0:
                        proto_list[m][c] /= counter_list[m][c]
                        prob_vec_list[m][c] /= prob_counter_list[m][c]
            for m in range(4):
                for c in range(4):
                    if prob_counter_list[m][c] > 0:
                        vec = prob_vec_list[m][c].tolist()
                        logging.info(
                            f"[AvgProb] modality={m}, gt_class={c}, "
                            f"p0={vec[0]:.4f}, p1={vec[1]:.4f}, p2={vec[2]:.4f}, p3={vec[3]:.4f}"
                        )
                        writer.add_scalar(f"Client{self.id}/AvgProb/modality_{m}/gt_{c}", vec[c],
                                          global_step=(rnd + 1))
                    else:
                        logging.info(f"[AvgProb] modality={m}, gt_class={c}, empty")
            # fuse avg
            for combo_idx in range(num_combos):
                for c in range(num_classes):
                    if combo_counter_list[combo_idx][c] > 0:
                        combo_proto_list[combo_idx][c] /= combo_counter_list[combo_idx][c]
                        combo_prob_vec_list[combo_idx][c] /= combo_prob_counter_list[combo_idx][c]
            for combo_idx in range(num_combos):
                combo_id = combo_idx + 1
                combo_bits = format(combo_id, "04b")
                for c in range(num_classes):
                    if combo_prob_counter_list[combo_idx][c] > 0:
                        vec = combo_prob_vec_list[combo_idx][c].tolist()
                        logging.info(
                            f"[FuseAvgProb] combo={combo_bits}, gt_class={c}, "
                            f"p0={vec[0]:.4f}, p1={vec[1]:.4f}, p2={vec[2]:.4f}, p3={vec[3]:.4f}"
                        )
                        writer.add_scalar(
                            f"Client{self.id}/FuseAvgProb/combo_{combo_bits}/gt_{c}",
                            vec[c],
                            global_step=(rnd + 1)
                        )
                    else:
                        logging.info(f"[FuseAvgProb] combo={combo_bits}, gt_class={c}, empty")

        else:
            # cal each combine avg value
            # 15 维向量：累计和 / 计数
            combo_metric_sum = torch.zeros(15, dtype=torch.float64)
            combo_metric_count = torch.zeros(15, dtype=torch.long)
            net.eval()
            meta_iters = [
                iter(self.meta_loader[i]) if self.meta_loader[i] is not None else None
                for i in range(15)
            ]
            sampler = MetaSampler(
                n_sources=15,
                strategy='fixed',
                groups=[[0, 1, 2, 3], [4, 5, 6, 7, 8, 9], [10, 11, 12, 13], [14]]
            )
            net.module.is_training = True
            mode.is_training = True
            for _ in range(50):
                meta_mask_value = next(sampler)
                while meta_iters[meta_mask_value] is None:
                    meta_mask_value = next(sampler)
                try:
                    data = next(meta_iters[meta_mask_value])
                except:
                    meta_iters[meta_mask_value] = iter(self.meta_loader[meta_mask_value])
                    data = next(meta_iters[meta_mask_value])
                x, target, mask, name = data
                for bs in range(x.size(0)):
                    sl = torch.zeros(4).cuda().float()
                    x_bs = x[bs:bs + 1]
                    mask_bs = mask[bs:bs + 1]
                    target_bs = target[bs:bs + 1].cuda()
                    combo_id, combo_idx = mask_to_combo_idx(mask_bs)
                    fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x_bs, mask_bs)
                    ###Loss compute
                    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                       num_cls=self.num_cls)
                    fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)
                    fl = fuse_cross_loss + fuse_dice_loss
                    for j, sep_pred in enumerate(sep_preds_bs):
                        if mask[bs, j]:
                            sl[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                      num_cls=self.num_cls) + criterions.dice_loss(
                                sep_pred, target_bs, num_cls=self.num_cls)
                    min_sep_loss = sl.min()
                    max_sep_loss = sl.max()
                    # -----------------------------
                    # 3) 计算当前样本指标 a
                    # a = (fuse_loss - min_sep_loss) + max_sep_loss
                    # -----------------------------
                    if torch.sum(mask_bs).item() > 1:
                        # a_sample = (fl - min_sep_loss) + max_sep_loss
                        a_sample = (fl - max_sep_loss) + min_sep_loss
                    else:
                        a_sample = fl
                    combo_metric_sum[combo_idx] += a_sample.detach().cpu().double().item()
                    combo_metric_count[combo_idx] += 1
            # ==================================================
            # 最后求平均，得到 15 维向量 a_vec
            # ==================================================
            a_vec = torch.zeros(15, dtype=torch.float64)
            for j in range(15):
                if combo_metric_count[j] > 0:
                    a_vec[j] = combo_metric_sum[j] / combo_metric_count[j]
                else:
                    a_vec[j] = 0.0
            logging.info("==========================================")
            logging.info("15-combination average metric vector a_vec")
            logging.info("Definition: a = (fuse_loss - min_sep_loss) + max_sep_loss")
            logging.info("==========================================")
            for j in range(15):
                combo_id = j + 1
                combo_bits = format(combo_id, "04b")
                logging.info(
                    f"[ComboMetric] combo_id={combo_id:02d}, combo_bits={combo_bits}, "
                    f"count={int(combo_metric_count[j].item())}, a={a_vec[j].item():.6f}"
                )
                writer.add_scalar(
                    f"Client{self.id}/ComboMetric/{combo_bits}",
                    a_vec[j].item(),
                    global_step=(rnd + 1)
                )
            logging.info(f"a_vec = {[round(v.item(), 6) for v in a_vec]}")

            iter_per_epoch = len(self.ldr_train)
            train_iter = iter(self.ldr_train)
            modal_counter = torch.zeros(4, dtype=torch.float)
            for epoch in range(self.args.local_ep):
                weight = [0, 0, 0, 0]   # balance each mod group[1种，2种，3种，4种]
                step_lr = lr_schedule(self.optimizer, rnd)
                writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd+1))
                epoch_fuse_losses = torch.zeros(1).cpu().float()
                epoch_sep_losses = torch.zeros(1).cpu().float()
                epoch_prm_losses = torch.zeros(1).cpu().float()
                epoch_losses = torch.zeros(1).cpu().float()
                epoch_sep_m = torch.zeros(4).cpu().float()
                epoch_mono_losses = torch.zeros(1).cpu().float()
                epoch_kd_losses = torch.zeros(1).cpu().float()
                epoch_sd_losses = torch.zeros(1).cpu().float()
                epoch_proto_losses = torch.zeros(1).cpu().float()
                epoch_mode_losses = torch.zeros(1).cpu().float()
                γ = 0.8  # larger->emph multi-modal
                b = time.time()
                for i in range(iter_per_epoch):
                    count += 1
                    ###Data load
                    try:
                        data = next(train_iter)
                    except:
                        train_iter = iter(self.ldr_train)
                        data = next(train_iter)
                    x, target, mask, name = data
                    x = x.cuda(non_blocking=True)
                    target = target.cuda(non_blocking=True)
                    mask = mask.cuda(non_blocking=True)
                    net.module.is_training = True
                    mode.is_training = True

                    sep_loss_m = torch.zeros(4).cuda().float()
                    prm_loss = torch.zeros(1).cuda().float()
                    fuse_loss = torch.zeros(1).cuda().float()
                    fuse_loss_mono = torch.zeros(1).cuda().float()
                    kd_loss = torch.zeros(1).cuda().float()
                    sd_loss = torch.zeros(1).cuda().float()
                    proto_reg_loss = torch.zeros(1).cuda().float()
                    mode_loss = torch.zeros(1).cuda().float()
                    print(x.size())
                    if self.args.mask_type == 'idt':
                        if rnd < 0:   # single
                            for bs in range(x.size(0)):
                                x_bs = x[bs:bs + 1]
                                mask_bs = mask[bs:bs + 1]
                                target_bs = target[bs:bs + 1]
                                modal_counter += mask_bs.squeeze(0).long().cpu()
                                # 找到 True 的索引
                                true_indices = torch.nonzero(mask, as_tuple=False)
                                # 为每个 True 生成独立 mask
                                separate_masks = []
                                for idx in true_indices:
                                    new_mask = torch.zeros_like(mask, dtype=torch.bool)
                                    new_mask[idx[0], idx[1]] = True
                                    separate_masks.append(new_mask)
                                for mod_mask in separate_masks:
                                    fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(
                                        x_bs,
                                        mod_mask)
                                    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                                       num_cls=self.num_cls)
                                    fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)
                                    fuse_loss += fuse_cross_loss + fuse_dice_loss
                                    for j, sep_pred in enumerate(sep_preds_bs):
                                        if mod_mask[bs, j]:
                                            sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                              num_cls=self.num_cls) + criterions.dice_loss(
                                                sep_pred, target_bs, num_cls=self.num_cls)
                                    weight_prm = 1.0
                                    for prm_pred in prm_preds_bs:
                                        weight_prm /= 2.0
                                        prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                                   num_cls=self.num_cls) + criterions.dice_loss(
                                            prm_pred, target_bs, num_cls=self.num_cls))
                        else:   # normal
                            # # freeze encoder
                            # for name, param in net.named_parameters():
                            #     if name.startswith("module.flair_"):
                            #         param.requires_grad = False
                            #     if name.startswith("module.t1ce_"):
                            #         param.requires_grad = False
                            #     if name.startswith("module.t1_"):
                            #         param.requires_grad = False
                            #     if name.startswith("module.t2_"):
                            #         param.requires_grad = False
                            # train_params = [{'params': filter(lambda p: p.requires_grad, net.parameters()), 'lr': self.args.lr,
                            #                  'weight_decay': self.args.weight_decay}]
                            # self.optimizer = torch.optim.AdamW(train_params, betas=(0.9, 0.999), eps=1e-08,
                            #                                    amsgrad=True)
                            # step_lr = lr_schedule(self.optimizer, rnd)

                            tau = 1.0
                            eps = 1e-6
                            lambda_w = 0.5  # 权重摆动幅度，范围会是 [1-lambda_w, 1+lambda_w]
                            fli = 2.0  # sigmoid斜率，越大越敏感
                            for bs in range(x.size(0)):
                                x_bs = x[bs:bs + 1]
                                mask_bs = mask[bs:bs + 1]
                                target_bs = target[bs:bs + 1]
                                fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(x_bs, mask_bs)

                                b = compute_sample_b(fuse_pred_bs, sep_preds_bs, target_bs, mask_bs)
                                combo_id, combo_idx = mask_to_combo_idx(mask_bs)
                                a_c = float(a_vec[combo_idx].item())
                                # 如果这个组合没有统计到样本，或均值太小，直接不给权重
                                if a_c == 0:
                                    weight = torch.tensor(1.0, device=x_bs.device)
                                else:
                                    z = (b - a_c) / (a_c + eps)
                                    # 更稳版本：sigmoid 映射到 [1-lambda_w, 1+lambda_w]
                                    # w = 1 + lambda_w * (2*sigmoid(tau*z)-1)
                                    z_tensor = torch.tensor(z, dtype=torch.float32, device=x_bs.device)
                                    weight = 1.0 + lambda_w * (2.0 * torch.sigmoid(fli * z_tensor) - 1.0)
                                logging.info(f'weight:{weight}')

                                modal_counter += mask_bs.squeeze(0).long().cpu()
                                if rnd != 0:
                                    flair_proto = global_proto_dict['flair_proto']
                                    t1ce_proto = global_proto_dict['t1ce_proto']
                                    t1_proto = global_proto_dict['t1_proto']
                                    t2_proto = global_proto_dict['t2_proto']
                                    proto_list = [flair_proto, t1ce_proto, t1_proto, t2_proto]
                                    gt_label_bs = torch.argmax(target_bs, dim=1)
                                    # for m in range(4):  # multi-model contrastive loss
                                    #     if not bool(mask_bs[0, m].item()):
                                    #         continue
                                    #     feat_m = sep_feature_bs[m]  # [1,8,D,H,W]
                                    #     feat_m_flat = feat_m.permute(0, 2, 3, 4, 1)  # [1,D,H,W,8]
                                    #     for c in range(4):
                                    #         cls_mask = (gt_label_bs == c)  # [1,D,H,W]
                                    #         if cls_mask.sum().item() == 0:
                                    #             continue
                                    #         # 当前类别的 anchor 特征: [N,8]
                                    #         feat_anchor = feat_m_flat[cls_mask]
                                    #         feat_anchor = F.normalize(feat_anchor, p=2, dim=1)
                                    #         pos_proto_list = []
                                    #         neg_proto_list = []
                                    #         # 收集所有模态的 prototype
                                    #         for m2 in range(4):
                                    #             proto_m2 = proto_list[m2].to(feat_m.device, dtype=feat_m.dtype)[:, :, 0,
                                    #                        0, 0]  # [4,8]
                                    #             proto_m2 = F.normalize(proto_m2, p=2, dim=1)
                                    #             # 同类原型 -> 正样本
                                    #             pos_proto_list.append(proto_m2[c:c + 1])  # [1,8]
                                    #             # 异类原型 -> 负样本
                                    #             neg_ids = [k for k in range(4) if k != c]
                                    #             neg_proto_list.append(proto_m2[neg_ids])  # [3,8]
                                    #         pos_proto = torch.cat(pos_proto_list, dim=0)  # [P,8]
                                    #         neg_proto = torch.cat(neg_proto_list, dim=0)  # [Nneg,8]
                                    #         all_proto = torch.cat([pos_proto, neg_proto], dim=0)  # [P+Nneg,8]
                                    #         # logits: [N_voxel, P+Nneg]
                                    #         logits = torch.matmul(feat_anchor, all_proto.t()) / tau
                                    #         # 多正样本 InfoNCE
                                    #         # 正样本是前 P 列
                                    #         pos_logits = logits[:, :pos_proto.size(0)]  # [N_voxel, P]
                                    #         log_pos = torch.logsumexp(pos_logits, dim=1)  # [N_voxel]
                                    #         log_all = torch.logsumexp(logits, dim=1)  # [N_voxel]
                                    #         loss_c = -(log_pos - log_all).mean()
                                    #         proto_reg_loss += loss_c

                                    for m in range(4):
                                        if not bool(mask_bs[0, m].item()):
                                            continue
                                        feat_m = sep_feature_bs[m]  # [1,8,D,H,W]
                                        pred_m = sep_preds_bs[m]  # [1,4,D,H,W]
                                        pred_label_m = torch.argmax(pred_m, dim=1)
                                        # 当前模态原型: [4,8,1,1,1] -> [4,8]
                                        proto_m = proto_list[m].to(feat_m.device, dtype=feat_m.dtype)[:, :, 0, 0, 0]
                                        proto_m = F.normalize(proto_m, p=2, dim=1)  # 先归一化原型
                                        # feat拉平为 [N_all, 8]
                                        feat_m_flat = feat_m.permute(0, 2, 3, 4, 1)  # [1,D,H,W,8]
                                        for c in range(4):
                                            # correct_cls_mask = ((gt_label_bs == c) & (pred_label_m == c))  # [1,D,H,W]
                                            correct_cls_mask = (gt_label_bs == c)
                                            if correct_cls_mask.sum().item() == 0:
                                                continue
                                            feat_correct = feat_m_flat[correct_cls_mask]
                                            feat_correct = F.normalize(feat_correct, p=2, dim=1)

                                            # contrastive learning
                                            logits = torch.matmul(feat_correct, proto_m.t()) / tau
                                            # 正确类别标签全是c
                                            labels = torch.full(
                                                (feat_correct.size(0),),
                                                fill_value=c,
                                                dtype=torch.long,
                                                device=feat_correct.device
                                            )
                                            # prototype contrastive loss
                                            loss_c = F.cross_entropy(logits, labels, reduction='sum')
                                            proto_reg_loss += loss_c/feat_correct.size(0)

                                            # # pure align
                                            # proto_c = proto_m[c].unsqueeze(0).expand_as(feat_correct)
                                            # sim = F.cosine_similarity(feat_correct, proto_c, dim=1)  # [N]
                                            # # ---------- 原型正则损失 ----------
                                            # # L1 version: |1 - sim|
                                            # loss_c = torch.abs(1.0 - sim).sum()
                                            # # L2 version: (1 - sim)^2
                                            # # loss_c = ((1.0 - sim) ** 2).sum()
                                            # proto_reg_loss += loss_c/sim.numel()
                                # mixup
                                sep_teacher_list = []
                                q_list = []
                                num = 0
                                for mod_teacher in sep_preds_bs:
                                    if mod_teacher is not 0:
                                        num += 1
                                        sep_teacher_list.append(mod_teacher)
                                        pred_label = torch.argmax(mod_teacher, dim=1)
                                        one_hot = F.one_hot(pred_label, num_classes=4)
                                        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()
                                        q_list.append(one_hot)
                                # avgkd new
                                fused, n_mask, m_mask, o_mask = fuse_predictions(target_bs, sep_teacher_list, q_list)
                                # visualize_fusion_regions(target_bs, n_mask, m_mask, o_mask, save_path="fusion_vis.png", gt_save_path="gt.png")
                                # input()

                                # avgkd old
                                # stacked = torch.stack(sep_teacher_list, dim=0)
                                # fused = stacked.mean(dim=0)

                                teacher_prob = fused.detach()
                                kl_full = F.kl_div(kd_pred, teacher_prob, reduction='none')  # (B,C,D,H,W)
                                kl_per_voxel = kl_full.sum(dim=1)
                                # 只强调非全对区域：m_mask + o_mask
                                hard_mask = (~n_mask).float()  # [B,D,H,W]
                                denom = hard_mask.sum().clamp_min(1.0)
                                kd_loss += (kl_per_voxel * hard_mask).sum() / denom
                                # # 都强调
                                # kd_loss += kl_per_voxel.mean()

                                ###Loss compute
                                fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                                   num_cls=self.num_cls)
                                fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)
                                # fuse_loss += fuse_cross_loss + fuse_dice_loss

                                # mode loss
                                logits = mode(x5_inter)  # [B, 4]
                                criterion = LogitAdjust_Multilabel(cls_num_list=mode_dis[self.id], num=mode_dis[self.id].sum().item())
                                logits = torch.sigmoid(logits).cuda()
                                mode_loss += criterion(logits, mask_bs.float())

                                for j, sep_pred in enumerate(sep_preds_bs):
                                    if mask[bs, j]:
                                        sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                          num_cls=self.num_cls) + criterions.dice_loss(
                                            sep_pred, target_bs, num_cls=self.num_cls)

                                weight_prm = 1.0
                                for prm_pred in prm_preds_bs:
                                    weight_prm /= 2.0
                                    prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                               num_cls=self.num_cls) + criterions.dice_loss(
                                        prm_pred, target_bs, num_cls=self.num_cls))

                                if torch.sum(mask_bs).item() > 1:
                                    fuse_loss += fuse_cross_loss + fuse_dice_loss
                                    print(fuse_loss)
                                    # mask_bs_mono = self.make_subset_mask(mask_bs)
                                    mask_bs_mono, d_all, drop_prob = self.make_subset_mask_by_d(mask_bs, fuse_pred_bs, sep_preds_bs, target_bs, use_fg_only=False, gamma=5.0)
                                    logging.info(f"mask_bs      =    {mask_bs.int()}", )
                                    logging.info(f"d_all        =    {d_all}")
                                    logging.info(f"drop_prob    =    {drop_prob}")
                                    logging.info(f"mask_bs_mono =    {mask_bs_mono.int()}")
                                    # mask_bs_mono = self.make_subset_mask_by_min_sep_loss(mask_bs, sep_loss_m)
                                    modal_counter += mask_bs_mono.squeeze(0).long().cpu()
                                    changed = (mask_bs_mono != mask_bs).nonzero(as_tuple=False)
                                    fuse_pred_bs_mono, sep_preds_bs2, prm_preds_bs_mono, kd_pred2, sep_logits2, fuse_logits2, sep_feature_bs, x5_inter_2, multi_feature_bs = net(x_bs, mask_bs_mono)
                                    fuse_cross_loss_mono = criterions.softmax_weighted_loss(fuse_pred_bs_mono, target_bs,
                                                                                            num_cls=self.num_cls)
                                    fuse_dice_loss_mono = criterions.dice_loss(fuse_pred_bs_mono, target_bs,
                                                                               num_cls=self.num_cls)

                                    if sep_loss_m[mask_bs.squeeze(0).bool()].min() > fuse_loss:  # good sample
                                        # self distill
                                        T = 1.0
                                        teacher_prob2 = fuse_logits.clone().detach()
                                        self.softmax = nn.Softmax(dim=1)
                                        teacher_prob2 = self.softmax(teacher_prob2 / T)
                                        stud = F.log_softmax(fuse_logits2 / T, dim=1)
                                        sd = F.kl_div(stud, teacher_prob2, reduction='none')  # (B,C,D,H,W)
                                        sd_per_voxel = sd.sum(dim=1)
                                        sd_loss += sd_per_voxel.mean() * (T * T)
                                    # # mono old
                                    fuse_loss_mono += torch.relu(
                                        (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + γ)

                                    # mono new
                                    # fuse_loss_mono += torch.relu(
                                    #             (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + mod_progress_glob_fl[changed[:, 1].item()])
                                    # mode loss
                                    logits_2 = mode(x5_inter_2)  # [B, 4]
                                    logits_2 = torch.sigmoid(logits_2).cuda()
                                    mode_loss += criterion(logits_2, mask_bs_mono.float())
                                    fuse_loss += fuse_cross_loss_mono + fuse_dice_loss_mono
                                    local_mod_progress[changed[:, 1].item()] += (
                                                (fuse_cross_loss_mono + fuse_dice_loss_mono) - (
                                                    fuse_cross_loss + fuse_dice_loss)).item()
                                    # local_mod_count[changed[:, 1].item()] += 1.
                                    # modal_counter[changed[:, 1].item()] += 1.
                                else:
                                    fuse_loss += fuse_cross_loss + fuse_dice_loss
                                if torch.sum(mask_bs).item() > 1:
                                    weight_prm = 1.0
                                    for prm_pred in prm_preds_bs_mono:
                                        weight_prm /= 2.0
                                        prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                                   num_cls=self.num_cls) + criterions.dice_loss(
                                            prm_pred, target_bs, num_cls=self.num_cls))
                    else:
                        # if torch.sum(mask).item() > 1:
                        #     mask_bs_mono = self.make_subset_mask(mask)
                        #     fuse_pred_bs_mono, _, _, kd_pred, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(x, mask_bs_mono)
                        fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(x, mask)
                        modal_counter += mask.squeeze(0).long().cpu()
                        # mixup
                        sep_teacher_list = []
                        q_list = []
                        num = 0
                        for mod_teacher in sep_preds_bs:
                            if mod_teacher is not 0:
                                num += 1
                                sep_teacher_list.append(mod_teacher)
                                pred_label = torch.argmax(mod_teacher, dim=1)
                                one_hot = F.one_hot(pred_label, num_classes=4)
                                one_hot = one_hot.permute(0, 4, 1, 2, 3).float()
                                q_list.append(one_hot)
                        # avgkd new
                        fused, n_mask, m_mask, o_mask = fuse_predictions(target, sep_teacher_list, q_list)

                        # avgkd old
                        # stacked = torch.stack(sep_teacher_list, dim=0)
                        # fused = stacked.mean(dim=0)

                        teacher_prob = fused.detach()
                        kl_full = F.kl_div(kd_pred, teacher_prob, reduction='none')  # (B,C,D,H,W)
                        kl_per_voxel = kl_full.sum(dim=1)
                        kd_loss += kl_per_voxel.mean()

                        ###Loss compute
                        fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target,
                                                                           num_cls=self.num_cls)
                        fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target, num_cls=self.num_cls)

                        fuse_loss += fuse_cross_loss + fuse_dice_loss

                        # if torch.sum(mask).item() > 1:
                        #     mask_bs_mono = self.make_subset_mask(mask)
                        #     modal_counter += mask_bs_mono.squeeze(0).long().cpu()
                        #     changed = (mask_bs_mono != mask).nonzero(as_tuple=False)
                        #     fuse_pred_bs_mono, sep_preds_bs2, prm_preds_bs_mono, kd_pred2, sep_logits2, fuse_logits, sep_feature_bs, x5_inter, multi_feature_bs = net(
                        #         x, mask_bs_mono)
                        #     fuse_cross_loss_mono = criterions.softmax_weighted_loss(fuse_pred_bs_mono, target,
                        #                                                             num_cls=self.num_cls)
                        #     fuse_dice_loss_mono = criterions.dice_loss(fuse_pred_bs_mono, target,
                        #                                                num_cls=self.num_cls)
                        #     fuse_loss += fuse_cross_loss_mono + fuse_dice_loss_mono
                        #     fuse_loss += fuse_cross_loss + fuse_dice_loss
                        #     # # mono old
                        #     fuse_loss_mono += torch.relu(
                        #         (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + γ)
                        #
                        #     # mono new
                        #     # fuse_loss_mono += torch.relu(
                        #     #             (fuse_cross_loss + fuse_dice_loss) - (fuse_cross_loss_mono + fuse_dice_loss_mono) + mod_progress_glob_fl[changed[:, 1].item()])
                        #     local_mod_progress[changed[:, 1].item()] += (
                        #             (fuse_cross_loss_mono + fuse_dice_loss_mono) - (
                        #             fuse_cross_loss + fuse_dice_loss)).item()
                        #     local_mod_count[changed[:, 1].item()] += 1.
                        #     modal_counter[changed[:, 1].item()] += 1.
                        # else:
                        #     fuse_loss += fuse_cross_loss + fuse_dice_loss

                        for j, sep_pred in enumerate(sep_preds_bs):
                            if mask[0, j]:
                                sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target,
                                                                                  num_cls=self.num_cls) + criterions.dice_loss(
                                    sep_pred, target, num_cls=self.num_cls)

                        weight_prm = 1.0
                        for prm_pred in prm_preds_bs:
                            weight_prm /= 2.0
                            prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target,
                                                                                       num_cls=self.num_cls) + criterions.dice_loss(
                                prm_pred, target, num_cls=self.num_cls))

                        # if torch.sum(mask).item() > 1:
                        #     weight_prm = 1.0
                        #     for prm_pred in prm_preds_bs_mono:
                        #         weight_prm /= 2.0
                        #         prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target,
                        #                                                                    num_cls=self.num_cls) + criterions.dice_loss(
                        #             prm_pred, target, num_cls=self.num_cls))

                    sep_loss = sep_loss_m.sum()
                    if epoch < self.args.region_fusion_start_epoch:
                        loss = fuse_loss * 0.0 + sep_loss + prm_loss * 0.0
                    else:
                        # loss = (fuse_loss + sep_loss + prm_loss + 0.0 * fuse_loss_mono + 0.0 * kd_loss + 0.0 * proto_reg_loss + 0.0 *mode_loss + sd_loss)*weight
                        loss = fuse_loss + sep_loss + prm_loss + 0.0 * fuse_loss_mono + kd_loss + 0.0 * proto_reg_loss + 0.0 * mode_loss + sd_loss

                    self.optimizer.zero_grad()
                    loss.backward()
                    # check_gradients(net)
                    self.optimizer.step()
                    epoch_losses += (loss / iter_per_epoch).detach().cpu()
                    epoch_fuse_losses += (fuse_loss / iter_per_epoch).detach().cpu()
                    epoch_prm_losses += (prm_loss / iter_per_epoch).detach().cpu()
                    epoch_sep_losses += (sep_loss / iter_per_epoch).detach().cpu()
                    epoch_sep_m += (sep_loss_m / iter_per_epoch).detach().cpu()
                    epoch_mono_losses += (fuse_loss_mono / iter_per_epoch).detach().cpu()
                    epoch_kd_losses += (kd_loss / iter_per_epoch).detach().cpu()
                    epoch_sd_losses += (sd_loss / iter_per_epoch).detach().cpu()
                    epoch_proto_losses += (proto_reg_loss / iter_per_epoch).detach().cpu()
                    epoch_mode_losses += (mode_loss / iter_per_epoch).detach().cpu()

                    msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format((rnd + 1), self.args.num_epochs, count,
                                                                          iter_per_epoch, loss.item())
                    msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, '.format(fuse_loss.item(), prm_loss.item())
                    msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                    msg += 'mono_loss:{:.4f}, '.format(fuse_loss_mono.item())
                    msg += 'kd_loss:{:.4f}, '.format(kd_loss.item())
                    msg += 'sd_loss:{:.4f}, '.format(sd_loss.item())
                    msg += 'proto_loss:{:.4f}, '.format(proto_reg_loss.item())
                    msg += 'mode_loss:{:.4f}, '.format(mode_loss.item())
                    msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(sep_loss_m[0].item(), sep_loss_m[1].item(),
                                                                           sep_loss_m[2].item(), sep_loss_m[3].item())
                    logging.info(msg)

                b_train = time.time()
                logging.info('train time per epoch: {}'.format(b_train - b))

                writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_mono_losses_{self.id}', epoch_mono_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_kd_losses_{self.id}', epoch_kd_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_sd_losses_{self.id}', epoch_sd_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_proto_losses_{self.id}', epoch_proto_losses.item(), global_step=(rnd + 1))
                writer.add_scalar(f'epoch_mode_losses_{self.id}', epoch_mode_losses.item(), global_step=(rnd + 1))

                for m in range(4):
                    writer.add_scalar('sep_m{}_{}'.format(m, self.id), epoch_sep_m[m].item(), global_step=(rnd + 1))

                # #########model save
                # file_name = os.path.join(self.args.savepath, f'model_last_Client{self.id}.pth')
                # torch.save({
                #     'epoch': epoch,
                #     'state_dict': net.state_dict(),
                #     'optim_dict': self.optimizer.state_dict(),
                # },
                #     file_name)

            # =========================================================
            # 统计 15 种模态组合下，每个类别的融合类原型
            # combo_proto_list[combo_idx][c]: [8,1,1,1]
            # combo_counter_list[combo_idx][c]: voxel 数
            # =========================================================
            feat_dim = 8
            num_combos = 15
            num_classes = 4

            combo_proto_list = [
                [torch.zeros(feat_dim, 1, 1, 1) for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            combo_counter_list = [
                [0 for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            combo_prob_vec_list = [
                [torch.zeros(num_classes) for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            combo_prob_counter_list = [
                [0 for _ in range(num_classes)]
                for _ in range(num_combos)
            ]
            # cal loc_protos using correctly predicted voxels only
            flair_counter = torch.zeros(4, dtype=torch.float, device='cpu')  # 每类“预测正确体素”总数
            t1ce_counter = torch.zeros(4, dtype=torch.float, device='cpu')
            t1_counter = torch.zeros(4, dtype=torch.float, device='cpu')
            t2_counter = torch.zeros(4, dtype=torch.float, device='cpu')

            flair_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')  # [cls,C,1,1,1]
            t1ce_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')
            t1_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')
            t2_proto = torch.zeros([4, 8, 1, 1, 1], dtype=torch.float, device='cpu')
            prob_vec_list = [[torch.zeros(4) for _ in range(4)] for _ in range(4)]
            prob_counter_list = [[0 for _ in range(4)] for _ in range(4)]

            proto_list = [flair_proto, t1ce_proto, t1_proto, t2_proto]
            counter_list = [flair_counter, t1ce_counter, t1_counter, t2_counter]
            # iter_per_epoch = len(self.ldr_train)
            # train_iter = iter(self.ldr_train)
            for i in range(iter_per_epoch):
                try:
                    data = next(train_iter)
                except:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)

                x, target, mask, name = data
                # logging.info(name)
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)  # [B,4,80,80,80] one-hot
                mask = mask.cuda(non_blocking=True)  # [B,4] bool

                for bs in range(x.size(0)):
                    x_bs = x[bs:bs + 1]
                    mask_bs = mask[bs:bs + 1]
                    target_bs = target[bs:bs + 1]
                    combo_id, combo_idx = mask_to_combo_idx(mask_bs)
                    fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(
                        x_bs, mask_bs
                    )
                    gt_label_bs = torch.argmax(target_bs, dim=1)
                    # fuse feature
                    for c in range(num_classes):
                        cls_mask = (gt_label_bs == c).float().unsqueeze(1)  # [1,1,D,H,W]
                        voxel_num = cls_mask.sum().item()
                        if voxel_num == 0:
                            continue
                        cls_feat_sum = (multi_feature_bs * cls_mask).sum(dim=(0, 2, 3, 4))  # [8]
                        combo_proto_list[combo_idx][c] += cls_feat_sum.detach().cpu().view(feat_dim, 1, 1, 1)
                        combo_counter_list[combo_idx][c] += voxel_num

                        prob_sum = (fuse_pred_bs * cls_mask).sum(dim=(0, 2, 3, 4))  # [4]
                        combo_prob_vec_list[combo_idx][c] += prob_sum.detach().cpu()
                        combo_prob_counter_list[combo_idx][c] += voxel_num
                    # sep feature
                    for m in range(4):
                        if not bool(mask_bs[0, m].item()):
                            continue
                        feat_m = sep_feature_bs[m]  # [1,8,D,H,W]
                        pred_m = sep_preds_bs[m]  # [1,4,D,H,W] softmax output
                        pred_label_m = torch.argmax(pred_m, dim=1)
                        for c in range(4):
                            # 仅保留“GT为c且预测也为c”的正确体素
                            # correct_cls_mask = ((gt_label_bs == c) & (pred_label_m == c)).float().unsqueeze(
                            #     1)  # [1,1,D,H,W]
                            correct_cls_mask = (gt_label_bs == c).float().unsqueeze(1)
                            voxel_num = correct_cls_mask.sum().item()
                            if voxel_num == 0:
                                continue
                            cls_feat_sum = (feat_m * correct_cls_mask).sum(dim=(0, 2, 3, 4))  # [8]
                            proto_list[m][c] += cls_feat_sum.detach().cpu().view(8, 1, 1, 1)
                            counter_list[m][c] += voxel_num
                            prob_sum = (pred_m * correct_cls_mask).sum(dim=(0, 2, 3, 4))  # [4]
                            prob_vec_list[m][c] += prob_sum.detach().cpu()
                            prob_counter_list[m][c] += voxel_num
            # sep avg
            for m in range(4):
                for c in range(4):
                    if counter_list[m][c] > 0:
                        proto_list[m][c] /= counter_list[m][c]
                        prob_vec_list[m][c] /= prob_counter_list[m][c]
            for m in range(4):
                for c in range(4):
                    if prob_counter_list[m][c] > 0:
                        vec = prob_vec_list[m][c].tolist()
                        logging.info(
                            f"[AvgProb] modality={m}, gt_class={c}, "
                            f"p0={vec[0]:.4f}, p1={vec[1]:.4f}, p2={vec[2]:.4f}, p3={vec[3]:.4f}"
                        )
                        writer.add_scalar(f"Client{self.id}/AvgProb/modality_{m}/gt_{c}", vec[c], global_step=(rnd + 1))
                    else:
                        logging.info(f"[AvgProb] modality={m}, gt_class={c}, empty")
            # fuse avg
            for combo_idx in range(num_combos):
                for c in range(num_classes):
                    if combo_counter_list[combo_idx][c] > 0:
                        combo_proto_list[combo_idx][c] /= combo_counter_list[combo_idx][c]
                        combo_prob_vec_list[combo_idx][c] /= combo_prob_counter_list[combo_idx][c]
            for combo_idx in range(num_combos):
                combo_id = combo_idx + 1
                combo_bits = format(combo_id, "04b")
                for c in range(num_classes):
                    if combo_prob_counter_list[combo_idx][c] > 0:
                        vec = combo_prob_vec_list[combo_idx][c].tolist()
                        logging.info(
                            f"[FuseAvgProb] combo={combo_bits}, gt_class={c}, "
                            f"p0={vec[0]:.4f}, p1={vec[1]:.4f}, p2={vec[2]:.4f}, p3={vec[3]:.4f}"
                        )
                        writer.add_scalar(
                            f"Client{self.id}/FuseAvgProb/combo_{combo_bits}/gt_{c}",
                            vec[c],
                            global_step=(rnd + 1)
                        )
                    else:
                        logging.info(f"[FuseAvgProb] combo={combo_bits}, gt_class={c}, empty")

        t = torch.tensor(local_mod_progress)
        c = torch.tensor(local_mod_count)
        norm_t = t/c
        # probs = torch.softmax(norm_t / 0.1, dim=-1)
        probs = norm_t
        local_mod_progress = probs.tolist()
        # local_mod_progress.append(1.0)  # sep
        logging.info(local_mod_progress)
        net = net.to('cpu')
        mode = mode.to('cpu')
        # torch.cuda.empty_cache()
        proto_dict = {'flair_proto': flair_proto,
            't1ce_proto': t1ce_proto,
            't1_proto': t1_proto,
            't2_proto': t2_proto,
            'flair_counter': flair_counter,
            't1ce_counter': t1ce_counter,
            't1_counter': t1_counter,
            't2_counter': t2_counter}
        return net.state_dict(), local_mod_progress, modal_counter, proto_dict, mode.state_dict(), combo_proto_list, combo_counter_list


    def train_OGM(self, rnd, net, writer):
        local_mod_progress = [0., 0., 0., 0.]
        logging.info(f'Client {self.id}')
        torch.set_grad_enabled(True)
        net.train()
        ##########Setting learning schedule and optimizer
        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)
        train_params = [{'params': net.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}]
        self.optimizer = torch.optim.AdamW(train_params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)
        count = 0
        iter_per_epoch = len(self.ldr_train)
        train_iter = iter(self.ldr_train)
        for epoch in range(self.args.local_ep):
            weight = [0, 0, 0, 0]   # balance each mod group[1种，2种，3种，4种]
            step_lr = lr_schedule(self.optimizer, rnd)
            writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd+1))
            epoch_fuse_losses = torch.zeros(1).cpu().float()
            epoch_sep_losses = torch.zeros(1).cpu().float()
            epoch_prm_losses = torch.zeros(1).cpu().float()
            epoch_losses = torch.zeros(1).cpu().float()
            epoch_sep_m = torch.zeros(4).cpu().float()
            b = time.time()
            for i in range(iter_per_epoch):
                count += 1
                try:
                    data = next(train_iter)
                except:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)
                x, target, mask, name = data
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                net.module.is_training = True

                sep_loss_m = torch.zeros(4).cuda().float()
                prm_loss = torch.zeros(1).cuda().float()
                fuse_loss = torch.zeros(1).cuda().float()
                print(x.size())
                if self.args.mask_type == 'idt':
                    for bs in range(x.size(0)):
                        x_bs = x[bs:bs + 1]
                        mask_bs = mask[bs:bs + 1]
                        target_bs = target[bs:bs + 1]
                        fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x_bs, mask_bs)
                        alphas, present = ogm_ge_alphas(sep_preds_bs, target_bs, mask)
                        print(alphas, present)
                        fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                           num_cls=self.num_cls)
                        fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)

                        fuse_loss += fuse_cross_loss + fuse_dice_loss

                        for j, sep_pred in enumerate(sep_preds_bs):
                            if mask[bs, j]:
                                sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                  num_cls=self.num_cls) + criterions.dice_loss(
                                    sep_pred, target_bs, num_cls=self.num_cls)

                        weight_prm = 1.0
                        for prm_pred in prm_preds_bs:
                            weight_prm /= 2.0
                            prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                       num_cls=self.num_cls) + criterions.dice_loss(
                                prm_pred, target_bs, num_cls=self.num_cls))

                else:
                    fuse_pred, sep_preds, prm_preds, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x, mask)
                    alphas, present = ogm_ge_alphas(sep_preds, target, mask)
                    print(alphas, present)
                    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_dice_loss = criterions.dice_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_loss += fuse_cross_loss + fuse_dice_loss
                    for j, sep_pred in enumerate(sep_preds):
                        if type(sep_pred) is not int:
                            sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target, num_cls=self.num_cls) + criterions.dice_loss(sep_pred, target, num_cls=self.num_cls)
                    weight_prm = 1.0
                    for prm_pred in prm_preds:
                        weight_prm /= 2.0
                        prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target, num_cls=self.num_cls) + criterions.dice_loss(prm_pred, target, num_cls=self.num_cls))

                sep_loss = sep_loss_m.sum()
                if epoch < self.args.region_fusion_start_epoch:
                    loss = fuse_loss * 0.0 + sep_loss + prm_loss * 0.0
                else:
                    loss = fuse_loss + sep_loss + prm_loss

                self.optimizer.zero_grad()
                loss.backward()
                # grad modulation
                if self.args.modulation_starts <= epoch <= self.args.modulation_ends:  # bug fixed
                    en = ['module.flair', 'module.t1ce', 'module.t1', 'module.t2']
                    for name, parms in net.named_parameters():
                        for prefix in en:
                            if name.startswith(prefix) and present[prefix.split('.')[1]]:
                                parms.grad = parms.grad * alphas[prefix.split('.')[1]] + \
                                                         torch.zeros_like(parms.grad).normal_(0, parms.grad.std().item() + 1e-8)
                self.optimizer.step()
                epoch_losses += (loss / iter_per_epoch).detach().cpu()
                epoch_fuse_losses += (fuse_loss / iter_per_epoch).detach().cpu()
                epoch_prm_losses += (prm_loss / iter_per_epoch).detach().cpu()
                epoch_sep_losses += (sep_loss / iter_per_epoch).detach().cpu()
                epoch_sep_m += (sep_loss_m / iter_per_epoch).detach().cpu()

                msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format((rnd + 1), self.args.num_epochs, count,
                                                                      iter_per_epoch, loss.item())
                msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, '.format(fuse_loss.item(), prm_loss.item())
                msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(sep_loss_m[0].item(), sep_loss_m[1].item(),
                                                                       sep_loss_m[2].item(), sep_loss_m[3].item())
                logging.info(msg)

            b_train = time.time()
            logging.info('train time per epoch: {}'.format(b_train - b))

            writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))

            for m in range(4):
                writer.add_scalar('sep_m{}_{}'.format(m, self.id), epoch_sep_m[m].item(), global_step=(rnd + 1))

            #########model save
            file_name = os.path.join(self.args.savepath, f'model_last_Client{self.id}.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': net.state_dict(),
                'optim_dict': self.optimizer.state_dict(),
            },
                file_name)
        t = torch.tensor(local_mod_progress)
        probs = torch.softmax(t / 0.5, dim=-1)
        local_mod_progress = probs.tolist()
        logging.info(local_mod_progress)
        net = net.to('cpu')
        # torch.cuda.empty_cache()
        return net.state_dict(), local_mod_progress

    def train_AGM(self, rnd, net, writer):
        alpha = 2.5
        local_mod_progress = [0., 0., 0., 0.]
        logging.info(f'Client {self.id}')
        torch.set_grad_enabled(True)
        net.train()
        ##########Setting learning schedule and optimizer
        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)
        train_params = [{'params': net.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}]
        self.optimizer = torch.optim.AdamW(train_params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)
        count = 0
        iter_per_epoch = len(self.ldr_train)
        train_iter = iter(self.ldr_train)
        for epoch in range(self.args.local_ep):
            weight = [0, 0, 0, 0]   # balance each mod group[1种，2种，3种，4种]
            step_lr = lr_schedule(self.optimizer, rnd)
            writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd+1))
            epoch_fuse_losses = torch.zeros(1).cpu().float()
            epoch_sep_losses = torch.zeros(1).cpu().float()
            epoch_prm_losses = torch.zeros(1).cpu().float()
            epoch_losses = torch.zeros(1).cpu().float()
            epoch_sep_m = torch.zeros(4).cpu().float()
            b = time.time()
            for i in range(iter_per_epoch):
                count += 1
                try:
                    data = next(train_iter)
                except:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)
                x, target, mask, name = data
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                net.module.is_training = True

                sep_loss_m = torch.zeros(4).cuda().float()
                prm_loss = torch.zeros(1).cuda().float()
                fuse_loss = torch.zeros(1).cuda().float()
                smt = torch.zeros(4).cuda().float()
                rmt = torch.zeros(4).cuda().float()
                tao_mt = torch.zeros(4).cuda().float()
                kmt = torch.zeros(4).cuda().float()
                print(x.size())
                if self.args.mask_type == 'idt':
                    for bs in range(x.size(0)):
                        x_bs = x[bs:bs + 1]
                        mask_bs = mask[bs:bs + 1]
                        target_bs = target[bs:bs + 1]
                        phi_full_prob, phi_m_prob = compute_phi_m_from_x_and_mask(net, x_bs, mask_bs)
                        fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x_bs, mask_bs)
                        st_avg = 0
                        st_hat_avg = 0
                        count_mod = 0
                        if torch.sum(mask).item() > 1:
                            for modal_idx, pre in enumerate(mask_bs[0]):
                                if pre:
                                    cross_loss = criterions.softmax_weighted_loss(phi_m_prob[modal_idx], target_bs,
                                                                                       num_cls=self.num_cls)
                                    dice_loss = criterions.dice_loss(phi_m_prob[modal_idx], target_bs, num_cls=self.num_cls)

                                    smt[modal_idx] = (cross_loss + dice_loss).detach()
                                    st_avg += smt[modal_idx]
                                    st_hat_avg += self.AGM_s_hat[modal_idx]
                                    count_mod += 1
                            st_avg = st_avg / count_mod
                            st_hat_avg = st_hat_avg / count_mod
                            for modal_idx, pre in enumerate(mask_bs[0]):
                                if pre:
                                    rmt[modal_idx] = exp((smt[modal_idx] - st_avg)*count_mod/(count_mod-1))
                                    tao_mt[modal_idx] = exp((self.AGM_s_hat[modal_idx] - st_hat_avg)*count_mod/(count_mod-1))
                                    kmt[modal_idx] = exp(-alpha*(rmt[modal_idx] - tao_mt[modal_idx]))
                                    self.AGM_s_hat[modal_idx] = self.AGM_s_hat[modal_idx] * (rnd/(rnd+1)) + smt[modal_idx] * (1/(rnd+1))
                            print(kmt)

                        fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                           num_cls=self.num_cls)
                        fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)

                        fuse_loss += fuse_cross_loss + fuse_dice_loss

                        for j, sep_pred in enumerate(sep_preds_bs):
                            if mask[bs, j]:
                                sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                  num_cls=self.num_cls) + criterions.dice_loss(
                                    sep_pred, target_bs, num_cls=self.num_cls)

                        weight_prm = 1.0
                        for prm_pred in prm_preds_bs:
                            weight_prm /= 2.0
                            prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                       num_cls=self.num_cls) + criterions.dice_loss(
                                prm_pred, target_bs, num_cls=self.num_cls))

                else:
                    fuse_pred, sep_preds, prm_preds, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x, mask)
                    alphas, present = ogm_ge_alphas(sep_preds, target, mask)
                    print(alphas, present)
                    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_dice_loss = criterions.dice_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_loss += fuse_cross_loss + fuse_dice_loss
                    for j, sep_pred in enumerate(sep_preds):
                        if type(sep_pred) is not int:
                            sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target, num_cls=self.num_cls) + criterions.dice_loss(sep_pred, target, num_cls=self.num_cls)
                    weight_prm = 1.0
                    for prm_pred in prm_preds:
                        weight_prm /= 2.0
                        prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target, num_cls=self.num_cls) + criterions.dice_loss(prm_pred, target, num_cls=self.num_cls))

                sep_loss = sep_loss_m.sum()
                if epoch < self.args.region_fusion_start_epoch:
                    loss = fuse_loss * 0.0 + sep_loss + prm_loss * 0.0
                else:
                    loss = fuse_loss + sep_loss + prm_loss

                self.optimizer.zero_grad()
                loss.backward()
                if torch.sum(mask).item() > 1:
                    names = ["flair", "t1ce", "t1", "t2"]
                    # 判断哪些模态在 batch 中存在
                    present = {n: bool(mask[:, i].any().item())
                               for i, n in enumerate(names)}
                    # grad modulation
                    if self.args.modulation_starts <= epoch <= self.args.modulation_ends:  # bug fixed
                        en = ['module.flair', 'module.t1ce', 'module.t1', 'module.t2']
                        for name, parms in net.named_parameters():
                            for prefix in en:
                                if name.startswith(prefix) and present[prefix.split('.')[1]]:
                                    if prefix.split('.')[1] == 'flair':
                                        parms.grad = parms.grad * kmt[0]
                                    if prefix.split('.')[1] == 't1ce':
                                        parms.grad = parms.grad * kmt[1]
                                    if prefix.split('.')[1] == 't1':
                                        parms.grad = parms.grad * kmt[2]
                                    if prefix.split('.')[1] == 't2':
                                        parms.grad = parms.grad * kmt[3]
                self.optimizer.step()
                epoch_losses += (loss / iter_per_epoch).detach().cpu()
                epoch_fuse_losses += (fuse_loss / iter_per_epoch).detach().cpu()
                epoch_prm_losses += (prm_loss / iter_per_epoch).detach().cpu()
                epoch_sep_losses += (sep_loss / iter_per_epoch).detach().cpu()
                epoch_sep_m += (sep_loss_m / iter_per_epoch).detach().cpu()

                msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format((rnd + 1), self.args.num_epochs, count,
                                                                      iter_per_epoch, loss.item())
                msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, '.format(fuse_loss.item(), prm_loss.item())
                msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(sep_loss_m[0].item(), sep_loss_m[1].item(),
                                                                       sep_loss_m[2].item(), sep_loss_m[3].item())
                logging.info(msg)

            b_train = time.time()
            logging.info('train time per epoch: {}'.format(b_train - b))

            writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))

            for m in range(4):
                writer.add_scalar('sep_m{}_{}'.format(m, self.id), epoch_sep_m[m].item(), global_step=(rnd + 1))

            #########model save
            file_name = os.path.join(self.args.savepath, f'model_last_Client{self.id}.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': net.state_dict(),
                'optim_dict': self.optimizer.state_dict(),
            },
                file_name)
        t = torch.tensor(local_mod_progress)
        probs = torch.softmax(t / 0.5, dim=-1)
        local_mod_progress = probs.tolist()
        logging.info(local_mod_progress)
        net = net.to('cpu')
        logging.info(self.AGM_s_hat)
        # torch.cuda.empty_cache()
        return net.state_dict(), local_mod_progress

    def train_ReconBoost(self, rnd, net, writer):
        alpha = 1
        lamda = 0.1
        local_mod_progress = [0., 0., 0., 0.]
        logging.info(f'Client {self.id}')
        torch.set_grad_enabled(True)
        net.train()
        ##########Setting learning schedule and optimizer
        lr_schedule = LR_Scheduler(self.args.lr, self.args.num_epochs)
        train_params = [{'params': net.parameters(), 'lr': self.args.lr, 'weight_decay': self.args.weight_decay}]
        self.optimizer = torch.optim.AdamW(train_params, betas=(0.9, 0.999), eps=1e-08, amsgrad=True)
        count = 0
        iter_per_epoch = len(self.ldr_train)
        train_iter = iter(self.ldr_train)
        for epoch in range(self.args.local_ep):
            weight = [0, 0, 0, 0]   # balance each mod group[1种，2种，3种，4种]
            step_lr = lr_schedule(self.optimizer, rnd)
            writer.add_scalar(f'lr_{self.id}', step_lr, global_step=(rnd+1))
            epoch_fuse_losses = torch.zeros(1).cpu().float()
            epoch_sep_losses = torch.zeros(1).cpu().float()
            epoch_prm_losses = torch.zeros(1).cpu().float()
            epoch_losses = torch.zeros(1).cpu().float()
            epoch_sep_m = torch.zeros(4).cpu().float()
            epoch_kd_losses = torch.zeros(1).cpu().float()
            epoch_ga_losses = torch.zeros(1).cpu().float()
            b = time.time()
            for i in range(iter_per_epoch):
                count += 1
                try:
                    data = next(train_iter)
                except:
                    train_iter = iter(self.ldr_train)
                    data = next(train_iter)
                x, target, mask, name = data
                x = x.cuda(non_blocking=True)
                target = target.cuda(non_blocking=True)
                mask = mask.cuda(non_blocking=True)
                net.module.is_training = True

                sep_loss_m = torch.zeros(4).cuda().float()
                prm_loss = torch.zeros(1).cuda().float()
                fuse_loss = torch.zeros(1).cuda().float()
                kd_loss = torch.zeros(1).cuda().float()
                ga_loss = torch.zeros(1).cuda().float()
                print(x.size())
                if self.args.mask_type == 'idt':
                    for bs in range(x.size(0)):
                        x_bs = x[bs:bs + 1]
                        mask_bs = mask[bs:bs + 1]
                        target_bs = target[bs:bs + 1]
                        if epoch % 2 == 0 and torch.sum(mask).item() > 1:  # Alternating-boosting Strategy
                            # select main modal and forward
                            selected_mask, remaining_mask = split_mask_random(mask_bs)
                            fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x_bs, selected_mask)
                            ref_pred_bs, _, _, _, _, _, _, _, _ = net(x_bs, remaining_mask)
                            # task loss
                            fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                               num_cls=self.num_cls)
                            fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)
                            fuse_loss += fuse_cross_loss + fuse_dice_loss
                            for j, sep_pred in enumerate(sep_preds_bs):
                                if selected_mask[bs, j]:
                                    sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                      num_cls=self.num_cls) + criterions.dice_loss(
                                        sep_pred, target_bs, num_cls=self.num_cls)
                            weight_prm = 1.0
                            for prm_pred in prm_preds_bs:
                                weight_prm /= 2.0
                                prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                           num_cls=self.num_cls) + criterions.dice_loss(
                                    prm_pred, target_bs, num_cls=self.num_cls))
                            # kl loss
                            teacher_prob = ref_pred_bs.detach()
                            kl_full = F.kl_div(kd_pred, teacher_prob, reduction='none')  # (B,C,D,H,W)
                            kl_per_voxel = kl_full.sum(dim=1)
                            kd_loss += kl_per_voxel.mean()
                            # MSE consistency / MCR loss
                            ga_loss += F.mse_loss(fuse_pred_bs, teacher_prob, reduction='mean')

                        else:  # Global Rectification Scheme
                            fuse_pred_bs, sep_preds_bs, prm_preds_bs, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x_bs, mask_bs)
                            fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                                               num_cls=self.num_cls)
                            fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=self.num_cls)
                            fuse_loss += fuse_cross_loss + fuse_dice_loss
                            for j, sep_pred in enumerate(sep_preds_bs):
                                if mask[bs, j]:
                                    sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                                                      num_cls=self.num_cls) + criterions.dice_loss(
                                        sep_pred, target_bs, num_cls=self.num_cls)
                            weight_prm = 1.0
                            for prm_pred in prm_preds_bs:
                                weight_prm /= 2.0
                                prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target_bs,
                                                                                           num_cls=self.num_cls) + criterions.dice_loss(
                                    prm_pred, target_bs, num_cls=self.num_cls))
                else:   # pdt
                    fuse_pred, sep_preds, prm_preds, kd_pred, sep_logits, fuse_logits, sep_feature_bs, _, multi_feature_bs = net(x, mask)
                    alphas, present = ogm_ge_alphas(sep_preds, target, mask)
                    print(alphas, present)
                    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_dice_loss = criterions.dice_loss(fuse_pred, target, num_cls=self.num_cls)
                    fuse_loss += fuse_cross_loss + fuse_dice_loss
                    for j, sep_pred in enumerate(sep_preds):
                        if type(sep_pred) is not int:
                            sep_loss_m[j] += criterions.softmax_weighted_loss(sep_pred, target, num_cls=self.num_cls) + criterions.dice_loss(sep_pred, target, num_cls=self.num_cls)
                    weight_prm = 1.0
                    for prm_pred in prm_preds:
                        weight_prm /= 2.0
                        prm_loss += weight_prm * (criterions.softmax_weighted_loss(prm_pred, target, num_cls=self.num_cls) + criterions.dice_loss(prm_pred, target, num_cls=self.num_cls))

                sep_loss = sep_loss_m.sum()
                if epoch % 2 == 0:  # Alternating-boosting Strategy
                    loss = fuse_loss + sep_loss + prm_loss + alpha * ga_loss - lamda * kd_loss
                else:  # Global Rectification Scheme
                    loss = fuse_loss + sep_loss + prm_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                epoch_losses += (loss / iter_per_epoch).detach().cpu()
                epoch_fuse_losses += (fuse_loss / iter_per_epoch).detach().cpu()
                epoch_prm_losses += (prm_loss / iter_per_epoch).detach().cpu()
                epoch_sep_losses += (sep_loss / iter_per_epoch).detach().cpu()
                epoch_sep_m += (sep_loss_m / iter_per_epoch).detach().cpu()
                epoch_kd_losses += (kd_loss / iter_per_epoch).detach().cpu()
                epoch_ga_losses += (ga_loss / iter_per_epoch).detach().cpu()

                msg = 'Epoch {}/{}, Iter {}/{}, Loss {:.4f}, '.format((rnd + 1), self.args.num_epochs, count,
                                                                      iter_per_epoch, loss.item())
                msg += 'fuse_loss:{:.4f}, prm_loss:{:.4f}, '.format(fuse_loss.item(), prm_loss.item())
                msg += 'sep_loss:{:.4f}, '.format(sep_loss.item())
                msg += 'kd_loss:{:.4f}, '.format(kd_loss.item())
                msg += 'ga_loss:{:.4f}, '.format(ga_loss.item())
                msg += 'seplist:[{:.4f},{:.4f},{:.4f},{:.4f}] '.format(sep_loss_m[0].item(), sep_loss_m[1].item(),
                                                                       sep_loss_m[2].item(), sep_loss_m[3].item())
                logging.info(msg)

            b_train = time.time()
            logging.info('train time per epoch: {}'.format(b_train - b))

            writer.add_scalar(f'epoch_losses_{self.id}', epoch_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_fuse_losses_{self.id}', epoch_fuse_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_prm_losses_{self.id}', epoch_prm_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_sep_losses_{self.id}', epoch_sep_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_kd_losses_{self.id}', epoch_kd_losses.item(), global_step=(rnd + 1))
            writer.add_scalar(f'epoch_ga_losses_{self.id}', epoch_ga_losses.item(), global_step=(rnd + 1))

            for m in range(4):
                writer.add_scalar('sep_m{}_{}'.format(m, self.id), epoch_sep_m[m].item(), global_step=(rnd + 1))

            #########model save
            file_name = os.path.join(self.args.savepath, f'model_last_Client{self.id}.pth')
            torch.save({
                'epoch': epoch,
                'state_dict': net.state_dict(),
                'optim_dict': self.optimizer.state_dict(),
            },
                file_name)
        t = torch.tensor(local_mod_progress)
        probs = torch.softmax(t / 0.5, dim=-1)
        local_mod_progress = probs.tolist()
        logging.info(local_mod_progress)
        net = net.to('cpu')
        # torch.cuda.empty_cache()
        return net.state_dict(), local_mod_progress
