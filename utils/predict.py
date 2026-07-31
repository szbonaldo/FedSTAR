import logging
import os
import time
from unittest.mock import patch

import nibabel as nib
import numpy as np
import scipy.misc
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from medpy.metric import hd95
import csv
import re
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
plt.ioff()
# from torch.utils.tensorboard import SummaryWriter


cudnn.benchmark = True

path = os.path.dirname(__file__)

patch_size = 80

def compute_BraTS_HD95(ref, pred):
    """
    ref and gt are binary integer numpy.ndarray s
    spacing is assumed to be (1, 1, 1)
    :param ref:
    :param pred:
    :return:
    """
    num_ref = np.sum(ref)
    num_pred = np.sum(pred)
    if num_ref == 0:
        if num_pred == 0:
            return 0
        else:
            return 1.0
            # follow ACN and SMU-Net
            # return 373.12866
            # follow nnUNet
    elif num_pred == 0 and num_ref != 0:
        return 1.0
        # follow ACN and SMU-Net
        # return 373.12866
        # follow in nnUNet
    else:
        return hd95(pred, ref, (1, 1, 1))

def cal_hd95(output, target):
     # whole tumor
    mask_gt = (target != 0).astype(int)
    mask_pred = (output != 0).astype(int)
    hd95_whole = compute_BraTS_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    # tumor core
    mask_gt = ((target == 1) | (target ==3)).astype(int)
    mask_pred = ((output == 1) | (output ==3)).astype(int)
    hd95_core = compute_BraTS_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    # enhancing
    mask_gt = (target == 3).astype(int)
    mask_pred = (output == 3).astype(int)
    hd95_enh = compute_BraTS_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    mask_gt = (target == 3).astype(int)
    if np.sum((output == 3).astype(int)) < 500:
       mask_pred = (output == 3).astype(int) * 0
    else:
       mask_pred = (output == 3).astype(int)
    hd95_enhpro = compute_BraTS_HD95(mask_gt, mask_pred)
    del mask_gt, mask_pred

    return (hd95_whole, hd95_core, hd95_enh, hd95_enhpro)

def softmax_output_dice_class4(output, target):
    eps = 1e-8
    #######label1########
    o1 = (output == 1).float()
    t1 = (target == 1).float()
    intersect1 = torch.sum(2 * (o1 * t1), dim=(1,2,3)) + eps
    denominator1 = torch.sum(o1, dim=(1,2,3)) + torch.sum(t1, dim=(1,2,3)) + eps
    ncr_net_dice = intersect1 / denominator1

    o2 = (output == 2).float()
    t2 = (target == 2).float()
    intersect2 = torch.sum(2 * (o2 * t2), dim=(1,2,3)) + eps
    denominator2 = torch.sum(o2, dim=(1,2,3)) + torch.sum(t2, dim=(1,2,3)) + eps
    edema_dice = intersect2 / denominator2

    o3 = (output == 3).float()
    t3 = (target == 3).float()
    intersect3 = torch.sum(2 * (o3 * t3), dim=(1,2,3)) + eps
    denominator3 = torch.sum(o3, dim=(1,2,3)) + torch.sum(t3, dim=(1,2,3)) + eps
    enhancing_dice = intersect3 / denominator3

    ####post processing:
    if torch.sum(o3) < 500:
       o4 = o3 * 0.0
    else:
       o4 = o3
    t4 = t3
    intersect4 = torch.sum(2 * (o4 * t4), dim=(1,2,3)) + eps
    denominator4 = torch.sum(o4, dim=(1,2,3)) + torch.sum(t4, dim=(1,2,3)) + eps
    enhancing_dice_postpro = intersect4 / denominator4

    o_whole = o1 + o2 + o3 
    t_whole = t1 + t2 + t3 
    intersect_whole = torch.sum(2 * (o_whole * t_whole), dim=(1,2,3)) + eps
    denominator_whole = torch.sum(o_whole, dim=(1,2,3)) + torch.sum(t_whole, dim=(1,2,3)) + eps
    dice_whole = intersect_whole / denominator_whole

    o_core = o1 + o3
    t_core = t1 + t3
    intersect_core = torch.sum(2 * (o_core * t_core), dim=(1,2,3)) + eps
    denominator_core = torch.sum(o_core, dim=(1,2,3)) + torch.sum(t_core, dim=(1,2,3)) + eps
    dice_core = intersect_core / denominator_core

    dice_separate = torch.cat((torch.unsqueeze(ncr_net_dice, 1), torch.unsqueeze(edema_dice, 1), torch.unsqueeze(enhancing_dice, 1)), dim=1)
    dice_evaluate = torch.cat((torch.unsqueeze(dice_whole, 1), torch.unsqueeze(dice_core, 1), torch.unsqueeze(enhancing_dice, 1), torch.unsqueeze(enhancing_dice_postpro, 1)), dim=1)

    return dice_separate.cpu().numpy(), dice_evaluate.cpu().numpy()

MODAL_NAMES = ["flair", "t1ce", "t1", "t2"]


def _safe_name(x):
    x = str(x)
    x = x.replace("/", "_").replace("\\", "_").replace(" ", "_")
    x = re.sub(r"[^0-9a-zA-Z_\-.]+", "_", x)
    return x

def _name_to_str(name):
    """
    DataLoader 返回的 name 可能是 str / list / tuple / bytes。
    统一转成字符串。
    """
    if isinstance(name, bytes):
        return name.decode("utf-8")

    return str(name)


def _case_name_match(name, only_case_name):
    """
    支持精确/包含匹配。
    例如:
        name = "...BraTS2021_01160..."
        only_case_name = "BraTS2021_01160"
    """
    if only_case_name is None:
        return True

    name_str = _name_to_str(name)
    key = str(only_case_name)

    return key in name_str

def _norm_img_2d(img, eps=1e-8):
    img = img.astype("float32")
    p1, p99 = np.percentile(img, [1, 99])
    img = np.clip(img, p1, p99)
    return (img - img.min()) / (img.max() - img.min() + eps)


def _get_label_np(target_case):
    """
    target_case 可能是:
        [H,W,Z] label map
        或 [C,H,W,Z] one-hot
    """
    arr = target_case.detach().cpu().numpy()
    if arr.ndim == 4:
        arr = np.argmax(arr, axis=0)
    return arr.astype(np.uint8)


def _choose_vis_slice(target_np, pred_np):
    """
    优先选择 GT 前景最多的轴向切片；
    如果 GT 没有前景，就选 pred 前景最多；
    如果都没有，就选中间切片。
    """
    if (target_np > 0).any():
        fg_count = (target_np > 0).sum(axis=(0, 1))
        return int(np.argmax(fg_count))

    if (pred_np > 0).any():
        fg_count = (pred_np > 0).sum(axis=(0, 1))
        return int(np.argmax(fg_count))

    return int(target_np.shape[-1] // 2)


def _imshow_slice(ax, arr2d, title, cmap="gray", vmin=None, vmax=None, add_colorbar=False):
    im = ax.imshow(arr2d.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
    if add_colorbar:
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    return im

# def _get_t2_modality_id(modal_names, x_np):
#     """
#     优先选择 T2 作为底图。
#     BraTS: [flair, t1ce, t1, t2] -> t2 index = 3
#     MSSEG: [flair, t1, t2, dp, gado] -> t2 index = 2
#     """
#     if modal_names is None:
#         modal_names = MODAL_NAMES
#
#     modal_names_lower = [str(m).lower() for m in modal_names]
#
#     if "t2" in modal_names_lower:
#         return modal_names_lower.index("t2")
#
#     # 兜底：如果没有 t2，就用第一个模态
#     return 0
def _get_t2_modality_id(modal_names, x_np):
    """
    优先选择 Flair 作为底图。
    BraTS: [flair, t1ce, t1, t2] -> flair index = 0
    MSSEG: [flair, t1, t2, dp, gado] -> flair index = 0
    """
    if modal_names is None:
        modal_names = MODAL_NAMES

    modal_names_lower = [str(m).lower() for m in modal_names]

    if "flair" in modal_names_lower:
        return modal_names_lower.index("flair")

    # 兜底：如果没有 flair，就用第一个模态
    return 0


def _seg_to_rgba(seg2d, alpha=0.58):
    """
    将 label map 转成 RGBA。
    label=0 背景完全透明。
    label=1 青色，label=2 橙黄色，label=3 粉红色。
    """
    seg2d = seg2d.astype(np.uint8)

    rgba = np.zeros((seg2d.shape[0], seg2d.shape[1], 4), dtype=np.float32)

    # color_table = {
    #     1: (0.00, 0.75, 0.85, alpha),  # cyan / turquoise
    #     2: (1.00, 0.78, 0.35, alpha),  # yellow-orange
    #     3: (1.00, 0.20, 0.45, alpha),  # pink-red
    # }
    color_table = {
        1: (0.10, 0.78, 0.85, alpha),  # cyan
        2: (1.00, 0.82, 0.45, alpha),  # light orange
        3: (0.95, 0.30, 0.55, alpha),  # pink
    }

    # 二分类 MSSEG 或 ISLES 只有 label=1，也会正常显示为青色
    for label_id, color in color_table.items():
        mask = seg2d == label_id
        rgba[mask] = color

    # 如果有大于3的类别，给一个默认红色
    extra_mask = seg2d > 3
    rgba[extra_mask] = (1.00, 0.10, 0.10, alpha)

    return rgba


def _imshow_seg_overlay(
        ax,
        base2d,
        seg2d,
        title,
        alpha=0.58,
        add_legend=False,
):
    """
    在灰度 T2 底图上叠加彩色分割。
    base2d: [H,W]
    seg2d:  [H,W]
    """
    base = _norm_img_2d(base2d)

    ax.imshow(
        base.T,
        origin="lower",
        cmap="gray",
        interpolation="nearest",
    )

    rgba = _seg_to_rgba(seg2d, alpha=alpha)

    ax.imshow(
        np.transpose(rgba, (1, 0, 2)),
        origin="lower",
        interpolation="nearest",
    )

    ax.set_title(title, fontsize=10)
    ax.axis("off")


def save_dsnet_test_visualization(
        x_case,
        target_case,
        pred_case,
        mask_case,
        alpha_modal_case,
        out_dir,
        case_name,
        mask_name=None,
        slice_idx=None,
        save_npz=False,
        alpha_cls_case=None,
        alpha_class_ids=(1, 2, 3),
        class_names=None,
        modal_names=None,
        overlay_alpha=0.58,
):
    """
    x_case:           [4,H,W,Z]
    target_case:      [H,W,Z] or [C,H,W,Z]
    pred_case:        [H,W,Z]
    mask_case:        [4]
    alpha_modal_case: [4,H,W,Z] or None
                      这里是对 alpha 的类别维做平均后的各模态区域融合权重图
    """
    os.makedirs(out_dir, exist_ok=True)
    modal_names = modal_names if modal_names is not None else MODAL_NAMES
    x_np = x_case.detach().cpu().numpy()
    target_np = _get_label_np(target_case)
    pred_np = pred_case.detach().cpu().numpy().astype(np.uint8)
    mask_np = mask_case.detach().bool().cpu().numpy()

    if slice_idx is None:
        slice_idx = _choose_vis_slice(target_np, pred_np)

    case_name = _safe_name(case_name)
    mask_name = _safe_name(mask_name if mask_name is not None else "mask")

    visible_modal_ids = [m for m in range(len(mask_np)) if mask_np[m]]

    # =========================
    # Figure 0: 保存四种模态原始图片
    # =========================
    num_raw_modalities = x_np.shape[0]

    # =========================
    # Figure 0: 四种模态分别保存
    # =========================
    num_raw_modalities = min(4, x_np.shape[0])

    for m in range(num_raw_modalities):
        img2d = _norm_img_2d(x_np[m, :, :, slice_idx])

        if m < len(MODAL_NAMES):
            title = MODAL_NAMES[m]
        else:
            title = f"mod{m}"

        if m < len(mask_np):
            title_show = f"{title} (on)" if bool(mask_np[m]) else f"{title} (off)"
        else:
            title_show = title

        fig, ax = plt.subplots(1, 1, figsize=(4, 4))

        _imshow_slice(
            ax,
            img2d,
            title_show,
            cmap="gray",
        )

        fig.tight_layout()
        fig.savefig(
            os.path.join(
                out_dir,
                f"{case_name}_{mask_name}_z{slice_idx}_raw_{_safe_name(title)}.png"
            ),
            dpi=220,
            bbox_inches="tight",
        )
        plt.close(fig)

    # =========================
    # Figure 1: T2底图 + GT / Pred 半透明叠加
    # =========================
    t2_id = _get_t2_modality_id(modal_names, x_np)

    # 如果 x_case 没有 t2_id，兜底用第一个模态
    if t2_id >= x_np.shape[0]:
        t2_id = 0

    t2_slice = x_np[t2_id, :, :, slice_idx]
    gt_slice = target_np[:, :, slice_idx]
    pred_slice = pred_np[:, :, slice_idx]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5))

    _imshow_slice(
        axes[0],
        _norm_img_2d(t2_slice),
        f"Base: {modal_names[t2_id]}",
        cmap="gray",
    )

    _imshow_seg_overlay(
        axes[1],
        t2_slice,
        gt_slice,
        "GT overlay",
        alpha=overlay_alpha,
    )

    _imshow_seg_overlay(
        axes[2],
        t2_slice,
        pred_slice,
        "Pred overlay",
        alpha=overlay_alpha,
    )

    fig.suptitle(f"{case_name} | {mask_name} | z={slice_idx}", fontsize=11)
    fig.tight_layout()
    fig.savefig(
        os.path.join(out_dir, f"{case_name}_{mask_name}_z{slice_idx}_overlay.png"),
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(fig)

    # =========================
    # Figure 2: 各可用模态融合权重图
    # =========================
    if alpha_modal_case is not None:
        alpha_np = alpha_modal_case.detach().cpu().numpy()  # [4,H,W,Z]

        n_cols = len(visible_modal_ids)
        fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.2))
        if n_cols == 1:
            axes = [axes]

        for col, m in enumerate(visible_modal_ids):
            alpha2d = alpha_np[m, :, :, slice_idx]
            _imshow_slice(
                axes[col],
                alpha2d,
                f"alpha {modal_names[m]}",
                cmap="viridis",
                vmin=0.0,
                vmax=1.0,
                add_colorbar=True,
            )

        fig.suptitle(f"Fusion weights | {case_name} | {mask_name} | z={slice_idx}", fontsize=11)
        fig.tight_layout()
        fig.savefig(
            os.path.join(out_dir, f"{case_name}_{mask_name}_z{slice_idx}_alpha.png"),
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)

        if save_npz:
            np.savez_compressed(
                os.path.join(out_dir, f"{case_name}_{mask_name}_z{slice_idx}_vis_data.npz"),
                slice_idx=slice_idx,
                mask=mask_np,
                pred=pred_np,
                target=target_np,
                alpha_modal=alpha_np,
            )
    # =========================
    # Figure 3: 类别特异 alpha
    # alpha_cls_case: [4, C, H, W, Z]
    # =========================
    if alpha_cls_case is not None:
        alpha_cls_np = alpha_cls_case.detach().cpu().numpy()

        if class_names is None:
            class_names = [f"class{c}" for c in range(alpha_cls_np.shape[1])]

        # 只画指定类别，默认画前景 1,2,3
        for cls_id in alpha_class_ids:
            if cls_id < 0 or cls_id >= alpha_cls_np.shape[1]:
                continue

            n_cols = len(visible_modal_ids)
            fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols, 3.2))
            if n_cols == 1:
                axes = [axes]

            for col, m in enumerate(visible_modal_ids):
                alpha2d = alpha_cls_np[m, cls_id, :, :, slice_idx]

                _imshow_slice(
                    axes[col],
                    alpha2d,
                    f"alpha {modal_names[m]} | {class_names[cls_id]}",
                    cmap="viridis",
                    vmin=0.0,
                    vmax=1.0,
                    add_colorbar=True,
                )

            fig.suptitle(
                f"Class-specific fusion weights | {case_name} | {mask_name} | "
                f"{class_names[cls_id]} | z={slice_idx}",
                fontsize=11
            )
            fig.tight_layout()
            fig.savefig(
                os.path.join(
                    out_dir,
                    f"{case_name}_{mask_name}_z{slice_idx}_alpha_{class_names[cls_id]}.png"
                ),
                dpi=200,
                bbox_inches="tight",
            )
            plt.close(fig)

class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count

def test_dice_hd95_softmax(
        test_loader,
        model,
        dataname='BraTS/BRATS2020',
        feature_mask=None,
        mask_name=None,
        csv_name=None,
        visualize=False,
        vis_dir=None,
        vis_num=2,
        vis_save_npz=True,
        only_case_name=None,
        ):

    H, W, T = 240, 240, 155
    model.eval()
    vals_dice_evaluation = AverageMeter()
    vals_hd95_evaluation = AverageMeter()
    vals_separate = AverageMeter()
    one_tensor = torch.ones(1, patch_size, patch_size, patch_size).float().cuda()

    if dataname in ['BRATS2023','BRATS2020', 'BRATS2018']:
        num_cls = 4
        class_evaluation= 'whole', 'core', 'enhancing', 'enhancing_postpro'
        class_separate = 'ncr_net', 'edema', 'enhancing'
    # elif dataname == 'BraTS/BRATS2015':
    #     num_cls = 5
    #     class_evaluation= 'whole', 'core', 'enhancing', 'enhancing_postpro'
    #     class_separate = 'necrosis', 'edema', 'non_enhancing', 'enhancing'

    for i, data in enumerate(test_loader):
        names = data[-1]

        # ============================================================
        # Optional: only test selected case, e.g. BraTS2021_01160
        # ============================================================
        if only_case_name is not None:
            keep_indices = [
                k for k, name in enumerate(names)
                if _case_name_match(name, only_case_name)
            ]

            # 当前 batch 没有目标样本，直接跳过，不做 forward
            if len(keep_indices) == 0:
                continue

            keep_indices = torch.as_tensor(keep_indices, dtype=torch.long)

            x_cpu = data[0]
            target_cpu = data[1]

            x = x_cpu.index_select(0, keep_indices).cuda(non_blocking=True)
            target = target_cpu.index_select(0, keep_indices).cuda(non_blocking=True)
            names = [names[k] for k in keep_indices.tolist()]
        else:
            target = data[1].cuda(non_blocking=True)
            x = data[0].cuda(non_blocking=True)

        if feature_mask is not None:
            mask = torch.from_numpy(np.array(feature_mask))
            mask = torch.unsqueeze(mask, dim=0).repeat(len(names), 1)
        else:
            mask = data[2]
            if only_case_name is not None:
                mask = mask.index_select(0, keep_indices)

        mask = mask.cuda(non_blocking=True)
        _, _, H, W, Z = x.size()
        #########get h_ind, w_ind, z_ind for sliding windows
        h_cnt = np.int_(np.ceil((H - patch_size) / (patch_size * (1 - 0.5))))
        h_idx_list = range(0, h_cnt)
        h_idx_list = [h_idx * np.int_(patch_size * (1 - 0.5)) for h_idx in h_idx_list]
        h_idx_list.append(H - patch_size)

        w_cnt = np.int_(np.ceil((W - patch_size) / (patch_size * (1 - 0.5))))
        w_idx_list = range(0, w_cnt)
        w_idx_list = [w_idx * np.int_(patch_size * (1 - 0.5)) for w_idx in w_idx_list]
        w_idx_list.append(W - patch_size)

        z_cnt = np.int_(np.ceil((Z - patch_size) / (patch_size * (1 - 0.5))))
        z_idx_list = range(0, z_cnt)
        z_idx_list = [z_idx * np.int_(patch_size * (1 - 0.5)) for z_idx in z_idx_list]
        z_idx_list.append(Z - patch_size)

        #####compute calculation times for each pixel in sliding windows
        weight1 = torch.zeros(1, 1, H, W, Z).float().cuda()
        for h in h_idx_list:
            for w in w_idx_list:
                for z in z_idx_list:
                    weight1[:, :, h:h+patch_size, w:w+patch_size, z:z+patch_size] += one_tensor
        weight = weight1.repeat(len(names), num_cls, 1, 1, 1)

        #####evaluation
        pred = torch.zeros(len(names), num_cls, H, W, Z).float().cuda()
        model.module.is_training = False

        alpha_full = None

        if visualize:
            # alpha_full: [B, 4, num_cls, H, W, Z]
            # 保存每个模态、每个类别的融合权重
            alpha_full = torch.zeros(len(names), 4, num_cls, H, W, Z).float().cuda()

        for h in h_idx_list:
            for w in w_idx_list:
                for z in z_idx_list:
                    x_input = x[:, :, h:h + patch_size, w:w + patch_size, z:z + patch_size]

                    pred_part = model(x_input, mask)
                    pred[:, :, h:h + patch_size, w:w + patch_size, z:z + patch_size] += pred_part

                    if visualize:
                        # DataParallel(Model) -> model.module.dsnet 是 Ensemble
                        dsnet_ensemble = getattr(model.module, "dsnet", None)
                        alpha_part = getattr(dsnet_ensemble, "last_fusion_alpha", None)

                        if alpha_part is not None:
                            # alpha_part: [B, 4, num_cls, p, p, p]
                            alpha_full[
                            :, :, :,
                            h:h + patch_size,
                            w:w + patch_size,
                            z:z + patch_size
                            ] += alpha_part.detach()
        pred = pred / weight
        pred = pred[:, :, :H, :W, :Z]
        pred = torch.argmax(pred, dim=1)

        if visualize and alpha_full is not None:
            alpha_full = alpha_full[:, :, :, :H, :W, :Z]

            # weight1: [1, 1, H, W, Z]
            # unsqueeze 后可以 broadcast 到 [B, 4, num_cls, H, W, Z]
            alpha_div = weight1[:, None, :, :, :, :].clamp_min(1.0)
            alpha_full = alpha_full / alpha_div

            # 兼容原来的总体 alpha 图：类别维平均
            alpha_modal = alpha_full.mean(dim=2)  # [B, 4, H, W, Z]
        else:
            alpha_full = None
            alpha_modal = None

        if dataname in ['BRATS2023','BRATS2020', 'BRATS2018']:
            scores_separate, scores_evaluation = softmax_output_dice_class4(pred, target)
            scores_hd95 = np.array(cal_hd95(pred[0].cpu().numpy(), target[0].cpu().numpy()))

        for k, name in enumerate(names):
            msg = 'Subject {}/{}, {}/{}'.format((i+1), len(test_loader), (k+1), len(names))
            msg += '{:>20}, '.format(name)

            if visualize and vals_dice_evaluation.count < vis_num:
                if vis_dir is None:
                    cur_vis_dir = os.path.join("test_vis", str(mask_name))
                else:
                    cur_vis_dir = os.path.join(vis_dir, str(mask_name))

                alpha_case = None
                alpha_cls_case = None

                if alpha_modal is not None:
                    alpha_case = alpha_modal[k]  # [4,H,W,Z]

                if alpha_full is not None:
                    alpha_cls_case = alpha_full[k]  # [4,num_cls,H,W,Z]

                save_dsnet_test_visualization(
                    x_case=x[k],
                    target_case=target[k],
                    pred_case=pred[k],
                    mask_case=mask[k],
                    alpha_modal_case=alpha_case,
                    alpha_cls_case=alpha_cls_case,
                    out_dir=cur_vis_dir,
                    case_name=name,
                    mask_name=mask_name,
                    slice_idx=None,
                    save_npz=False,
                    alpha_class_ids=(1, 2, 3),
                    class_names=["bg", "ncr_net", "edema", "enhancing"],
                    modal_names=MODAL_NAMES,
                    overlay_alpha=0.58,
                )

            vals_separate.update(scores_separate[k])
            vals_dice_evaluation.update(scores_evaluation[k])
            vals_hd95_evaluation.update(scores_hd95)
            msg += 'DSC: '
            msg += ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_evaluation, scores_evaluation[k])])
            msg += ', HD95: '
            msg += ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_evaluation, scores_hd95)])
            # file = open(csv_name, "a+")
            # csv_writer = csv.writer(file)
            # # csv_writer.writerow([scores_evaluation[k][0], scores_evaluation[k][1], scores_evaluation[k][2],scores_evaluation[k][3],\
            # #     scores_hd95[0], scores_hd95[1], scores_hd95[2], scores_hd95[3]])
            # csv_writer.writerow(
            #     [vals_dice_evaluation.avg[0], vals_dice_evaluation.avg[1], vals_dice_evaluation.avg[2], vals_dice_evaluation.avg[3], \
            #      vals_hd95_evaluation.avg[0], vals_hd95_evaluation.avg[1], vals_hd95_evaluation.avg[2], vals_hd95_evaluation.avg[3]])
            # file.close()
            #msg += ',' + ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_separate, scores_separate[k])])

            logging.info(msg)
    if vals_dice_evaluation.count == 0:
        logging.warning(
            f"No test sample matched only_case_name={only_case_name}. "
            f"Please check case name."
        )
        model.train()
        return None, None
    msg = 'Average scores:'
    msg += ' DSC: '
    msg += ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_evaluation, vals_dice_evaluation.avg)])
    msg += ', HD95: '
    msg += ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_evaluation, vals_hd95_evaluation.avg)])
    #msg += ',' + ', '.join(['{}: {:.4f}'.format(k, v) for k, v in zip(class_separate, vals_evaluation.avg)])
    print(msg)
    logging.info(msg)
    file = open(csv_name, "a+")
    csv_writer = csv.writer(file)
    csv_writer.writerow(
        [vals_dice_evaluation.avg[0], vals_dice_evaluation.avg[1], vals_dice_evaluation.avg[2],
         vals_dice_evaluation.avg[3],
         vals_hd95_evaluation.avg[0], vals_hd95_evaluation.avg[1], vals_hd95_evaluation.avg[2],
         vals_hd95_evaluation.avg[3]])
    file.close()
    model.train()
    return vals_dice_evaluation.avg, vals_hd95_evaluation.avg


