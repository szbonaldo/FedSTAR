import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import tanh


@torch.no_grad()
def modality_confidence_from_logits_gt(prob, target, eps=1e-6):
    # 取 GT 类别上的预测概率
    gt_prob = (prob * target).sum(dim=1)  # (B,C,D,H,W)
    # 所有体素均值
    conf = gt_prob.mean().clamp(min=eps)
    return conf


def ogm_ge_alphas(aux_probs_dict, target, mask, eps=1e-6):
    """
    aux_logits_dict: dict of modality -> logits (B,C,D,H,W)
    target: (B,D,H,W)
    mask: (B,4) bool
    """
    names = ["flair", "t1ce", "t1", "t2"]
    alpha = 0.2

    # 判断哪些模态在 batch 中存在
    present = {n: bool(mask[:, i].any().item())
               for i, n in enumerate(names)}

    # 1️⃣ 计算每个模态的 GT-based confidence
    conf = {}
    for i, n in enumerate(names):
        if present[n]:
            conf[n] = modality_confidence_from_logits_gt(
                aux_probs_dict[i], target, eps
            )
        else:
            conf[n] = torch.tensor(0.0, device=target.device)

    # 2️⃣ 只在 present 的模态里算均值
    conf_vals = torch.stack([conf[n] for n in names if present[n]], dim=0)
    mean_conf = conf_vals.mean().clamp(min=eps)

    # 3️⃣ OGM + GE 规则
    alphas = {}
    for n in names:
        if not present[n]:
            alphas[n] = torch.tensor(0.0, device=target.device)
            continue

        # ratio > 1 : 强模态
        ratio = (conf[n] / mean_conf).clamp(min=eps)
        # OGM
        if ratio > 1:
            coeff = 1 - tanh(alpha * ratio)
        else:
            coeff = torch.tensor(1., device="cuda")
        alphas[n] = coeff.detach()

    return alphas, present
