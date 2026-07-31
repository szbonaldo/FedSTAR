import torch
import math
import torch.nn.functional as F


def shapley_weight(s_size: int, k: int) -> float:
    return math.factorial(s_size) * math.factorial(k - s_size - 1) / math.factorial(k)


@torch.no_grad()
def compute_phi_m_from_x_and_mask(
    model,
    x,          # (B, 4, D, H, W)  or your format
    mask,       # (1, 4) bool
):
    """
    返回：
      phi_full: φ(M)
      phi_m:    list 长度 4，每个是 φ^m（缺失模态位置为 0）
    """
    num_modalities = 4
    # 1 找出当前样本实际存在的模态
    present_indices = torch.nonzero(mask[0], as_tuple=False).squeeze(1).tolist()
    kp = len(present_indices)

    # 极端情况：1 个模态
    if kp == 1:
        out = model(x, mask=mask)
        phi_full = out[5]  # fuse_logits
        phi_m = [torch.zeros_like(phi_full) for _ in range(num_modalities)]
        phi_m[present_indices[0]] = phi_full
        phi_full_prob = F.softmax(phi_full, dim=1)
        phi_m_prob = []
        for i in range(num_modalities):
            if mask[0, i]:
                phi_m_prob.append(F.softmax(phi_m[i], dim=1))
            else:
                phi_m_prob.append(phi_m[i])

        return phi_full_prob, phi_m_prob

    # 2 枚举 present 模态的所有非空子集，缓存 φ(S)
    cache = {}
    full_mask_local = (1 << kp) - 1
    for subset_mask in range(1, 1 << kp):
        subset_mask_bool = torch.zeros_like(mask)
        for local_i in range(kp):
            if (subset_mask >> local_i) & 1:
                subset_mask_bool[0, present_indices[local_i]] = True
        out = model(x, mask=subset_mask_bool)
        cache[subset_mask] = out[5]  # fuse_logits
    # 3 φ(M)
    phi_full = cache[full_mask_local]
    # 4 计算每个模态的 φ^m
    phi_m = [torch.zeros_like(phi_full) for _ in range(num_modalities)]
    for local_m in range(kp):
        global_m = present_indices[local_m]
        phi_m_m = torch.zeros_like(phi_full)
        # ---- (A) S = ∅ ：单模态输出 φ({m}) ----
        # local subset mask for {m} is (1 << local_m)
        w0 = math.factorial(0) * math.factorial(kp - 1) / math.factorial(kp)  # = 1/kp
        phi_m_m += w0 * cache[1 << local_m]
        for subset_mask in range(1, 1 << kp):
            if (subset_mask >> local_m) & 1:
                continue  # S 不能包含 m
            subset_with_m = subset_mask | (1 << local_m)
            s_size = bin(subset_mask).count("1")
            w = shapley_weight(s_size, kp)
            phi_m_m += w * (cache[subset_with_m] - cache[subset_mask])
        phi_m[global_m] = phi_m_m

    phi_full_prob = F.softmax(phi_full, dim=1)
    phi_m_prob = []
    for i in range(num_modalities):
        if mask[0, i]:
            phi_m_prob.append(F.softmax(phi_m[i], dim=1))
        else:
            phi_m_prob.append(phi_m[i])  # 全0

    return phi_full_prob, phi_m_prob
