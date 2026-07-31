import logging
from collections import OrderedDict
from copy import deepcopy

import numpy as np
import torch.nn.functional as F
import torch
from matplotlib import pyplot as plt
from torch import nn

from utils import criterions
from utils.GC.CAGrad import cagrad
from utils.GC.FairGrad import fairgrad
from utils.GC.MGDA import MinNormSolver
from utils.GC.PCGrad import _project_conflicting
from utils.GC.NashMTL import NashMTL
from utils.Ours_with_grad import maximize_product_projection


@torch.no_grad()
def find_large_acute_subset_mean_u(vs: torch.Tensor, restarts: int = 30, eps: float = 1e-8):
    """
    vs: (n, d) torch.Tensor
    return:
      u: (d,) unit vector, direction = mean of selected subset
      idx: (k,) long tensor, indices of selected subset
    约束：子集内两两夹角 < 90°  <=>  dot(v_i, v_j) > 0
    目标：k 尽可能大（启发式近似）
    """
    assert vs.dim() == 2
    device = vs.device
    n, d = vs.shape

    # 归一化只用于角度判断（不改变符号）
    V = vs / (vs.norm(dim=1, keepdim=True) + eps)  # (n,d)

    # 建图：A[i,j] = True 表示 i 和 j 夹角 < 90°
    # 严格 <90 用 >0；若允许 <=90 可用 >=0（但会出现边界不稳定）
    A = (V @ V.t()) > 0
    A.fill_diagonal_(False)

    # 预先算每个点的度数，作为贪心排序依据
    deg = A.sum(dim=1)

    def greedy_clique_from(seed: int):
        """
        从某个 seed 开始，贪心扩展一个“团”（子集内两两相连）
        """
        clique = [seed]
        # 候选：必须与 clique 中所有点相连
        cand = A[seed].clone()

        while True:
            cand_idx = cand.nonzero(as_tuple=False).squeeze(1)
            if cand_idx.numel() == 0:
                break

            # 选一个“最有希望扩展”的点：在候选子图中度数最大
            # （也可随机选，提高多样性）
            sub_deg = A[cand_idx][:, cand_idx].sum(dim=1)
            pick = cand_idx[sub_deg.argmax()].item()

            clique.append(pick)

            # 更新候选：必须同时与新加入的 pick 相连（并且仍与之前所有相连）
            cand = cand & A[pick]
            cand[pick] = False  # 不要重复选

        return torch.tensor(clique, device=device, dtype=torch.long)

    best = None

    # 多次重启：不同起点可能得到不同大小的团
    # 起点策略：优先从高 degree 点开始 + 混入随机
    top = torch.topk(deg, k=min(n, max(10, restarts))).indices.tolist()
    seeds = top + torch.randint(0, n, (max(0, restarts - len(top)),), device=device).tolist()

    for s in seeds[:restarts]:
        idx = greedy_clique_from(int(s))
        if (best is None) or (idx.numel() > best.numel()):
            best = idx

    if best is None or best.numel() == 0:
        # 退化情况：至少返回一个向量
        best = torch.tensor([deg.argmax().item()], device=device, dtype=torch.long)

    mean_vec = vs[best].mean(dim=0)
    u = mean_vec / (mean_vec.norm() + eps)
    return u, best


@torch.no_grad()
def weighted_merge_params(client_states, weights, keys, glob_old):
    """
    client_states: list of state_dict
    weights: tensor shape (num_clients,) non-negative
    keys: list of parameter names to merge
    return merged: dict for these keys
    """
    w = weights.clone()
    w = torch.clamp(w, min=0)
    denom = w.sum().clamp_min(1e-12)

    merged = OrderedDict()
    logging.info(f'keys:{keys}')
    # all_clients_update = torch.tensor([[],[],[],[]])
    all_clients_update = [torch.tensor([]) for _ in range(4)]
    old = torch.tensor([])
    for k in keys:
        flag = 0
        acc = None
        for i, st in enumerate(client_states):
            if k not in st:
                continue
            flag = 1
            all_clients_update[i] = torch.cat([all_clients_update[i], st[k].flatten()])
            t = st[k]
            if acc is None:
                acc = (w[i] / denom) * t
            else:
                acc = acc + (w[i] / denom) * t
        if acc is not None:
            merged[k] = acc
        if flag == 1:
            old = torch.cat([old, glob_old[k].flatten().cpu()])
    all_clients_update = torch.stack(all_clients_update, dim=0)
    for i in range(len(all_clients_update)):
        all_clients_update[i] = all_clients_update[i] - old
    x_abs = all_clients_update.abs()
    col_sum = x_abs.sum(dim=0)  # shape: (num_cols,)
    k = max(1, int(0.01 * col_sum.shape[0]))
    topk_values, topk_indices = torch.topk(col_sum, k)
    similarity = torch.cosine_similarity(all_clients_update[:, topk_indices].unsqueeze(1), all_clients_update[:, topk_indices].unsqueeze(0), dim=2)
    logging.info(similarity)
    return merged


@torch.no_grad()
def extract_shared_update_vector(
        client_state,
        server_state
):
    vecs = []
    slices = []
    # not_shared_prefix = {"module.flair", "module.t1ce", "module.t1", "module.t2", "module.decoder_sep"}
    not_shared_prefix = {"module.flair", "module.t1ce", "module.t1", "module.t2"}
    for k, v_client in client_state.items():
        for pre in not_shared_prefix:
            if k.startswith(pre):
                break
        else:
            v_server = server_state[k]
            delta = (v_client.cuda() - v_server).detach().reshape(-1)
            vecs.append(delta)
            slices.append((k, v_client.shape, delta.numel()))
    if len(vecs) == 0:
        raise ValueError(f"No parameters found without prefix '{not_shared_prefix}'")

    v_i = torch.cat(vecs, dim=0)  # (D,)
    return v_i, slices


# MODS = ["flair", "t1ce", "t1", "t2", "sep"]
# ENC_PREFIX = {
#     "flair": "module.flair_",
#     "t1ce": "module.t1ce_",
#     "t1": "module.t1_",
#     "t2": "module.t2_",
#     "sep": "module.decoder_sep"
# }
MODS = ["flair", "t1ce", "t1", "t2"]
ENC_PREFIX = {
    "flair": "module.flair_",
    "t1ce": "module.t1ce_",
    "t1": "module.t1_",
    "t2": "module.t2_"
}

def keys_with_prefix(state_dict, prefix: str):
    return [k for k in state_dict.keys() if k.startswith(prefix)]

def project_and_sum(v_list, u):
    alpha = v_list @ u
    v_agg = (alpha.sum()) * u
    return v_agg

@torch.no_grad()
def unflatten_shared_params(flat_vec, slices):
    """
    flat_vec: Tensor(D,)
    slices: list of (name, shape, numel)
    return:
      param_dict: dict {name: Tensor(shape)}
    """
    out = {}
    offset = 0
    for name, shape, numel in slices:
        part = flat_vec[offset : offset + numel]
        out[name] = part.view(shape)
        offset += numel

    assert offset == flat_vec.numel()
    return out


def federated_aggregate_mmformer(
    args,
    server_state,
    client_states,     # list[dict], len=4
    w_list,            # list[list[float]] shape (4,4) -> [[a,b,c,d], ...]
    v_list,             # list[Tensor] len=4, each (d,)
    shared_slices,
    na,
    all_counters
):
    device = next(iter(client_states[0].values())).device

    # ---- A) encoder: 按 w_i 聚合（不按样本量） ----
    global_state = deepcopy(server_state)
    # W = torch.tensor(w_list, device=device, dtype=torch.float32)  # (C,4)
    W = all_counters.to(device=device, dtype=torch.float32)  # timesfuse
    logging.info(W)
    # W = torch.tensor([[8., 36., 184., 28.],
    #                   [44., 188., 176., 68.],
    #                   [16., 84., 200., 88.],
    #                   [24., 164., 192., 100.]], device=device, dtype=torch.float32)
    # W = torch.tensor([[1., 1., 1., 1.],
    #                   [1., 1., 1., 1.],
    #                   [1., 1., 1., 1.],
    #                   [1., 1., 1., 1.]], device=device, dtype=torch.float32)
    # W = torch.tensor([[3., 22., 18., 28.],
    #                   [1., 3., 35., 19.],
    #                   [11., 33., 15., 6.],
    #                   [30., 18., 23., 13.]], device=device, dtype=torch.float32)    #8531
    for m_idx, m in enumerate(MODS):
        prefix = ENC_PREFIX[m]
        # 收集所有该 prefix 下的 keys（以第0个客户端为参考；你也可取并集）
        keys = keys_with_prefix(client_states[0], prefix)
        merged = weighted_merge_params(
            client_states=deepcopy(client_states),
            weights=W[:, m_idx],
            keys=keys,
            glob_old=global_state
        )
        global_state.update(merged)

    # if args.MGDA:
    #     sol_vec, nd = MinNormSolver.find_min_norm_element_FW(v_list)
    #     v = torch.stack(v_list, dim=0)
    #     logging.info(f"sol_vec:{sol_vec}")
    #     agg_delta = (torch.tensor(sol_vec).unsqueeze(1).cuda() * v).sum(dim=0)
    # if args.PCGrad:
    #     agg_delta = _project_conflicting(v_list)
    # if args.CAGrad:
    #     agg_delta = cagrad(v_list, args.n_clients)
    # if args.NashMTL:
    #     weight = na.get_weighted_loss(G=v_list)
    #     weight = weight / weight.sum()
    #     logging.info(f"weight:{weight}")
    #     agg_delta = (torch.tensor(weight).unsqueeze(1).cuda() * v_list).sum(dim=0)
    # if args.FairGrad:
    #     agg_delta = fairgrad(v_list, args.n_clients)

    # ---- B~E) shared: 先算 alpha（样本量 * 投影权重）再聚合 ----
    if args.topk:
        C, D = v_list.shape
        device = v_list.device

        # sep/fuse
        group_prefixes = {
            "sep": ("module.decoder_sep",),
            "multi": ("module.multimodal_",),
            # "fuse": ("module.multimodal_", "module.decoder_fuse",),
            "fuse": ("module.decoder_fuse",),
        }
        group2idx = build_group_col_indices(shared_slices, group_prefixes)

        if group2idx["sep"] is not None:
            idx_sep = group2idx["sep"].to(device)
            logging.info(len(idx_sep))
            v_sep = v_list[:, idx_sep]  # (C, D_sep)
            col_var_sep = v_sep.var(dim=0, unbiased=False)  # (D_sep,)

        if group2idx["fuse"] is not None:
            idx_fuse = group2idx["fuse"].to(device)
            logging.info(len(idx_fuse))
            v_fuse = v_list[:, idx_fuse]  # (C, D_fuse)
            col_var_fuse = v_fuse.var(dim=0, unbiased=False)  # (D_fuse,)

        if group2idx["multi"] is not None:
            idx_multi = group2idx["multi"].to(device)
            logging.info(len(idx_multi))
            v_multi = v_list[:, idx_multi]  # (C, D_fuse)
            col_var_multi = v_multi.var(dim=0, unbiased=False)  # (D_fuse,)

        def topk_cols_by_var(col_var, ratio):
            k = max(1, int(col_var.numel() * ratio))
            return torch.topk(col_var, k=k, largest=True, sorted=False).indices

        ratio_sep = 0.01
        ratio_fuse = 0.01
        ratio_multi = 0.01

        idx_sel_sep = idx_sep[topk_cols_by_var(col_var_sep, ratio_sep)]
        idx_sel_fuse = idx_fuse[topk_cols_by_var(col_var_fuse, ratio_fuse)]
        idx_sel_multi = idx_multi[topk_cols_by_var(col_var_multi, ratio_multi)]

        # 合并成最终选中的列（用于计算 u 的子矩阵）
        idx_topk = torch.cat([t for t in [idx_sel_sep, idx_sel_multi, idx_sel_fuse]], dim=0)

        # # all shared
        # # 1) 计算每一列方差：Var over clients
        # # unbiased=False 更稳定（小C时不会放大）
        # # var
        # col_var = v_list.var(dim=0, unbiased=False)  # (D,)
        # # # abs
        # # col_var = abs(v_list).mean(dim=0)
        #
        # # 2) 选 topk 列
        # K = max(1, int(D * float(args.topk_ratio)))
        # idx_topk = torch.topk(col_var, k=K, largest=True, sorted=False).indices  # (K,)

        # statistic
        K = max(1, int(D * float(args.topk_ratio)))
        col_varall = v_list.var(dim=0, unbiased=False)  # (D,)
        col_sumall = abs(v_list).mean(dim=0)
        idx_topvarall = torch.topk(col_varall, k=K, largest=True, sorted=False).indices  # (K,)
        idx_topsumall = torch.topk(col_sumall, k=K, largest=True, sorted=False).indices  # (K,)
        from_b = torch.isin(idx_topvarall, idx_sep)
        from_c = torch.isin(idx_topvarall, idx_fuse)
        from_f = torch.isin(idx_topvarall, idx_multi)
        ratio_b = from_b.float().mean().item()
        ratio_c = from_c.float().mean().item()
        ratio_f = from_f.float().mean().item()
        logging.info(f"var来自sep的比例: {ratio_b:.3f}")
        logging.info(f"var来自fuse的比例: {ratio_c:.3f}")
        logging.info(f"var来自multi的比例: {ratio_f:.3f}")
        from_d = torch.isin(idx_topsumall, idx_sep)
        from_e = torch.isin(idx_topsumall, idx_fuse)
        from_g = torch.isin(idx_topsumall, idx_multi)
        ratio_d = from_d.float().mean().item()
        ratio_e = from_e.float().mean().item()
        ratio_g = from_g.float().mean().item()
        logging.info(f"sum来自sep的比例: {ratio_d:.3f}")
        logging.info(f"sum来自fuse的比例: {ratio_e:.3f}")
        logging.info(f"sum来自multi的比例: {ratio_g:.3f}")

        # # 3) 切出子空间
        # V_topk_sep = v_list[:, idx_sel_sep]
        # V_topk_fuse = v_list[:, idx_sel_fuse]
        # V_topk_multi = v_list[:, idx_sel_multi]
        # u_sep = maximize_product_projection(V_topk_sep, iters=800, lr=0.05)
        # u_fuse = maximize_product_projection(V_topk_fuse, iters=800, lr=0.05)
        # u_multi = maximize_product_projection(V_topk_multi, iters=800, lr=0.05)
        # mean_vs_sep = V_topk_sep.mean(dim=0)
        # mean_vs_fuse = V_topk_fuse.mean(dim=0)
        # mean_vs_multi = V_topk_multi.mean(dim=0)
        # logging.info(torch.cosine_similarity(mean_vs_sep.unsqueeze(0), u_sep.unsqueeze(0)))
        # logging.info(torch.cosine_similarity(mean_vs_fuse.unsqueeze(0), u_fuse.unsqueeze(0)))
        # logging.info(torch.cosine_similarity(mean_vs_multi.unsqueeze(0), u_multi.unsqueeze(0)))
        # similarity_sep = torch.cosine_similarity(V_topk_sep.unsqueeze(1), V_topk_sep.unsqueeze(0), dim=-1)
        # similarity_fuse = torch.cosine_similarity(V_topk_fuse.unsqueeze(1), V_topk_fuse.unsqueeze(0), dim=-1)
        # similarity_multi = torch.cosine_similarity(V_topk_multi.unsqueeze(1), V_topk_multi.unsqueeze(0), dim=-1)
        # logging.info(similarity_sep)
        # logging.info(similarity_fuse)
        # logging.info(similarity_multi)
        # # alpha_sep = V_topk_sep @ u_sep
        # alpha_fuse = V_topk_fuse @ u_fuse
        # alpha_multi = V_topk_multi @ u_multi
        # # shared change
        # # v_agg_sep = (alpha_sep.sum()) * u_sep / 4  # /client_num
        # # v_agg_fuse = (alpha_fuse.sum()) * u_fuse / 4  # /client_num
        # v_agg_multi = (alpha_multi.sum()) * u_multi / 4  # /client_num
        # # 5) 其余维度：直接列均值（FedAvg）
        # avg_all = v_list.mean(dim=0)  # (D,)
        # agg_delta = avg_all.clone()
        # # agg_delta[idx_sel_sep] = v_agg_sep
        # # agg_delta[idx_sel_fuse] = v_agg_fuse
        # agg_delta[idx_sel_multi] = v_agg_multi

        V_topk = v_list[:, idx_topk]  # (C, K)
        u = maximize_product_projection(V_topk, iters=800, lr=0.05)
        mean_vs = V_topk.mean(dim=0)
        logging.info(torch.cosine_similarity(mean_vs.unsqueeze(0), u.unsqueeze(0)))
        similarity = torch.cosine_similarity(V_topk.unsqueeze(1), V_topk.unsqueeze(0), dim=-1)
        logging.info(similarity)
        alpha = V_topk @ u
        # shared change
        v_agg = (alpha.sum()) * u / 4 # /client_num
        # 5) 其余维度：直接列均值（FedAvg）
        avg_all = v_list.mean(dim=0)  # (D,)
        agg_delta = avg_all.clone()
        agg_delta[idx_topk] = v_agg
    else:
        # # szb version
        # u = maximize_product_projection(v_list, iters=800, lr=0.05)
        # mean_vs = v_list.mean(dim=0)
        # logging.info(torch.cosine_similarity(mean_vs.unsqueeze(0), u.unsqueeze(0)))
        # similarity = torch.cosine_similarity(v_list.unsqueeze(1), v_list.unsqueeze(0), dim=-1)
        # logging.info(similarity)
        # alpha = v_list @ u
        # # shared change
        # v_agg = (alpha.sum()) * u / 4  # /client_num
        # # v_agg = (alpha.sum()) * u  # /client_num
        # agg_delta = v_agg

        # yan version
        # u, idx = find_large_acute_subset_mean_u(v_list)
        idx = torch.tensor([0, 1, 2, 3])
        v_agg = v_list[idx].mean(dim=0)
        # v_agg = v_list[idx].sum(dim=0)
        logging.info(idx)
        # similarity = torch.cosine_similarity(v_list.unsqueeze(1), v_list.unsqueeze(0), dim=-1)
        # logging.info(similarity)
        agg_delta = v_agg

    # server_state 是旧的 global state_dict
    shared_update = unflatten_shared_params(agg_delta, shared_slices)
    new_server_state = deepcopy(global_state)
    for name, delta in shared_update.items():
        new_server_state[name] = server_state[name] + delta
    global_state.update(new_server_state)
    print(len(global_state))

    return global_state


def check_gradients(model):
    no_grad = []
    zero_grad = []
    has_grad = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            no_grad.append(name)
        elif p.grad is None:
            no_grad.append(name)
        elif torch.all(p.grad == 0):
            zero_grad.append(name)
        else:
            has_grad.append(name)

    print(f"[HAS GRAD] {len(has_grad)}")
    print(f"[NO GRAD] {len(no_grad)}")
    print(f"[ZERO GRAD] {len(zero_grad)}")

    # # 可选：打印具体名字（建议先只看 shared / decoder）
    # for n in no_grad:
    #     print("NO GRAD:", n)
    # for n in zero_grad:
    #     print("ZERO GRAD:", n)


def build_group_col_indices(shared_slices, group_prefixes):
    """
    shared_slices: list[(k, shape, numel)]  与 v_i 拼接顺序一致
    group_prefixes: dict[str, tuple[str,...]]
        例如 {"sep": ("module.decoder_sep",), "fuse": ("module.decoder_fuse", "module.decoder")}
    return:
        group2idx: dict[str, 1D LongTensor]  每组对应的列索引（在展平向量 v_i 里的位置）
    """
    group_ranges = {g: [] for g in group_prefixes}
    offset = 0
    for k, shape, numel in shared_slices:
        seg = slice(offset, offset + numel)
        for g, prefixes in group_prefixes.items():
            if any(k.startswith(p) for p in prefixes):
                group_ranges[g].append(seg)
                break
        offset += numel

    group2idx = {}
    for g, segs in group_ranges.items():
        if len(segs) == 0:
            group2idx[g] = None
            continue
        idx = torch.cat([torch.arange(s.start, s.stop) for s in segs], dim=0).long()
        group2idx[g] = idx
    return group2idx


def fuse_predictions(gt, p_list, q_list):
    """
    gt:     [1, C, D, H, W] one-hot
    p_list: list of [1, C, D, H, W] (soft predictions)
    q_list: list of [1, C, D, H, W] (one-hot predictions)
    """
    ref = p_list[0]
    dtype = ref.dtype
    device = ref.device
    gt = gt.to(device=device, dtype=dtype)
    p_list = [p.to(device=device, dtype=dtype) for p in p_list]
    q_list = [q.to(device=device, dtype=dtype) for q in q_list]  # q是one-hot的话保持float更方便

    B, C, D, H, W = gt.shape
    p_stack = torch.stack(p_list, dim=0)
    q_stack = torch.stack(q_list, dim=0)
    correct = (q_stack == gt.unsqueeze(0)).all(dim=2)
    n_mask = correct.all(dim=0)            # 全对
    m_mask = (~correct).all(dim=0)         # 全错
    o_mask = (~n_mask) & (~m_mask)         # 部分对
    n_mask_c = n_mask.unsqueeze(1).expand(B, C, D, H, W)
    m_mask_c = m_mask.unsqueeze(1).expand(B, C, D, H, W)
    o_mask_c = o_mask.unsqueeze(1).expand(B, C, D, H, W)
    p_mean_all = p_stack.mean(dim=0)  # [B, C, D, H, W]
    correct_expand = correct.unsqueeze(2)  # [K,B,1,D,H,W]
    p_correct = p_stack * correct_expand  # [K,B,C,D,H,W]
    cnt = correct_expand.sum(dim=0).clamp(min=1)  # [B,1,D,H,W]
    p_mean_correct = p_correct.sum(dim=0) / cnt  # [B,C,D,H,W]
    y = torch.empty_like(gt)
    y = torch.where(m_mask_c, gt, y)
    y = torch.where(n_mask_c, p_mean_all, y)
    # y = torch.where(n_mask_c, gt, y)    # wo all correct
    y = torch.where(o_mask_c, p_mean_correct, y)
    # y = torch.where(o_mask_c, gt, y)
    return y, n_mask, m_mask, o_mask


def visualize_fusion_regions(gt, n_mask, m_mask, o_mask, slice_idx=None, save_path='./', gt_save_path='./'):
    """
    保存两张图：
    1. gt.png   : 真实掩码
    2. mask.png : 三类区域mask
                  0=背景
                  1=全对(绿)
                  2=全错(红)
                  3=部分对(黄)

    gt:     [1, C, D, H, W] one-hot
    n_mask: [1, D, H, W]
    m_mask: [1, D, H, W]
    o_mask: [1, D, H, W]
    """

    gt_np = gt.detach().cpu()
    n_np = n_mask.detach().cpu().numpy()
    m_np = m_mask.detach().cpu().numpy()
    o_np = o_mask.detach().cpu().numpy()

    # one-hot -> 标签图
    gt_label = torch.argmax(gt_np[0], dim=0).numpy()   # [D, H, W]

    D = gt_label.shape[0]
    if slice_idx is None:
        # 默认选前景最多的切片
        area_per_slice = (gt_label > 0).sum(axis=(1, 2))
        slice_idx = int(np.argmax(area_per_slice))

    gt_slice = gt_label[slice_idx]                 # [H, W]
    n_slice = n_np[0, slice_idx].astype(np.uint8)
    m_slice = m_np[0, slice_idx].astype(np.uint8)
    o_slice = o_np[0, slice_idx].astype(np.uint8)

    # =========================
    # 1. 保存 GT 图
    # =========================
    plt.figure(figsize=(8, 8))
    plt.imshow(gt_slice, cmap="gray")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(gt_save_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close()

    # =========================
    # 2. 保存 区域mask图
    # =========================
    # 约定：
    # 0 -> 背景
    # 1 -> 全对
    # 2 -> 全错
    # 3 -> 部分对
    region_mask = np.zeros_like(gt_slice, dtype=np.uint8)
    region_mask[n_slice == 1] = 1
    region_mask[m_slice == 1] = 2
    region_mask[o_slice == 1] = 3

    # 自定义颜色：背景黑，全对绿，全错红，部分对黄
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap([
        "black",   # 0
        "lime",    # 1
        "red",     # 2
        "yellow"   # 3
    ])

    plt.figure(figsize=(8, 8))
    plt.imshow(region_mask, cmap=cmap, vmin=0, vmax=3)
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight", pad_inches=0)
    plt.close()

    print(f"GT saved to: {gt_save_path}")
    print(f"Mask saved to: {save_path}")


class MultiLabelClassifier3D(nn.Module):
    def __init__(self, in_channels=512, num_classes=4, hidden_dim=256, dropout=0.2):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(256),
            nn.ReLU(inplace=True),

            nn.Conv3d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm3d(128),
            nn.ReLU(inplace=True),

            nn.AdaptiveAvgPool3d(1)   # -> [B, 128, 1, 1, 1]
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),             # -> [B, 128]
            nn.Linear(128, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes)   # -> [B, 4]
        )

    def forward(self, x):
        """
        x: [B, 512, 5, 5, 5]
        return:
            logits: [B, 4]
        """
        x = self.features(x)
        logits = self.classifier(x)
        return logits

class LogitAdjust_Multilabel(nn.Module):
    def __init__(self, cls_num_list, num, tau=1, weight=None):
        super(LogitAdjust_Multilabel, self).__init__()
        self.cls_p_list = cls_num_list / num
        self.weight = weight

    def forward(self, x, target):
        x_m = x.clone()
        for i in range(len(self.cls_p_list)):
            x_m[:, i] = (x_m[:, i]*self.cls_p_list[i])/(x_m[:, i]*self.cls_p_list[i] + (1-x_m[:, i])*(1-self.cls_p_list[i]))
        nan_mask = torch.isnan(x_m)
        x_m[nan_mask] = 0.
        return F.binary_cross_entropy(x_m, target)


def mask_to_combo_idx(mask_1x4):
    """
    mask_1x4: [1,4] bool/tensor
    返回:
        combo_id: 1~15
        combo_idx: 0~14
    规则:
        [b0,b1,b2,b3] -> bitmask 整数
        例如 [1,0,1,1] -> 1011(binary)=11 -> combo_idx=10
    """
    bits = mask_1x4[0].long()
    combo_id = int(bits[0].item()) * 8 + int(bits[1].item()) * 4 + int(bits[2].item()) * 2 + int(bits[3].item()) * 1
    if combo_id < 1 or combo_id > 15:
        return None, None
    return combo_id, combo_id - 1


def compute_sample_b(fuse_pred_bs, sep_preds_bs, target_bs, mask_bs):
    """
    按你定义的方式计算当前样本指标:
    b = (fuse_loss - min_sep_loss) + max_sep_loss
    这里只返回 detached scalar tensor，不让权重反传到 b 的计算图里
    """
    target_bs = target_bs.cuda()
    fuse_cross_loss = criterions.softmax_weighted_loss(fuse_pred_bs, target_bs,
                                                       num_cls=4)
    fuse_dice_loss = criterions.dice_loss(fuse_pred_bs, target_bs, num_cls=4)
    fuse_loss = fuse_cross_loss + fuse_dice_loss
    sep_loss_list = torch.zeros(4).cuda().float()
    for j, sep_pred in enumerate(sep_preds_bs):
        if mask_bs[0, j]:
            sep_loss_list[j] = criterions.softmax_weighted_loss(sep_pred, target_bs,
                                                              num_cls=4) + criterions.dice_loss(
                sep_pred, target_bs, num_cls=4)
    min_sep_loss = sep_loss_list.min()
    max_sep_loss = sep_loss_list.max()
    if torch.sum(mask_bs).item() > 1:
        # b = (fuse_loss - min_sep_loss) + max_sep_loss
        b = (fuse_loss - max_sep_loss) + min_sep_loss
    else:
        b = fuse_loss
    return b.detach()