import csv
import logging
import os
import random
from collections import OrderedDict
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
from torch.backends import cudnn
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from data.data_utils import init_fn
from utils.FedAvg import FedAvg, FedAvg_GMM
import torch.nn.functional as F

from utils.GC.NashMTL import NashMTL
from utils.Ours import extract_shared_update_vector, federated_aggregate_mmformer, MultiLabelClassifier3D
from utils.local_training_init_corr import LocalUpdate
from utils.options import args_parser
from utils.predict import test_dice_hd95_softmax, AverageMeter

from utils.utils import set_seed, aggregate_modality_prototypes, compute_proto_cosine_similarity, \
    aggregate_combo_prototypes
from utils.parser import setup
from torch.utils.tensorboard import SummaryWriter
from models import rfnet, mmformer, m2ftrans, dsnet
from utils.lr_scheduler import LR_Scheduler, MultiEpochsDataLoader
from data.datasets_nii import (Brats_loadall_test_nii,
                               Brats_loadall_val_nii, Brats_loadall_train_nii_idt, Brats_loadall_metaval_nii_idt)
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"


## parse arguments
args = args_parser()
## training setup
setup(args, 'training')
os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
## checkpoints saving path
ckpts = args.savepath
os.makedirs(ckpts, exist_ok=True)

##tensorboard writer
writer = SummaryWriter(os.path.join(args.savepath, 'summary'))
##modality missing mask(flair,t1c,t1,t2)
masks_test = [[False, False, False, True], [False, True, False, False], [False, False, True, False], [True, False, False, False],
         [False, True, False, True], [False, True, True, False], [True, False, True, False], [False, False, True, True], [True, False, False, True], [True, True, False, False],
         [True, True, True, False], [True, False, True, True], [True, True, False, True], [False, True, True, True],
         [True, True, True, True]]
masks_torch = torch.from_numpy(np.array(masks_test))
mask_name = ['t2', 't1c', 't1', 'flair',
            't1cet2', 't1cet1', 'flairt1', 't1t2', 'flairt2', 'flairt1ce',
            'flairt1cet1', 'flairt1t2', 'flairt1cet2', 't1cet1t2',
            'flairt1cet1t2']
print(masks_torch.int())
masks_all = [True, True, True, True]
masks_all_torch = torch.from_numpy(np.array(masks_all))
# ##modality missing mask(flair,dwi, adc)
# masks_test = [[False, False, True], [False, True, False], [True, False, False], [True, False, True], [True, True, False], [False, True, True], [True, True, True]]
# masks_torch = torch.from_numpy(np.array(masks_test))
# mask_name = ['adc', 'dwi', 'flair', 'flairadc', 'flairdwi', 'dwiadc', 'flairdwiadc']
# print(masks_torch.int())
# masks_all = [True, True, True]
# masks_all_torch = torch.from_numpy(np.array(masks_all))


def _dsnet_key_in_group(key, group):
    if not key.startswith("module.dsnet."):
        return False

    if group == "all":
        return True

    if group == "shared_encoder":
        return any(s in key for s in [".inc.", ".down1.", ".down2.", ".down3.", ".down4."]) and ("norm_" not in key)

    if group == "shared_decoder":
        return any(s in key for s in [".up1.", ".up2.", ".up3.", ".up4."]) and ("norm_" not in key)

    if group == "out_head":
        return ".outc." in key

    if group == "norm_flair":
        return "norm_0" in key
    if group == "norm_t1ce":
        return "norm_1" in key
    if group == "norm_t1":
        return "norm_2" in key
    if group == "norm_t2":
        return "norm_3" in key

    return False


@torch.no_grad()
def _flatten_dsnet_update(client_state, server_state, group):
    vecs = []

    for k, v_client in client_state.items():
        if k not in server_state:
            continue
        if not torch.is_floating_point(v_client):
            continue
        if not _dsnet_key_in_group(k, group):
            continue

        v_server = server_state[k].detach().cpu()
        delta = v_client.detach().cpu() - v_server
        vecs.append(delta.reshape(-1))

    if len(vecs) == 0:
        return None

    return torch.cat(vecs, dim=0)


@torch.no_grad()
def log_dsnet_client_update_cosine(writer, rnd, w_locals, server_state):
    groups = [
        "all",
        "shared_encoder",
        "shared_decoder",
        "out_head",
        "norm_flair",
        "norm_t1ce",
        "norm_t1",
        "norm_t2",
    ]

    for group in groups:
        vecs = []
        valid_ids = []

        for cid, w in enumerate(w_locals):
            v = _flatten_dsnet_update(w, server_state, group)
            if v is None or v.numel() == 0:
                continue
            vecs.append(v)
            valid_ids.append(cid)

        if len(vecs) < 2:
            continue

        V = torch.stack(vecs, dim=0)
        norms = V.norm(dim=1).clamp_min(1e-12)
        Vn = V / norms.view(-1, 1)
        sim = Vn @ Vn.t()

        # off-diagonal mean
        n = sim.size(0)
        off_diag = sim[~torch.eye(n, dtype=torch.bool)]
        writer.add_scalar(
            f"Server/DSNetUpdateCos/{group}/mean_offdiag",
            off_diag.mean().item(),
            global_step=rnd + 1,
        )

        for i in range(n):
            writer.add_scalar(
                f"Server/DSNetUpdateNorm/{group}/client{valid_ids[i]}",
                norms[i].item(),
                global_step=rnd + 1,
            )

        for i in range(n):
            for j in range(i + 1, n):
                writer.add_scalar(
                    f"Server/DSNetUpdateCos/{group}/client{valid_ids[i]}_client{valid_ids[j]}",
                    sim[i, j].item(),
                    global_step=rnd + 1,
                )


@torch.no_grad()
def fedavg_dsnet_sample_norm_by_modal(
        server_state,
        client_states,
        sample_counts,
        modal_counts,
        eps=1e-8,
):
    """
    DSNet 分组聚合：

    1. 共享参数：
       使用客户端样本数量 sample_counts 聚合。

    2. 模态特异性 GroupNorm 参数：
       norm_0 用 flair 出现次数聚合；
       norm_1 用 t1ce 出现次数聚合；
       norm_2 用 t1 出现次数聚合；
       norm_3 用 t2 出现次数聚合。

    参数：
        server_state:  当前全局模型 state_dict
        client_states: list，每个客户端训练后的 state_dict
        sample_counts: list / tensor，长度为 num_clients
        modal_counts:  tensor/list，shape = [num_clients, 4]
    """

    # 转成 CPU tensor，避免 device 混乱
    sample_counts = torch.as_tensor(sample_counts, dtype=torch.float32).cpu()

    if not torch.is_tensor(modal_counts):
        modal_counts = torch.stack([
            torch.as_tensor(x, dtype=torch.float32).cpu()
            for x in modal_counts
        ], dim=0)
    else:
        modal_counts = modal_counts.detach().float().cpu()

    assert modal_counts.dim() == 2 and modal_counts.size(1) == 4, \
        f"modal_counts should be [num_clients, 4], got {modal_counts.shape}"

    num_clients = len(client_states)
    assert sample_counts.numel() == num_clients, \
        f"sample_counts length {sample_counts.numel()} != num_clients {num_clients}"

    assert modal_counts.size(0) == num_clients, \
        f"modal_counts first dim {modal_counts.size(0)} != num_clients {num_clients}"

    global_state = OrderedDict()

    def get_weights_for_key(key):
        """
        根据参数名选择聚合权重。
        """
        # DSNet 模态特异 GroupNorm
        if "norm_0" in key:
            weights = modal_counts[:, 0]   # flair
            weight_name = "norm_0_flair"
        elif "norm_1" in key:
            weights = modal_counts[:, 1]   # t1ce
            weight_name = "norm_1_t1ce"
        elif "norm_2" in key:
            weights = modal_counts[:, 2]   # t1
            weight_name = "norm_2_t1"
        elif "norm_3" in key:
            weights = modal_counts[:, 3]   # t2
            weight_name = "norm_3_t2"
        else:
            # 共享参数：conv / up / down / outc 等
            weights = sample_counts
            weight_name = "shared_sample"

        return weights.float(), weight_name

    for key in server_state.keys():
        server_param = server_state[key]

        # 非浮点类型参数直接保留服务器原值
        if not torch.is_floating_point(server_param):
            global_state[key] = server_param
            continue

        weights, weight_name = get_weights_for_key(key)

        # 如果某个模态本轮所有客户端都没出现，则该模态 norm 参数保持上一轮全局值
        if weights.sum().item() <= eps:
            global_state[key] = server_param
            continue

        weights = weights / weights.sum().clamp_min(eps)

        agg_param = None
        for cid, client_state in enumerate(client_states):
            client_param = client_state[key].detach().cpu()
            w = weights[cid].to(client_param.device)

            if agg_param is None:
                agg_param = w * client_param
            else:
                agg_param += w * client_param

        # load_state_dict 可以加载 CPU tensor；这里保持 CPU 更省显存
        global_state[key] = agg_param

    return global_state

@torch.no_grad()
def fedprox_aggregate_state_dict(
        server_state,
        client_states,
        sample_counts=None,
        equal_avg=False,
        eps=1e-8,
):
    """
    FedProx server aggregation.

    Paper Algorithm 2:
        w^{t+1} = average_k w_k^{t+1}

    For fair comparison with existing code, equal_avg=False uses sample-count weighting.
    """
    num_clients = len(client_states)

    if equal_avg or sample_counts is None:
        weights = torch.ones(num_clients).float()
    else:
        weights = torch.as_tensor(sample_counts, dtype=torch.float32).cpu()
        assert weights.numel() == num_clients, \
            f"sample_counts length {weights.numel()} != num_clients {num_clients}"

    weights = weights / weights.sum().clamp_min(eps)

    global_state = OrderedDict()

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        agg_v = torch.zeros_like(old_v)

        for cid, client_state in enumerate(client_states):
            agg_v += weights[cid] * client_state[key].detach().cpu()

        global_state[key] = agg_v

    return global_state

@torch.no_grad()
def init_scaffold_control_from_model(model):
    """
    Initialize SCAFFOLD control variates.

    SCAFFOLD maintains:
        server control variate c
        client control variate c_i for each client

    They can all be initialized as 0, satisfying:
        c = 1/N * sum_i c_i
    """
    control = OrderedDict()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        control[name] = torch.zeros_like(
            p.detach().cpu()
        )

    return control

@torch.no_grad()
def clone_scaffold_control(control):
    return OrderedDict({
        k: v.detach().clone().cpu()
        for k, v in control.items()
    })

@torch.no_grad()
def scaffold_aggregate_model(
        server_state,
        client_states,
        server_lr=1.0,
):
    """
    SCAFFOLD model update:
        x <- x + eta_g / |S| * sum_i (y_i - x)

    This is equal averaging when eta_g = 1.
    """
    num_clients = len(client_states)
    global_state = OrderedDict()

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        delta_avg = torch.zeros_like(old_v)

        for client_state in client_states:
            delta_avg += (
                client_state[key].detach().cpu()
                - old_v
            )

        delta_avg = delta_avg / max(num_clients, 1)

        global_state[key] = old_v + float(server_lr) * delta_avg

    return global_state

@torch.no_grad()
def scaffold_update_server_control(
        server_control,
        delta_controls,
        num_total_clients,
):
    """
    SCAFFOLD server control update:
        c <- c + 1/N * sum_{i in S} delta_c_i

    delta_c_i = c_i^+ - c_i
    """
    if len(delta_controls) == 0:
        return server_control

    new_control = clone_scaffold_control(server_control)

    for key in new_control.keys():
        delta_sum = torch.zeros_like(new_control[key])

        for dc in delta_controls:
            delta_sum += dc[key].detach().cpu()

        new_control[key] = (
            new_control[key]
            + delta_sum / max(float(num_total_clients), 1.0)
        )

    return new_control

@torch.no_grad()
def init_feddyn_buffer_from_model(model):
    """
    FedDyn 需要为每个客户端维护一个历史梯度记忆：
        grad_k ≈ ∇L_k(theta_k)

    同时服务器维护一个 h。
    初始化为 0。
    """
    buf = OrderedDict()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        buf[name] = torch.zeros_like(
            p.detach().cpu()
        )

    return buf
@torch.no_grad()
def clone_feddyn_buffer(buf):
    return OrderedDict({
        k: v.detach().clone().cpu()
        for k, v in buf.items()
    })
@torch.no_grad()
def feddyn_update_server_h(
        server_h,
        server_state,
        client_states,
        alpha,
        num_total_clients,
):
    """
    FedDyn Algorithm 1:
        h^t = h^{t-1}
              - alpha * (1/m) * sum_{k in P_t}(theta_k^t - theta^{t-1})

    注意：
        m 是总客户端数，不是本轮参与客户端数。
        你现在通常是 4 个客户端全参与，则二者相同。
    """
    new_h = clone_feddyn_buffer(server_h)

    for key in new_h.keys():
        old_param = server_state[key].detach().cpu()
        delta_sum = torch.zeros_like(old_param)

        for client_state in client_states:
            delta_sum += (
                client_state[key].detach().cpu()
                - old_param
            )

        new_h[key] = (
            new_h[key]
            - float(alpha) * delta_sum / max(float(num_total_clients), 1.0)
        )

    return new_h
@torch.no_grad()
def feddyn_aggregate_model(
        server_state,
        client_states,
        server_h,
        alpha,
):
    """
    FedDyn Algorithm 1:
        theta^t =
            mean_{k in P_t}(theta_k^t)
            - (1 / alpha) * h^t

    对不在 server_h 中的非训练参数，做普通平均。
    """
    num_clients = len(client_states)
    global_state = OrderedDict()

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        avg_v = torch.zeros_like(old_v)

        for client_state in client_states:
            avg_v += client_state[key].detach().cpu()

        avg_v = avg_v / max(float(num_clients), 1.0)

        if key in server_h:
            global_state[key] = avg_v - server_h[key].detach().cpu() / float(alpha)
        else:
            global_state[key] = avg_v

    return global_state

@torch.no_grad()
def fedsam_aggregate_model(
        server_state,
        client_states,
        server_lr=1.0,
):
    """
    FedSAM server update:

        Delta_i = w_i,K - w_server
        Delta = 1 / |S| * sum_i Delta_i
        w_new = w_server + eta_g * Delta

    When eta_g = 1, this is equal averaging over selected client models.
    """
    num_clients = len(client_states)
    global_state = OrderedDict()

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        delta_avg = torch.zeros_like(old_v)

        for client_state in client_states:
            delta_avg += client_state[key].detach().cpu() - old_v

        delta_avg = delta_avg / max(float(num_clients), 1.0)
        global_state[key] = old_v + float(server_lr) * delta_avg

    return global_state

@torch.no_grad()
def init_fedclam_speed_buffers_from_model(model, client_ids):
    """
    FedCLAM maintains a client-specific speed vector v_i.
    Initialize all client speed buffers as empty dicts.
    The first round uses delta_i directly.
    """
    buffers = {}

    for cid in client_ids:
        buffers[cid] = OrderedDict()

    return buffers
def fedclam_calculate_vlr(init_loss, loss, beta):
    """
    Source-code equivalent:
        w = 1 / (1 + exp(-beta * (init_loss - loss) / loss))
    """
    init_loss = float(init_loss)
    loss = float(loss)
    beta = float(beta)

    return 1.0 / (
        1.0 + np.exp(
            -beta * (init_loss - loss) / (loss + 1e-6)
        )
    )
def fedclam_calculate_of(train_loss, val_loss, alpha):
    """
    Source-code equivalent:
        of = 1 - min((train_loss / val_loss) ** alpha, 1)
    """
    train_loss = float(train_loss)
    val_loss = float(val_loss)
    alpha = float(alpha)

    return 1.0 - np.min([
        np.power(train_loss / (val_loss + 1e-6), alpha),
        1.0,
    ])
@torch.no_grad()
def fedclam_aggregate_model(
        server_state,
        client_states,
        client_auxs,
        client_ids,
        speed_buffers,
        sample_counts=None,
        server_lr=1.0,
        equal_avg=False,
        normalize_speed=True,
        eps=1e-8,
):
    """
    FedCLAM aggregation.

    Paper:
        beta_i = sigmoid(k * (L_init_val_i - L_val_i) / L_val_i)
        tau_i  = 1 - (L_train_i / L_val_i)^alpha
        v_i^r  = beta_i * v_i^{r-1} + (1 - tau_i) * Delta_i
        v_avg  = average_i v_i^r
        w_new  = w_old - lr * v_avg

    Important sign convention:
        Use Delta_i = w_server - w_client.
    Then w_old - Delta_avg equals FedAvg when beta=0 and tau=0.
    """
    num_clients = len(client_states)

    if equal_avg or sample_counts is None:
        weights = torch.ones(num_clients).float()
    else:
        weights = torch.as_tensor(
            sample_counts,
            dtype=torch.float32,
        ).cpu()

    weights = weights / weights.sum().clamp_min(eps)

    global_state = OrderedDict()

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        vavg = torch.zeros_like(old_v)

        for idx, cid in enumerate(client_ids):
            client_v = client_states[idx][key].detach().cpu()

            # FedCLAM pseudo-gradient:
            # Delta_i = w_server - w_client
            delta_i = old_v - client_v

            beta_i = float(client_auxs[idx]["val_loss_ratio"])
            tau_i = float(client_auxs[idx]["of_penalty"])

            # 数值裁剪，避免异常 loss 导致系数越界
            beta_i = float(np.clip(beta_i, 0.0, 1.0))
            tau_i = float(np.clip(tau_i, 0.0, 1.0))

            cur_coef = 1.0 - tau_i
            cur_coef = float(np.clip(cur_coef, 0.0, 1.0))

            if key not in speed_buffers[cid]:
                # 第一轮没有历史速度，不能让 FedCLAM 比 FedAvg 更大。
                # 用 cur_coef 对当前 delta 做最多 1 倍的保守更新。
                speed_i = cur_coef * delta_i
            else:
                prev_speed = speed_buffers[cid][key]

                if normalize_speed:
                    # Fair FedCLAM:
                    # 原始: beta_i * v_{i}^{r-1} + (1-tau_i) * delta_i
                    # 问题: beta_i + (1-tau_i) 可能 > 1，导致更新放大。
                    # 修改: 归一化两个系数，使其成为 convex-like combination。
                    coef_sum = beta_i + cur_coef

                    if coef_sum > eps:
                        beta_norm = beta_i / coef_sum
                        cur_norm = cur_coef / coef_sum
                        speed_i = beta_norm * prev_speed + cur_norm * delta_i
                    else:
                        speed_i = torch.zeros_like(delta_i)
                else:
                    # Original FedCLAM-style update
                    speed_i = beta_i * prev_speed + cur_coef * delta_i

            speed_buffers[cid][key] = speed_i.detach().clone().cpu()
            vavg += weights[idx] * speed_i

        global_state[key] = old_v - float(server_lr) * vavg

    return global_state, speed_buffers

@torch.no_grad()
def init_feddc_buffer_from_model(model):
    """
    FedDC 每个客户端需要维护：
        1. local drift h_i
        2. last local update g_i = theta_i^t - theta_i^{t-1}

    初始化为 0。
    """
    buf = OrderedDict()

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        buf[name] = torch.zeros_like(
            p.detach().cpu()
        )

    return buf

@torch.no_grad()
def clone_feddc_buffer(buf):
    return OrderedDict({
        k: v.detach().clone().cpu()
        for k, v in buf.items()
    })

@torch.no_grad()
def feddc_average_update_buffers(
        client_update_dict,
        client_ids,
):
    """
    Compute g = average_i g_i.

    FedDC paper uses g as the average update value of all clients'
    local parameters in the last round.
    """
    if len(client_ids) == 0:
        return None

    first_id = client_ids[0]
    avg_update = OrderedDict()

    for key in client_update_dict[first_id].keys():
        avg_update[key] = torch.zeros_like(
            client_update_dict[first_id][key].detach().cpu()
        )

    for cid in client_ids:
        for key in avg_update.keys():
            avg_update[key] += client_update_dict[cid][key].detach().cpu()

    for key in avg_update.keys():
        avg_update[key] = avg_update[key] / float(len(client_ids))

    return avg_update

@torch.no_grad()
def feddc_aggregate_corrected_state_dict(
        server_state,
        corrected_client_states,
        sample_counts,
        eps=1e-8,
):
    """
    FedDC server aggregation:

        w_new = sum_i |D_i| / |D| * (theta_i^+ + h_i^+)

    corrected_client_states:
        list of corrected local state_dicts.
    """
    num_clients = len(corrected_client_states)

    weights = torch.as_tensor(
        sample_counts,
        dtype=torch.float32,
    ).cpu()

    assert weights.numel() == num_clients, \
        f"sample_counts length {weights.numel()} != num_clients {num_clients}"

    weights = weights / weights.sum().clamp_min(eps)

    global_state = OrderedDict()

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        agg_v = torch.zeros_like(old_v)

        for cid, client_state in enumerate(corrected_client_states):
            agg_v += weights[cid] * client_state[key].detach().cpu()

        global_state[key] = agg_v

    return global_state

@torch.no_grad()
def fedavg_dsnet_fednorm(
        server_state,
        client_states,
        sample_counts,
        modal_counts,
        beta=0.5,
        eps=1e-8,
):
    """
    FedNorm+ style:
    - 非 norm 参数：按样本量 FedAvg
    - norm_0~norm_3：按对应模态出现次数聚合，再与旧 global norm 插值
      theta_norm <- (1-beta) * theta_old + beta * theta_new
    """
    sample_counts = torch.as_tensor(sample_counts, dtype=torch.float32).cpu()

    if not torch.is_tensor(modal_counts):
        modal_counts = torch.stack([
            torch.as_tensor(x, dtype=torch.float32).cpu()
            for x in modal_counts
        ], dim=0)
    else:
        modal_counts = modal_counts.detach().float().cpu()

    global_state = OrderedDict()

    def get_weights_for_key(key):
        if "norm_0" in key:
            weights = modal_counts[:, 0]
            is_norm = True
        elif "norm_1" in key:
            weights = modal_counts[:, 1]
            is_norm = True
        elif "norm_2" in key:
            weights = modal_counts[:, 2]
            is_norm = True
        elif "norm_3" in key:
            weights = modal_counts[:, 3]
            is_norm = True
        else:
            weights = sample_counts
            is_norm = False

        if weights.sum().item() <= eps:
            weights = sample_counts

        weights = weights / weights.sum().clamp_min(eps)
        return weights, is_norm

    for key in server_state.keys():
        old_v = server_state[key].detach().cpu()

        if not torch.is_floating_point(old_v):
            global_state[key] = old_v
            continue

        weights, is_norm = get_weights_for_key(key)

        new_v = torch.zeros_like(old_v)
        for i, w in enumerate(weights):
            new_v += w * client_states[i][key].detach().cpu()

        if is_norm:
            global_state[key] = (1.0 - beta) * old_v + beta * new_v
        else:
            global_state[key] = new_v

    return global_state

@torch.no_grad()
def aggregate_dsnet_geo_stats(client_geo_stats, topk=5):
    """
    服务器端聚合客户端 mean / covariance / count，
    然后计算每个模态、每个类别的 eigenvalues / eigenvectors。

    对应论文 Eq.(4):
        Sigma_global =
        1/N * sum_k n_k Sigma_k
        +
        1/N * sum_k n_k (mu_k - mu_global)(mu_k - mu_global)^T
    """
    valid = [s for s in client_geo_stats if s is not None]

    if len(valid) == 0:
        return None

    mean0 = valid[0]["mean"].float().cpu()
    M, C, Fdim = mean0.shape

    count_all = torch.zeros(M, C).float()
    mean_num = torch.zeros(M, C, Fdim).float()

    # 1. global mean
    for s in valid:
        mean_k = s["mean"].float().cpu()
        count_k = s["count"].float().cpu()

        count_all += count_k
        mean_num += count_k.unsqueeze(-1) * mean_k

    global_mean = mean_num / count_all.clamp_min(1.0).unsqueeze(-1)

    # 2. global covariance
    global_cov = torch.zeros(M, C, Fdim, Fdim).float()

    for s in valid:
        mean_k = s["mean"].float().cpu()
        cov_k = s["cov"].float().cpu()
        count_k = s["count"].float().cpu()

        diff = mean_k - global_mean

        for m in range(M):
            for c in range(C):
                n = count_k[m, c].item()

                if n <= 0:
                    continue

                global_cov[m, c] += n * cov_k[m, c]
                global_cov[m, c] += n * torch.outer(diff[m, c], diff[m, c])

    global_cov = global_cov / count_all.clamp_min(1.0).view(M, C, 1, 1)

    # 数值稳定
    eye = torch.eye(Fdim).view(1, 1, Fdim, Fdim)
    global_cov = 0.5 * (global_cov + global_cov.transpose(-1, -2))
    global_cov = global_cov + 1e-6 * eye

    K = min(topk, Fdim)
    eigvals_out = torch.zeros(M, C, K).float()
    eigvecs_out = torch.zeros(M, C, Fdim, K).float()

    for m in range(M):
        for c in range(C):
            if count_all[m, c].item() < 2:
                continue

            eigvals, eigvecs = torch.linalg.eigh(global_cov[m, c])

            # eigh 默认升序，改成降序
            idx = torch.argsort(eigvals, descending=True)
            eigvals = eigvals[idx]
            eigvecs = eigvecs[:, idx]

            eigvals_out[m, c] = eigvals[:K].clamp_min(0.0)
            eigvecs_out[m, c] = eigvecs[:, :K]

    return {
        "eigvals": eigvals_out,
        "eigvecs": eigvecs_out,
        "count": count_all,
    }

@torch.no_grad()
def aggregate_dsnet_modal_prototypes(proto_list, eps=1e-8):
    """
    proto item:
        {
            "sum":   [4, C, F],
            "count": [4, C]
        }
    return:
        {
            "proto": [4, C, F],
            "count": [4, C]
        }
    """
    valid = [p for p in proto_list if p is not None]
    if len(valid) == 0:
        return None

    sum_all = None
    count_all = None

    for p in valid:
        s = p["sum"].float().cpu()
        c = p["count"].float().cpu()

        if sum_all is None:
            sum_all = torch.zeros_like(s)
            count_all = torch.zeros_like(c)

        sum_all += s
        count_all += c

    proto = sum_all / count_all.clamp_min(eps).unsqueeze(-1)
    return {"proto": proto, "count": count_all}


@torch.no_grad()
def aggregate_dsnet_combo_prototypes(proto_list, eps=1e-8):
    """
    combo proto item:
        {
            "sum":   [15, C, F],
            "count": [15, C]
        }
    """
    valid = [p for p in proto_list if p is not None]
    if len(valid) == 0:
        return None

    sum_all = None
    count_all = None

    for p in valid:
        s = p["sum"].float().cpu()
        c = p["count"].float().cpu()

        if sum_all is None:
            sum_all = torch.zeros_like(s)
            count_all = torch.zeros_like(c)

        sum_all += s
        count_all += c

    proto = sum_all / count_all.clamp_min(eps).unsqueeze(-1)
    return {"proto": proto, "count": count_all}

def aggregate_dsnet_by_method(
        args,
        server_state,
        w_locals,
        dict_len,
        all_counters,
        selected_modal_counters=None,
):
    method = getattr(args, "dsnet_compare_method", "fedavg")

    if selected_modal_counters is not None and method == "bmsfed":
        modal_counts_for_agg = selected_modal_counters
    else:
        modal_counts_for_agg = all_counters

    if method == "fedavg":
        return FedAvg(w_locals, dict_len)

    if method == "fednorm":
        return fedavg_dsnet_fednorm(
            server_state=server_state,
            client_states=w_locals,
            sample_counts=dict_len,
            modal_counts=all_counters,
            beta=float(getattr(args, "fednorm_beta", 0.5)),
        )

    if method in ["fedamm", "bmsfed", "ours"]:
        return fedavg_dsnet_sample_norm_by_modal(
            server_state=server_state,
            client_states=w_locals,
            sample_counts=dict_len,
            modal_counts=modal_counts_for_agg,
        )

    if method == "fedcmi":
        # FedCMI 主要是 local cross-modal KD，聚合仍然按 FedAvg。
        return FedAvg(w_locals, dict_len)

    raise ValueError(f"Unknown dsnet_compare_method: {method}")

@torch.no_grad()
def _bmsfed_stack_grads(probe_infos, key):
    vecs = []
    valid_ids = []

    for idx, info in enumerate(probe_infos):
        g = info.get(key, None)
        if g is None:
            continue
        if g.numel() == 0:
            continue

        vecs.append(g.float().cpu())
        valid_ids.append(idx)

    if len(vecs) == 0:
        return None, []

    # 不同客户端梯度维度应该一致
    V = torch.stack(vecs, dim=0)
    V = F.normalize(V, dim=1)

    return V, valid_ids


@torch.no_grad()
def _bmsfed_facility_greedy(V, candidate_ids, budget):
    """
    Facility-location greedy:
        maximize sum_i max_{j in S} sim(i,j)

    V: [N,D], normalized gradient vectors
    candidate_ids: list of local indices in [0,N)
    return selected local indices
    """
    if V is None or len(candidate_ids) == 0 or budget <= 0:
        return []

    sim = (V @ V.t() + 1.0) / 2.0  # shift to [0,1]
    N = sim.size(0)

    selected = []
    remaining = list(candidate_ids)
    covered = torch.zeros(N)

    for _ in range(min(budget, len(remaining))):
        best_id = None
        best_gain = -1e18

        for cid in remaining:
            new_covered = torch.maximum(covered, sim[:, cid])
            gain = (new_covered.sum() - covered.sum()).item()

            if gain > best_gain:
                best_gain = gain
                best_id = cid

        if best_id is None:
            break

        selected.append(best_id)
        covered = torch.maximum(covered, sim[:, best_id])
        remaining.remove(best_id)

    return selected

@torch.no_grad()
def bmsfed_select_clients(probe_infos, args):
    """
    Return:
        plan: dict
            client_index -> {
                "mode": "multi" or "uni",
                "selected_modal": int
            }
    """
    N = len(probe_infos)
    frac = float(getattr(args, "bmsfed_client_frac", 0.5))
    chi = float(getattr(args, "bmsfed_chi", 1.0))

    budget = max(1, int(round(frac * N)))
    budget = min(budget, N)

    V_multi, valid_multi_ids = _bmsfed_stack_grads(probe_infos, "multi_grad")
    V_uni, valid_uni_ids = _bmsfed_stack_grads(probe_infos, "uni_grad")

    # 如果梯度收集失败，退化成按前 budget 个客户端 multi train
    if V_multi is None or V_uni is None:
        plan = {}
        for cid in range(budget):
            plan[cid] = {"mode": "multi", "selected_modal": -1}
        return plan

    # 注意：V_multi/V_uni 的 local id 是压缩后的，需要映射回 probe_infos id
    # 为简单起见，这里要求所有客户端都有有效梯度；如果不是，则只在 valid_ids 中选。
    candidate_local = list(range(len(valid_multi_ids)))

    selected_local_multi = []
    selected_local_uni = []
    used_global_ids = set()

    # parallel greedy, simplified Eq.(12)/(13)
    while len(used_global_ids) < budget and len(candidate_local) > 0:
        remain_local = [
            lid for lid in candidate_local
            if valid_multi_ids[lid] not in used_global_ids
        ]

        if len(remain_local) == 0:
            break

        # k1*: representative multi-modal candidate
        k1_list = _bmsfed_facility_greedy(
            V_multi,
            remain_local,
            budget=1,
        )
        if len(k1_list) == 0:
            break

        k1_local = k1_list[0]
        k1_global = valid_multi_ids[k1_local]

        selected_local_multi.append(k1_local)
        used_global_ids.add(k1_global)

        if len(used_global_ids) >= budget:
            break

        remain_local = [
            lid for lid in candidate_local
            if valid_multi_ids[lid] not in used_global_ids
        ]

        if len(remain_local) == 0:
            break

        # k2*: representative uni-modal enhancement candidate
        k2_list = _bmsfed_facility_greedy(
            V_uni,
            remain_local,
            budget=1,
        )
        if len(k2_list) == 0:
            break

        k2_local = k2_list[0]
        k2_global = valid_uni_ids[k2_local]

        info = probe_infos[k2_global]
        rho = float(info.get("imbalance", 1.0))
        weak_m = int(info.get("weak_m", -1))

        # Eq.(13) style conflict/global modal-bias resolution
        if rho > chi and weak_m >= 0:
            selected_local_uni.append(k2_local)
        else:
            selected_local_multi.append(k2_local)

        used_global_ids.add(k2_global)

    plan = {}

    for lid in selected_local_multi:
        gid = valid_multi_ids[lid]
        if gid not in plan:
            plan[gid] = {"mode": "multi", "selected_modal": -1}

    for lid in selected_local_uni:
        gid = valid_uni_ids[lid]
        weak_m = int(probe_infos[gid].get("weak_m", -1))
        if gid not in plan:
            plan[gid] = {"mode": "uni", "selected_modal": weak_m}

    # 防止一个都没选到
    if len(plan) == 0:
        plan[0] = {"mode": "multi", "selected_modal": -1}

    return plan

@torch.no_grad()
def aggregate_dsnet_bmsfed_selected(
        server_state,
        selected_results,
        eps=1e-8,
):
    """
    selected_results: list of dict
        {
            "state": state_dict,
            "num_samples": int/float,
            "modal_counter": [4],
            "mode": "multi" or "uni",
            "selected_modal": int
        }

    DSNet adaptation of BMSFed selected modality upload.
    """
    if len(selected_results) == 0:
        return server_state

    global_state = OrderedDict()

    def uploaded_weight_for_norm(res, modal_id):
        mode = res["mode"]
        selected_modal = int(res.get("selected_modal", -1))
        modal_counter = torch.as_tensor(res["modal_counter"], dtype=torch.float32).cpu()

        if mode == "uni":
            if selected_modal == modal_id:
                return max(float(modal_counter[modal_id].item()), 1.0)
            return 0.0

        # multi-modal client uploads all visible modality-related norms
        return float(modal_counter[modal_id].item())

    for key in server_state.keys():
        server_param = server_state[key]

        if not torch.is_floating_point(server_param):
            global_state[key] = server_param
            continue

        # modality-specific norm aggregation
        modal_id = None
        if "norm_0" in key:
            modal_id = 0
        elif "norm_1" in key:
            modal_id = 1
        elif "norm_2" in key:
            modal_id = 2
        elif "norm_3" in key:
            modal_id = 3

        weights = []
        params = []

        for res in selected_results:
            if modal_id is None:
                w = float(res.get("num_samples", 1.0))
            else:
                w = uploaded_weight_for_norm(res, modal_id)

            if w <= 0:
                continue

            weights.append(w)
            params.append(res["state"][key].detach().cpu())

        if len(params) == 0:
            # no selected modality uploads this parameter
            global_state[key] = server_param.detach().cpu()
            continue

        weights = torch.tensor(weights, dtype=torch.float32)
        weights = weights / weights.sum().clamp_min(eps)

        agg_param = torch.zeros_like(params[0])
        for w, p in zip(weights, params):
            agg_param += w * p

        global_state[key] = agg_param

    return global_state

if __name__ == '__main__':
    # server-side all modalities data
    valid_file = os.path.join(args.datasetPath, 'val.txt')
    valid_set = Brats_loadall_val_nii(transforms=args.train_transforms, root=args.datasetPath, train_file=valid_file)
    valid_loader = MultiEpochsDataLoader(
        dataset=valid_set,
        batch_size=args.batch_size,
        num_workers=0,
        pin_memory=True,
        shuffle=False,
        worker_init_fn=init_fn,
    )

    test_file = os.path.join(args.datasetPath, 'test.txt')
    test_set = Brats_loadall_test_nii(transforms=args.test_transforms, root=args.datasetPath, test_file=test_file)
    test_loader = MultiEpochsDataLoader(
        dataset=test_set,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True)

    # ------------------------------ local settings ------------------------------
    user_id = list(range(args.n_clients))
    # ------------------------------ begin training ------------------------------
    for run in range(0, args.runs):
        ##setting seed
        set_seed(args.seed + run)
        cudnn.benchmark = False
        cudnn.deterministic = True
        ##########setting models
        if args.dataname in ['BRATS2023', 'BRATS2020', 'BRATS2018']:
            num_cls = 4
        else:
            print('dataset is error')
            exit(0)

        if args.model == 'm2ftrans':
            model = m2ftrans.Model(num_cls=num_cls)
        elif args.model == 'rfnet':
            model = rfnet.Model(num_cls=num_cls)
        elif args.model == 'mmformer':
            model = mmformer.Model(num_cls=num_cls)
        elif args.model == 'dsnet':
            model = dsnet.Model(
                num_cls=num_cls,
                use_region_fusion=bool(getattr(args, "dsnet_region_fusion", 0)),
                fusion_hidden_dim=int(getattr(args, "dsnet_fusion_hidden_dim", 32)),
                mask_emb_dim=int(getattr(args, "dsnet_mask_emb_dim", 8)),
            )
        else:
            raise NotImplementedError(f"Unknown model: {args.model}")

        model = torch.nn.DataParallel(model).cuda()
        model.module.mask_type = args.mask_type
        trainer_locals = []
        netglob = deepcopy(model)
        mode_glob = MultiLabelClassifier3D()
        # dict_len = [37., 37., 37., 36., 36., 36.]
        # dict_len = [55., 55., 55., 54.]
        # dict_len = [110., 110., 110., 110., 109., 109., 109., 109.]
        # dict_len = [511., 382., 47., 35., 35.]
        dict_len = [358., 4., 9., 39., 15., 25., 8., 3., 3., 4., 12., 9., 25., 4., 8., 13., 8., 268., 3., 21., 30., 3., 4.]
        # ============================================================
        # FedCLAM: split global valid_set into non-overlapping client val sets
        # ============================================================
        val_indices = np.arange(len(valid_set))
        # 每个 run 固定但可复现地划分
        rng = np.random.RandomState(args.seed + run)
        rng.shuffle(val_indices)
        client_val_indices = np.array_split(
            val_indices,
            len(user_id)
        )
        client_val_loaders = []
        for cid, idxs in zip(user_id, client_val_indices):
            idxs = idxs.tolist()
            if len(idxs) == 0:
                raise RuntimeError(
                    f"Client {cid} gets empty validation subset. "
                    f"len(valid_set)={len(valid_set)}, n_clients={len(user_id)}"
                )
            val_subset = Subset(
                valid_set,
                idxs
            )
            val_loader_i = MultiEpochsDataLoader(
                dataset=val_subset,
                batch_size=args.batch_size,
                num_workers=0,
                pin_memory=True,
                shuffle=False,
                worker_init_fn=init_fn,
            )
            client_val_loaders.append(val_loader_i)
        logging.info(
            "[FedCLAM] client validation split sizes: "
            + str([len(x) for x in client_val_indices])
        )

        for i in user_id:
            if args.dataname == 'BRATS2020' or args.dataname == 'BRATS2023':
                train_file = os.path.join(args.datasetPath, getattr(args, f'imbmrpath{i+1}'))

            # sequence learning
            if args.sequence:
                meta_set = [
                    Brats_loadall_metaval_nii_idt(transforms=args.train_transforms, root=args.datasetPath, mask_value=j,
                                                  num_cls=num_cls, train_file=train_file) for j in range(15)]
                meta_loader = [
                    MultiEpochsDataLoader(
                        dataset=meta_set[j],
                        batch_size=args.batch_size,
                        num_workers=0,
                        pin_memory=True,
                        shuffle=True,
                        worker_init_fn=init_fn,
                    ) if len(meta_set[j]) > 0 else None
                    for j in range(15)
                ]
                train_set = Brats_loadall_train_nii_idt(transforms=args.train_transforms, root=args.datasetPath,
                                                        num_cls=num_cls, mask_type=args.mask_type,
                                                        train_file=train_file)
                trainer_locals.append(LocalUpdate(args, i, train_set, num_cls, meta_set, meta_loader, val_loader=client_val_loaders[i],))
            else:
                meta_set = [
                    Brats_loadall_metaval_nii_idt(transforms=args.train_transforms, root=args.datasetPath, mask_value=j,
                                                  num_cls=num_cls, train_file=train_file) for j in range(15)]
                meta_loader = [
                    MultiEpochsDataLoader(
                        dataset=meta_set[j],
                        batch_size=args.batch_size,
                        num_workers=0,
                        pin_memory=True,
                        shuffle=True,
                        worker_init_fn=init_fn,
                    ) if len(meta_set[j]) > 0 else None
                    for j in range(15)
                ]
                train_set = Brats_loadall_train_nii_idt(transforms=args.train_transforms, root=args.datasetPath, num_cls=num_cls, mask_type=args.mask_type, train_file=train_file)
                trainer_locals.append(LocalUpdate(args, i, train_set, num_cls, meta_set, meta_loader, val_loader=client_val_loaders[i],))

        logging.info(
            f"\n===============================> beging, run: {run} <===============================\n")
        best_performance = 0.
        best_performance2 = 0.
        netglob_old = deepcopy(netglob)
        if args.exp == 'FedAVG':
            if args.model == 'dsnet' and (not args.test) and getattr(args, "dsnet_compare_method",
                                                                     "fedavg") == "bmsfed_strict":
                # 新增 BMSFed strict branch
                global_modal_proto = None
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> BMSFed-DSNet strict training, run: %d, round: %d <------------------------------" % (
                            run, rnd
                        )
                    )
                    # ------------------------------------------------------------
                    # 1. Probe all clients: gradients, prototypes, imbalance ratio
                    # ------------------------------------------------------------
                    probe_infos = []
                    probe_proto_list = []
                    for i in tqdm(user_id):
                        local = trainer_locals[i]
                        probe_info = local.train_dsnet_bmsfed_probe(
                            rnd=rnd,
                            net=deepcopy(netglob).cuda(),
                            writer=writer,
                            global_modal_proto=global_modal_proto,
                        )
                        probe_infos.append(probe_info)
                        probe_proto_list.append(probe_info.get("modal_proto", None))
                    # First round: build global prototypes from probe information.
                    # 原文 e=1 也是先用 all clients 得到 gradients/prototypes/rho。
                    if global_modal_proto is None:
                        global_modal_proto = aggregate_dsnet_modal_prototypes(probe_proto_list)
                    # ------------------------------------------------------------
                    # 2. Server-side balanced modality selection
                    # ------------------------------------------------------------
                    if rnd == 0:
                        # warm-up round: all clients perform multi-modal training
                        selected_plan = {
                            cid: {"mode": "multi", "selected_modal": -1}
                            for cid in user_id
                        }
                    else:
                        selected_plan = bmsfed_select_clients(
                            probe_infos=probe_infos,
                            args=args,
                        )
                    logging.info(f"BMSFed selected plan: {selected_plan}")
                    # -----------------------------------------------------------
                    # 3. Selected clients perform multi-modal or uni-modal training
                    # ------------------------------------------------------------
                    selected_results = []
                    train_proto_list = []
                    for cid, plan in selected_plan.items():
                        local = trainer_locals[cid]
                        w_local, _, modal_counter, local_aux = local.train_dsnet_bmsfed_selected(
                            rnd=rnd,
                            net=deepcopy(netglob).cuda(),
                            writer=writer,
                            train_mode=plan["mode"],
                            selected_modal=int(plan.get("selected_modal", -1)),
                            global_modal_proto=global_modal_proto,
                        )
                        selected_results.append({
                            "client_id": cid,
                            "state": deepcopy(w_local),
                            "num_samples": dict_len[cid] if cid < len(dict_len) else len(local.dataset),
                            "modal_counter": deepcopy(modal_counter),
                            "mode": plan["mode"],
                            "selected_modal": int(plan.get("selected_modal", -1)),
                        })
                        if local_aux is not None:
                            train_proto_list.append(local_aux.get("modal_proto", None))
                        else:
                            train_proto_list.append(None)
                    # ------------------------------------------------------------
                    # 4. Aggregate selected modality networks
                    # ------------------------------------------------------------
                    w_glob_fl = aggregate_dsnet_bmsfed_selected(
                        server_state=netglob.state_dict(),
                        selected_results=selected_results,
                    )
                    netglob.load_state_dict(deepcopy(w_glob_fl))
                    # ------------------------------------------------------------
                    # 5. Aggregate global prototypes for next round
                    # ------------------------------------------------------------
                    global_modal_proto = aggregate_dsnet_modal_prototypes(train_proto_list)
                    # ------------------------------------------------------------
                    # 6. Logging
                    # ------------------------------------------------------------
                    selected_multi = sum(1 for p in selected_plan.values() if p["mode"] == "multi")
                    selected_uni = sum(1 for p in selected_plan.values() if p["mode"] == "uni")
                    writer.add_scalar("Server/BMSFed/selected_multi", selected_multi, global_step=rnd + 1)
                    writer.add_scalar("Server/BMSFed/selected_uni", selected_uni, global_step=rnd + 1)
                    for cid, info in enumerate(probe_infos):
                        writer.add_scalar(
                            f"Server/BMSFed/client{cid}/imbalance",
                            float(info.get("imbalance", 1.0)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            f"Server/BMSFed/client{cid}/weak_m",
                            int(info.get("weak_m", -1)),
                            global_step=rnd + 1,
                        )
                    # ------------------------------------------------------------
                    # 7. 保存模型和测试：直接复制你原 DSNet branch 后面的测试代码
                    # ------------------------------------------------------------
                    if rnd >= (args.num_epochs - 5):
                        file_name = os.path.join(args.savepath, 'model_{}.pth'.format(rnd + 1))
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        }, file_name)
                    if rnd >= (args.num_epochs - 5):
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('########### test DSNet last epoch model ###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow([
                                'WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice',
                                'WT HD95', 'TC HD95', 'ET HD95', 'ETPro HD95'
                            ])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)
                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))
            elif args.model == 'dsnet' and (not args.test) and getattr(args, "dsnet_compare_method",
                                                                       "fedavg") == "geo_local_compare":
                global_geo = None
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> DSNet Geo Local Compare training, method: %s, run: %d, round: %d <------------------------------" % (
                            getattr(args, "geo_local_method", "ogm"),
                            run,
                            rnd,
                        )
                    )
                    w_locals = []
                    all_counters = []
                    local_geo_list = []
                    for i in tqdm(user_id):
                        local = trainer_locals[i]
                        w_local, _, modal_counter, local_aux = local.train_dsnet_geo_local_compare(
                            rnd=rnd,
                            net=deepcopy(netglob).cuda(),
                            writer=writer,
                            global_geo=global_geo,
                        )
                        w_locals.append(deepcopy(w_local))
                        all_counters.append(deepcopy(modal_counter))
                        if local_aux is not None:
                            local_geo_list.append(local_aux.get("geo_stats", None))
                        else:
                            local_geo_list.append(None)
                    if bool(getattr(args, "dsnet_observe", 1)):
                        log_dsnet_client_update_cosine(
                            writer=writer,
                            rnd=rnd,
                            w_locals=w_locals,
                            server_state=netglob.state_dict(),
                        )
                    all_counters = torch.stack([
                        torch.as_tensor(c, dtype=torch.float32).cpu()
                        for c in all_counters
                    ], dim=0)
                    logging.info(f"DSNet GeoCompare modal counters per client:\n{all_counters}")
                    # 这里统一使用你现在的 DSNet 结构感知聚合：
                    # shared params -> sample-count FedAvg
                    # norm_0~norm_3 -> modality-count FedAvg
                    w_glob_fl = fedavg_dsnet_sample_norm_by_modal(
                        server_state=netglob.state_dict(),
                        client_states=w_locals,
                        sample_counts=dict_len,
                        modal_counts=all_counters,
                    )
                    netglob.load_state_dict(deepcopy(w_glob_fl))
                    # 每轮聚合 global feature geometry，供下一轮 geo_loss 使用
                    global_geo = aggregate_dsnet_geo_stats(
                        client_geo_stats=local_geo_list,
                        topk=5,
                    )
                    writer.add_scalar(
                        f"Server/GeoCompare/{getattr(args, 'geo_local_method', 'ogm')}/round",
                        rnd + 1,
                        global_step=rnd + 1,
                    )
                    # ============================================================
                    # 保存模型和测试：直接复制你普通 DSNet 分支中的评估代码
                    # ============================================================
                    if rnd >= (args.num_epochs - 5):
                        file_name = os.path.join(
                            args.savepath,
                            'model_{}.pth'.format(rnd + 1)
                        )
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        }, file_name)
                    if rnd >= (args.num_epochs - 5):
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('########### test DSNet last epoch model ###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow([
                                'WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice',
                                'WT HD95', 'TC HD95', 'ET HD95', 'ETPro HD95'
                            ])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)
                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))
            elif args.model == 'dsnet' and (not args.test) and getattr(args, "dsnet_compare_method",
                                                                       "fedavg") == "hetero_fl_compare":
                hetero_method = getattr(args, "hetero_fl_method", "fedprox").lower()
                if hetero_method not in ["fedprox", "scaffold", "feddyn", "fedsam", "feddc", "fedclam"]:
                    raise ValueError(
                        f"Unsupported hetero_fl_method: {hetero_method}"
                    )
                if hetero_method == "scaffold":
                    scaffold_server_control = init_scaffold_control_from_model(
                        netglob
                    )
                    scaffold_client_controls = {
                        cid: clone_scaffold_control(scaffold_server_control)
                        for cid in user_id
                    }
                if hetero_method == "feddyn":
                    feddyn_alpha = float(getattr(args, "feddyn_alpha", 0.01))
                    # server h in FedDyn Algorithm 1
                    feddyn_server_h = init_feddyn_buffer_from_model(
                        netglob
                    )
                    # client historical gradients: ∇L_k(theta_k^{t-1})
                    feddyn_client_dyn_grads = {
                        cid: init_feddyn_buffer_from_model(netglob)
                        for cid in user_id
                    }
                if hetero_method == "feddc":
                    feddc_alpha = float(getattr(args, "feddc_alpha", 0.01))
                    # local drift h_i
                    feddc_client_drifts = {
                        cid: init_feddc_buffer_from_model(netglob)
                        for cid in user_id
                    }
                    # last local update g_i
                    feddc_client_updates = {
                        cid: init_feddc_buffer_from_model(netglob)
                        for cid in user_id
                    }
                    # average update g
                    feddc_global_update = feddc_average_update_buffers(
                        client_update_dict=feddc_client_updates,
                        client_ids=user_id,
                    )
                if hetero_method == "fedclam":
                    fedclam_speed_buffers = init_fedclam_speed_buffers_from_model(
                        netglob,
                        user_id,
                    )
                    global_geo = None
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> DSNet HeteroFL Compare training, method: %s, run: %d, round: %d <------------------------------" % (
                            hetero_method,
                            run,
                            rnd,
                        )
                    )
                    w_locals = []
                    all_counters = []
                    scaffold_delta_controls = []
                    feddyn_new_client_dyn_grads = {}
                    scaffold_new_client_controls = {}
                    feddc_corrected_states = []
                    feddc_new_client_drifts = {}
                    feddc_new_client_updates = {}
                    fedclam_client_auxs = []
                    fedclam_client_ids = []
                    local_geo_list = []
                    for i in tqdm(user_id):
                        local = trainer_locals[i]
                        if hetero_method == "fedprox":
                            w_local, _, modal_counter, local_aux = local.train_dsnet_seqback_regionweight_sd_fedprox(
                                rnd=rnd,
                                net=deepcopy(netglob).cuda(),
                                writer=writer,
                            )
                        elif hetero_method == "scaffold":
                            w_local, _, modal_counter, local_aux = local.train_dsnet_seqback_regionweight_sd_scaffold(
                                rnd=rnd,
                                net=deepcopy(netglob).cuda(),
                                writer=writer,
                                server_control=scaffold_server_control,
                                client_control=scaffold_client_controls[i],
                            )
                            scaffold_delta_controls.append(
                                local_aux["delta_client_control"]
                            )
                            scaffold_new_client_controls[i] = (
                                local_aux["new_client_control"]
                            )
                        elif hetero_method == "feddyn":
                            w_local, _, modal_counter, local_aux = local.train_dsnet_seqback_regionweight_sd_feddyn(
                                rnd=rnd,
                                net=deepcopy(netglob).cuda(),
                                writer=writer,
                                client_dyn_grad=feddyn_client_dyn_grads[i],
                                feddyn_alpha=float(getattr(args, "feddyn_alpha", 0.01)),
                            )
                            feddyn_new_client_dyn_grads[i] = local_aux["new_client_dyn_grad"]
                        elif hetero_method == "fedsam":
                            w_local, _, modal_counter, local_aux = local.train_dsnet_seqback_regionweight_sd_fedsam(
                                rnd=rnd,
                                net=deepcopy(netglob).cuda(),
                                writer=writer,
                            )
                        elif hetero_method == "feddc":
                            w_local, _, modal_counter, local_aux = local.train_dsnet_seqback_regionweight_sd_feddc(
                                rnd=rnd,
                                net=deepcopy(netglob).cuda(),
                                writer=writer,
                                local_drift=feddc_client_drifts[i],
                                local_update_last=feddc_client_updates[i],
                                global_update_last=feddc_global_update,
                                feddc_alpha=float(getattr(args, "feddc_alpha", 0.01)),
                            )
                            feddc_corrected_states.append(
                                deepcopy(local_aux["corrected_state"])
                            )
                            feddc_new_client_drifts[i] = local_aux["new_local_drift"]
                            feddc_new_client_updates[i] = local_aux["new_local_update"]
                        elif hetero_method == "fedclam":
                            w_local, _, modal_counter, local_aux = local.train_dsnet_seqback_regionweight_sd_fedclam(
                                rnd=rnd,
                                net=deepcopy(netglob).cuda(),
                                writer=writer,
                                round_idx=rnd,
                                global_geo=global_geo,
                            )
                            fedclam_client_auxs.append(local_aux)
                            fedclam_client_ids.append(i)

                            if bool(getattr(args, "fedclam_add_geo_loss", 0)):
                                if local_aux is not None:
                                    local_geo_list.append(local_aux.get("geo_stats", None))
                                else:
                                    local_geo_list.append(None)
                        w_locals.append(deepcopy(w_local))
                        all_counters.append(deepcopy(modal_counter))
                    if bool(getattr(args, "dsnet_observe", 1)):
                        log_dsnet_client_update_cosine(
                            writer=writer,
                            rnd=rnd,
                            w_locals=w_locals,
                            server_state=netglob.state_dict(),
                        )
                    all_counters = torch.stack([
                        torch.as_tensor(c, dtype=torch.float32).cpu()
                        for c in all_counters
                    ], dim=0)
                    logging.info(
                        f"DSNet HeteroFL FedProx modal counters per client:\n{all_counters}"
                    )
                    if hetero_method == "fedprox":
                        w_glob_fl = fedprox_aggregate_state_dict(
                            server_state=netglob.state_dict(),
                            client_states=w_locals,
                            sample_counts=dict_len,
                            equal_avg=bool(getattr(args, "fedprox_equal_avg", 0)),
                        )
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                    elif hetero_method == "scaffold":
                        w_glob_fl = scaffold_aggregate_model(
                            server_state=netglob.state_dict(),
                            client_states=w_locals,
                            server_lr=float(getattr(args, "scaffold_global_lr", 1.0)),
                        )
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        # update server control c
                        scaffold_server_control = scaffold_update_server_control(
                            server_control=scaffold_server_control,
                            delta_controls=scaffold_delta_controls,
                            num_total_clients=len(user_id),
                        )
                        # update selected clients' c_i
                        for cid, new_ci in scaffold_new_client_controls.items():
                            scaffold_client_controls[cid] = clone_scaffold_control(new_ci)
                    elif hetero_method == "feddyn":
                        feddyn_alpha = float(getattr(args, "feddyn_alpha", 0.01))
                        old_server_state = deepcopy(netglob.state_dict())
                        # 1. update server h:
                        # h <- h - alpha / m * sum(theta_k - theta_server)
                        feddyn_server_h = feddyn_update_server_h(
                            server_h=feddyn_server_h,
                            server_state=old_server_state,
                            client_states=w_locals,
                            alpha=feddyn_alpha,
                            num_total_clients=len(user_id),
                        )
                        # 2. update server model:
                        # theta <- mean(theta_k) - h / alpha
                        w_glob_fl = feddyn_aggregate_model(
                            server_state=old_server_state,
                            client_states=w_locals,
                            server_h=feddyn_server_h,
                            alpha=feddyn_alpha,
                        )
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        # 3. update selected clients' gradient memories
                        for cid, new_g in feddyn_new_client_dyn_grads.items():
                            feddyn_client_dyn_grads[cid] = clone_feddyn_buffer(new_g)
                    elif hetero_method == "fedsam":
                        w_glob_fl = fedsam_aggregate_model(
                            server_state=netglob.state_dict(),
                            client_states=w_locals,
                            server_lr=float(getattr(args, "fedsam_global_lr", 1.0)),
                        )
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                    elif hetero_method == "feddc":
                        # FedDC server aggregation:
                        # w_new = sum_i |D_i| / |D| * (theta_i^+ + h_i^+)
                        w_glob_fl = feddc_aggregate_corrected_state_dict(
                            server_state=netglob.state_dict(),
                            corrected_client_states=feddc_corrected_states,
                            sample_counts=dict_len,
                        )
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        # update selected clients' drift and update memories
                        for cid, new_h in feddc_new_client_drifts.items():
                            feddc_client_drifts[cid] = clone_feddc_buffer(new_h)
                        for cid, new_u in feddc_new_client_updates.items():
                            feddc_client_updates[cid] = clone_feddc_buffer(new_u)
                        # update global average update g for next round
                        feddc_global_update = feddc_average_update_buffers(
                            client_update_dict=feddc_client_updates,
                            client_ids=user_id,
                        )
                    elif hetero_method == "fedclam":
                        w_glob_fl, fedclam_speed_buffers = fedclam_aggregate_model(
                            server_state=netglob.state_dict(),
                            client_states=w_locals,
                            client_auxs=fedclam_client_auxs,
                            client_ids=fedclam_client_ids,
                            speed_buffers=fedclam_speed_buffers,
                            sample_counts=dict_len,
                            server_lr=float(getattr(args, "fedclam_server_lr", 1.0)),
                            equal_avg=bool(getattr(args, "fedclam_equal_avg", 0)),
                            normalize_speed=bool(getattr(args, "fedclam_normalize_speed", 1)),
                        )
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        if bool(getattr(args, "fedclam_add_geo_loss", 0)):
                            global_geo = aggregate_dsnet_geo_stats(
                                client_geo_stats=local_geo_list,
                                topk=int(getattr(args, "dsnet_geo_topk", 5)),
                            )
                            if global_geo is not None:
                                valid_geo_count = float(
                                    (global_geo["count"] > 0).float().sum().item()
                                )
                                writer.add_scalar(
                                    "Server/HeteroFL/FedCLAM/Geo/valid_modal_class_count",
                                    valid_geo_count,
                                    global_step=rnd + 1,
                                )
                    if hetero_method == "scaffold":
                        c_norm_sq = 0.0
                        for _, v in scaffold_server_control.items():
                            c_norm_sq += float(v.float().norm(p=2).item() ** 2)
                        writer.add_scalar(
                            "Server/HeteroFL/SCAFFOLD/server_control_norm",
                            c_norm_sq ** 0.5,
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/SCAFFOLD/global_lr",
                            float(getattr(args, "scaffold_global_lr", 1.0)),
                            global_step=rnd + 1,
                        )
                    elif hetero_method == "fedprox":
                        writer.add_scalar(
                            "Server/HeteroFL/FedProx/mu",
                            float(getattr(args, "fedprox_mu", 0.01)),
                            global_step=rnd + 1,
                        )
                    elif hetero_method == "feddyn":
                        h_norm_sq = 0.0
                        for _, v in feddyn_server_h.items():
                            h_norm_sq += float(v.float().norm(p=2).item() ** 2)
                        writer.add_scalar(
                            "Server/HeteroFL/FedDyn/server_h_norm",
                            h_norm_sq ** 0.5,
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedDyn/alpha",
                            float(getattr(args, "feddyn_alpha", 0.01)),
                            global_step=rnd + 1,
                        )
                    elif hetero_method == "fedsam":
                        writer.add_scalar(
                            "Server/HeteroFL/FedSAM/rho",
                            float(getattr(args, "fedsam_rho", 0.05)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedSAM/global_lr",
                            float(getattr(args, "fedsam_global_lr", 1.0)),
                            global_step=rnd + 1,
                        )
                    elif hetero_method == "feddc":
                        drift_norm_sq = 0.0
                        update_norm_sq = 0.0
                        for cid in user_id:
                            for _, v in feddc_client_drifts[cid].items():
                                drift_norm_sq += float(v.float().norm(p=2).item() ** 2)
                            for _, v in feddc_client_updates[cid].items():
                                update_norm_sq += float(v.float().norm(p=2).item() ** 2)
                        writer.add_scalar(
                            "Server/HeteroFL/FedDC/alpha",
                            float(getattr(args, "feddc_alpha", 0.01)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedDC/all_client_drift_norm",
                            drift_norm_sq ** 0.5,
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedDC/all_client_update_norm",
                            update_norm_sq ** 0.5,
                            global_step=rnd + 1,
                        )
                    elif hetero_method == "fedclam":
                        vlr_vals = [
                            float(aux["val_loss_ratio"])
                            for aux in fedclam_client_auxs
                        ]
                        of_vals = [
                            float(aux["of_penalty"])
                            for aux in fedclam_client_auxs
                        ]
                        init_vals = [
                            float(aux["init_val_loss"])
                            for aux in fedclam_client_auxs
                        ]
                        trained_vals = [
                            float(aux["trained_val_loss"])
                            for aux in fedclam_client_auxs
                        ]
                        writer.add_scalar(
                            "Server/HeteroFL/FedCLAM/val_loss_ratio_mean",
                            float(np.mean(vlr_vals)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedCLAM/of_penalty_mean",
                            float(np.mean(of_vals)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedCLAM/init_val_loss_mean",
                            float(np.mean(init_vals)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedCLAM/trained_val_loss_mean",
                            float(np.mean(trained_vals)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedCLAM/server_lr",
                            float(getattr(args, "fedclam_server_lr", 1.0)),
                            global_step=rnd + 1,
                        )
                        writer.add_scalar(
                            "Server/HeteroFL/FedCLAM/lambda_fim",
                            float(getattr(args, "fedclam_lambda_fim", 1e-2)),
                            global_step=rnd + 1,
                        )
                    # ============================================================
                    # 保存模型和测试：复制你现有 DSNet 分支测试代码
                    # ============================================================
                    if rnd >= (args.num_epochs - 5):
                        file_name = os.path.join(
                            args.savepath,
                            'model_{}.pth'.format(rnd + 1)
                        )
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        }, file_name)
                    if rnd >= (args.num_epochs - 5):
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(
                            ckpts,
                            '{}.csv'.format(args.model)
                        )
                        with torch.no_grad():
                            logging.info(
                                '########### test DSNet HeteroFL FedProx last epoch model ###########'
                            )

                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow([
                                'WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice',
                                'WT HD95', 'TC HD95', 'ET HD95', 'ETPro HD95'
                            ])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)
                            logging.info(
                                'Avg Dice scores: {}'.format(test_dice_score.avg)
                            )
                            logging.info(
                                'Avg HD95 scores: {}'.format(test_hd95_score.avg)
                            )
            elif args.model == 'dsnet' and not args.test:
                global_geo = None
                global_modal_proto = None
                global_combo_proto = None
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> DSNet training, run: %d, round: %d <------------------------------" % (
                            run, rnd
                        )
                    )
                    w_locals = []
                    all_counters = []
                    local_geo_list = []
                    local_modal_proto_list = []
                    local_combo_proto_list = []
                    selected_modal_counter_list = []
                    for i in tqdm(user_id):
                        local = trainer_locals[i]
                        w_local, _, modal_counter, local_aux = local.train_dsnet(
                            rnd,
                            net=deepcopy(netglob).cuda(),
                            writer=writer,
                            global_geo=global_geo,
                            global_modal_proto=global_modal_proto,
                            global_combo_proto=global_combo_proto,
                        )
                        w_locals.append(deepcopy(w_local))
                        all_counters.append(deepcopy(modal_counter))
                        if local_aux is not None:
                            local_geo_list.append(local_aux.get("geo_stats", None))
                            local_modal_proto_list.append(local_aux.get("modal_proto", None))
                            local_combo_proto_list.append(local_aux.get("combo_proto", None))
                            selected_modal_counter_list.append(local_aux.get("selected_modal_counter", modal_counter))
                        else:
                            local_geo_list.append(None)
                            local_modal_proto_list.append(None)
                            local_combo_proto_list.append(None)
                            selected_modal_counter_list.append(modal_counter)
                    if bool(getattr(args, "dsnet_observe", 1)):
                        log_dsnet_client_update_cosine(
                            writer=writer,
                            rnd=rnd,
                            w_locals=w_locals,
                            server_state=netglob.state_dict(),
                        )
                    # # 最基础 FedAvg：直接按样本量加权
                    # w_glob_fl = FedAvg(w_locals, dict_len)

                    # DSNet structure-aware aggregation:
                    # shared params -> sample-count FedAvg
                    # modality-specific GroupNorm -> modality-count FedAvg
                    all_counters = torch.stack([
                        torch.as_tensor(c, dtype=torch.float32).cpu()
                        for c in all_counters
                    ], dim=0)  # [num_clients, 4]
                    selected_modal_counters = torch.stack([
                        torch.as_tensor(c, dtype=torch.float32).cpu()
                        for c in selected_modal_counter_list
                    ], dim=0)
                    logging.info(f"DSNet modal counters per client:\n{all_counters}")
                    w_glob_fl = aggregate_dsnet_by_method(
                        args=args,
                        server_state=netglob.state_dict(),
                        w_locals=w_locals,
                        dict_len=dict_len,
                        all_counters=all_counters,
                        selected_modal_counters=selected_modal_counters,
                    )
                    netglob.load_state_dict(deepcopy(w_glob_fl))
                    if getattr(args, "dsnet_compare_method", "fedavg") in ["fedamm", "fedcmi", "bmsfed"]:
                        global_modal_proto = aggregate_dsnet_modal_prototypes(local_modal_proto_list)
                        global_combo_proto = aggregate_dsnet_combo_prototypes(local_combo_proto_list)
                    # server method
                    if bool(getattr(args, "dsnet_geo_perturb", 0)):
                        global_geo = aggregate_dsnet_geo_stats(
                            client_geo_stats=local_geo_list,
                            topk=5,
                        )

                    if rnd >= (args.num_epochs - 5):
                        file_name = os.path.join(args.savepath, 'model_{}.pth'.format(rnd + 1))
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        }, file_name)
                    if rnd >= (args.num_epochs - 5):
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('########### test DSNet last epoch model ###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow([
                                'WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice',
                                'WT HD95', 'TC HD95', 'ET HD95', 'ETPro HD95'
                            ])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)
                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))

            elif args.OGM:
                na = NashMTL(n_tasks=args.n_clients, device=torch.device("cuda"))
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals = []
                    v_list = []
                    mod_progress_locals = []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, local_mod_progress = local.train_OGM(rnd, net=deepcopy(netglob).cuda(), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        mod_progress_locals.append(deepcopy(local_mod_progress))
                        v_i, slices = extract_shared_update_vector(
                            client_state=w_local,
                            server_state=netglob.state_dict())
                        v_list.append(v_i)

                    if args.Gradient_Conflict_Technech:
                        v = torch.stack(v_list, dim=0)  # ours/CAGrad/Nash-MTL/FairGrad
                        # v = v_list    # others
                        w_glob_fl = federated_aggregate_mmformer(args, netglob.state_dict(), w_locals,
                                                                 mod_progress_locals, v, slices, na)
                    else:
                        v = torch.stack(v_list, dim=0)
                        similarity = torch.cosine_similarity(v.unsqueeze(1), v.unsqueeze(0), dim=-1)
                        logging.info(similarity)
                        w_glob_fl = FedAvg(w_locals, dict_len)
                    mod_progress_glob_fl = FedAvg_GMM(np.array(mod_progress_locals), dict_len)
                    logging.info(mod_progress_glob_fl)
                    if args.relearning:
                        if rnd % args.relearning_round == args.relearning_round-1 and rnd != args.num_epochs - 1:
                            logging.info('Re-learning')
                            re_glob = OrderedDict()
                            encoder_prefix2alpha = {
                                'module.flair': mod_progress_glob_fl[0],
                                'module.t1ce': mod_progress_glob_fl[1],
                                'module.t1': mod_progress_glob_fl[2],
                                'module.t2': mod_progress_glob_fl[3],
                            }
                            for k, v_new in w_glob_fl.items():
                                v_out = v_new
                                for prefix, alpha in encoder_prefix2alpha.items():
                                    if k.startswith(prefix):
                                        v_old = netglob_old.state_dict()[k].to(v_new.dtype).to(v_new.device)
                                        v_out = alpha * v_old + (1.0 - alpha) * v_new
                                re_glob[k] = v_out
                            netglob.load_state_dict(deepcopy(re_glob))
                            netglob_old.load_state_dict(deepcopy(re_glob))
                        else:
                            netglob.load_state_dict(deepcopy(w_glob_fl))
                    else:
                        netglob.load_state_dict(deepcopy(w_glob_fl))

                    if (rnd + 1) % 100 == 0 or (rnd >= (args.num_epochs - 5)):
                        file_name = os.path.join(args.savepath, 'model_{}.pth'.format(rnd + 1))
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        },
                            file_name)

                    if rnd >= (args.num_epochs - 5):
                        ##########Test the last epoch model
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('###########test last epoch model###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow(['WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice', 'WT HD95', 'TC HD95',
                                                 'ET HD95' 'ETPro HD95'])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)

                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))

            elif args.AGM:
                na = NashMTL(n_tasks=args.n_clients, device=torch.device("cuda"))
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals = []
                    v_list = []
                    mod_progress_locals = []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, local_mod_progress = local.train_AGM(rnd, net=deepcopy(netglob).cuda(), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        mod_progress_locals.append(deepcopy(local_mod_progress))
                        v_i, slices = extract_shared_update_vector(
                            client_state=w_local,
                            server_state=netglob.state_dict())
                        v_list.append(v_i)

                    if args.Gradient_Conflict_Technech:
                        v = torch.stack(v_list, dim=0)  # ours/CAGrad/Nash-MTL/FairGrad
                        # v = v_list    # others
                        w_glob_fl = federated_aggregate_mmformer(args, netglob.state_dict(), w_locals,
                                                                 mod_progress_locals, v, slices, na)
                    else:
                        v = torch.stack(v_list, dim=0)
                        similarity = torch.cosine_similarity(v.unsqueeze(1), v.unsqueeze(0), dim=-1)
                        logging.info(similarity)
                        w_glob_fl = FedAvg(w_locals, dict_len)
                        # writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    mod_progress_glob_fl = FedAvg_GMM(np.array(mod_progress_locals), dict_len)
                    logging.info(mod_progress_glob_fl)
                    if args.relearning:
                        if rnd % args.relearning_round == args.relearning_round-1 and rnd != args.num_epochs - 1:
                            logging.info('Re-learning')
                            re_glob = OrderedDict()
                            encoder_prefix2alpha = {
                                'module.flair': mod_progress_glob_fl[0],
                                'module.t1ce': mod_progress_glob_fl[1],
                                'module.t1': mod_progress_glob_fl[2],
                                'module.t2': mod_progress_glob_fl[3],
                            }
                            for k, v_new in w_glob_fl.items():
                                v_out = v_new
                                for prefix, alpha in encoder_prefix2alpha.items():
                                    if k.startswith(prefix):
                                        v_old = netglob_old.state_dict()[k].to(v_new.dtype).to(v_new.device)
                                        v_out = alpha * v_old + (1.0 - alpha) * v_new
                                re_glob[k] = v_out
                            netglob.load_state_dict(deepcopy(re_glob))
                            netglob_old.load_state_dict(deepcopy(re_glob))
                        else:
                            netglob.load_state_dict(deepcopy(w_glob_fl))
                    else:
                        netglob.load_state_dict(deepcopy(w_glob_fl))

                    if (rnd + 1) % 100 == 0 or (rnd >= (args.num_epochs - 5)):
                        file_name = os.path.join(args.savepath, 'model_{}.pth'.format(rnd + 1))
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        },
                            file_name)

                    if rnd >= (args.num_epochs - 5):
                        ##########Test the last epoch model
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('###########test last epoch model###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow(['WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice', 'WT HD95', 'TC HD95',
                                                 'ET HD95' 'ETPro HD95'])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)

                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))

            elif args.ReconBoost:
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals = []
                    mod_progress_locals = []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, local_mod_progress = local.train_ReconBoost(rnd, net=deepcopy(netglob).cuda(), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        mod_progress_locals.append(deepcopy(local_mod_progress))
                        # writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    mod_progress_glob_fl = FedAvg_GMM(np.array(mod_progress_locals), dict_len)
                    logging.info(mod_progress_glob_fl)
                    if args.relearning:
                        if rnd % args.relearning_round == args.relearning_round-1 and rnd != args.num_epochs - 1:
                            logging.info('Re-learning')
                            re_glob = OrderedDict()
                            encoder_prefix2alpha = {
                                'module.flair': mod_progress_glob_fl[0],
                                'module.t1ce': mod_progress_glob_fl[1],
                                'module.t1': mod_progress_glob_fl[2],
                                'module.t2': mod_progress_glob_fl[3],
                            }
                            for k, v_new in w_glob_fl.items():
                                v_out = v_new
                                for prefix, alpha in encoder_prefix2alpha.items():
                                    if k.startswith(prefix):
                                        v_old = netglob_old.state_dict()[k].to(v_new.dtype).to(v_new.device)
                                        v_out = alpha * v_old + (1.0 - alpha) * v_new
                                re_glob[k] = v_out
                            netglob.load_state_dict(deepcopy(re_glob))
                            netglob_old.load_state_dict(deepcopy(re_glob))
                        else:
                            netglob.load_state_dict(deepcopy(w_glob_fl))
                    else:
                        netglob.load_state_dict(deepcopy(w_glob_fl))

                    if (rnd + 1) % 100 == 0 or (rnd >= (args.num_epochs - 5)):
                        file_name = os.path.join(args.savepath, 'model_{}.pth'.format(rnd + 1))
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        },
                            file_name)

                    if rnd >= (args.num_epochs - 5):
                        ##########Test the last epoch model
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('###########test last epoch model###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow(['WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice', 'WT HD95', 'TC HD95',
                                                 'ET HD95' 'ETPro HD95'])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)

                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))

            elif args.test:
                checkpoint = torch.load(
                    "/home/szb/Incomplete modality fl/outputs/Brats2023_23clients_idt_dsnet_bs1_epoch300_lr2e-4_8531_mode5555_BMSFed/model_96.pth")
                netglob.load_state_dict(checkpoint['state_dict'])
                test_dice_score = AverageMeter()
                test_hd95_score = AverageMeter()
                csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                with torch.no_grad():
                    logging.info('###########test last epoch model###########')
                    file = open(csv_name, "a+")
                    csv_writer = csv.writer(file)
                    csv_writer.writerow(['WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice', 'WT HD95', 'TC HD95',
                                         'ET HD95' 'ETPro HD95'])
                    file.close()
                    for i, mask in enumerate(masks_test[::-1]):
                        logging.info('{}'.format(mask_name[::-1][i]))
                        file = open(csv_name, "a+")
                        csv_writer = csv.writer(file)
                        csv_writer.writerow([mask_name[::-1][i]])
                        file.close()
                        dice_score, hd95_score = test_dice_hd95_softmax(
                            test_loader,
                            netglob,
                            dataname=args.dataname,
                            feature_mask=mask,
                            mask_name=mask_name[::-1][i],
                            csv_name=csv_name,
                            visualize=bool(getattr(args, "vis_test", 0)),
                            vis_dir=os.path.join(args.savepath, "test_vis"),
                            vis_num=int(getattr(args, "vis_test_num", 2)),
                            vis_save_npz=False,
                            # only_case_name=getattr(args, "test_case_name", None),
                            only_case_name=None,
                        )
                        test_dice_score.update(dice_score)
                        test_hd95_score.update(hd95_score)

                    logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                    logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))

            else:
                na = NashMTL(n_tasks=args.n_clients, device=torch.device("cuda"))
                global_proto_dict = {}
                global_combo_proto_list, global_combo_counter_list = [], []
                # # # freeze encoder
                # checkpoint = torch.load("/home/szb/Incomplete modality fl/outputs/4clients_idt_mmformer_bs1_epoch300_lr2e-4_8531_timefuse_avg/model_296.pth")
                # netglob.load_state_dict(checkpoint['state_dict'])
                for rnd in range(0, args.num_epochs):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals = []
                    w_modes = []
                    mod_progress_locals = []
                    v_list = []
                    pre_sl = []
                    all_counters = []
                    mod_progress_glob_fl = np.array([0., 0., 0., 0.])
                    client_proto_results = []
                    all_clients_combo_proto_list = []
                    all_clients_combo_counter_list = []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, local_mod_progress, modal_counter, loc_proto_dict, w_mode, loc_proto_fuse, loc_counter_fuse = local.train(rnd, mod_progress_glob_fl, global_proto_dict, global_combo_proto_list, global_combo_counter_list, net=deepcopy(netglob).cuda(), writer=writer, mode=deepcopy(mode_glob).cuda())
                        client_proto_results.append(loc_proto_dict)
                        all_counters.append(deepcopy(modal_counter))
                        w_locals.append(deepcopy(w_local))
                        w_modes.append(deepcopy(w_mode))
                        mod_progress_locals.append(deepcopy(local_mod_progress))
                        all_clients_combo_proto_list.append(loc_proto_fuse)
                        all_clients_combo_counter_list.append(loc_counter_fuse)
                        v_i, slices = extract_shared_update_vector(
                            client_state=w_local,
                            server_state=netglob.state_dict())
                        v_list.append(v_i)
                    global_proto_dict = aggregate_modality_prototypes(client_proto_results)
                    global_combo_proto_list, global_combo_counter_list = aggregate_combo_prototypes(
                        all_clients_combo_proto_list,
                        all_clients_combo_counter_list,
                        feat_dim=8,
                        num_combos=15,
                        num_classes=4,
                        writer=writer,
                        global_step=rnd + 1,
                        tb_prefix="Server/ComboProtoSim"
                    )
                    global_flair_proto = global_proto_dict['flair_proto']
                    global_t1ce_proto = global_proto_dict['t1ce_proto']
                    global_t1_proto = global_proto_dict['t1_proto']
                    global_t2_proto = global_proto_dict['t2_proto']
                    compute_proto_cosine_similarity(global_proto_dict, writer, rnd)  # tensorboard

                    mod_progress_glob_fl = FedAvg_GMM(np.array(mod_progress_locals), dict_len)
                    logging.info(mod_progress_glob_fl)
                    if args.Gradient_Conflict_Technech:
                        all_counters = torch.stack(all_counters, dim=0)  # shape (N,4)
                        v = torch.stack(v_list, dim=0)    # ours/CAGrad/Nash-MTL/FairGrad
                        # v = v_list    # others
                        w_glob_fl = federated_aggregate_mmformer(args, netglob.state_dict(), w_locals, mod_progress_locals, v, slices, na, all_counters)
                        w_glob_mode = FedAvg(w_modes, dict_len)
                    else:
                        v = torch.stack(v_list, dim=0)
                        similarity = torch.cosine_similarity(v.unsqueeze(1), v.unsqueeze(0), dim=-1)
                        logging.info(similarity)
                        w_glob_fl = FedAvg(w_locals, dict_len)
                    if args.relearning:
                        if rnd % args.relearning_round == args.relearning_round-1 and rnd != args.num_epochs - 1:
                            logging.info('Re-learning')
                            re_glob = OrderedDict()
                            encoder_prefix2alpha = {
                                'module.flair': mod_progress_glob_fl[0],
                                'module.t1ce': mod_progress_glob_fl[1],
                                'module.t1': mod_progress_glob_fl[2],
                                'module.t2': mod_progress_glob_fl[3],
                            }
                            for k, v_new in w_glob_fl.items():
                                v_out = v_new
                                for prefix, alpha in encoder_prefix2alpha.items():
                                    if k.startswith(prefix):
                                        v_old = netglob_old.state_dict()[k].to(v_new.dtype).to(v_new.device)
                                        v_out = alpha * v_old + (1.0 - alpha) * v_new
                                re_glob[k] = v_out
                            netglob.load_state_dict(deepcopy(re_glob))
                            netglob_old.load_state_dict(deepcopy(re_glob))
                        else:
                            netglob.load_state_dict(deepcopy(w_glob_fl))
                    else:
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        mode_glob.load_state_dict(deepcopy(w_glob_mode))

                    # if (rnd + 1) % 100 == 99 or (rnd >= (args.num_epochs - 5)) or (rnd == 49):
                    if rnd == 295:
                        file_name = os.path.join(args.savepath, 'model_{}.pth'.format(rnd + 1))
                        torch.save({
                            'epoch': rnd,
                            'state_dict': netglob.state_dict(),
                        },
                            file_name)

                    if rnd >= (args.num_epochs - 5):
                        ##########Test the last epoch model
                        test_dice_score = AverageMeter()
                        test_hd95_score = AverageMeter()
                        csv_name = os.path.join(ckpts, '{}.csv'.format(args.model))
                        with torch.no_grad():
                            logging.info('###########test last epoch model###########')
                            file = open(csv_name, "a+")
                            csv_writer = csv.writer(file)
                            csv_writer.writerow(['WT Dice', 'TC Dice', 'ET Dice', 'ETPro Dice', 'WT HD95', 'TC HD95',
                                                 'ET HD95' 'ETPro HD95'])
                            file.close()
                            for i, mask in enumerate(masks_test[::-1]):
                                logging.info('{}'.format(mask_name[::-1][i]))
                                file = open(csv_name, "a+")
                                csv_writer = csv.writer(file)
                                csv_writer.writerow([mask_name[::-1][i]])
                                file.close()
                                dice_score, hd95_score = test_dice_hd95_softmax(
                                    test_loader,
                                    netglob,
                                    dataname=args.dataname,
                                    feature_mask=mask,
                                    mask_name=mask_name[::-1][i],
                                    csv_name=csv_name,
                                    visualize=bool(getattr(args, "vis_test", 0)),
                                    vis_dir=os.path.join(args.savepath, "test_vis"),
                                    vis_num=int(getattr(args, "vis_test_num", 2)),
                                    vis_save_npz=False,
                                )
                                test_dice_score.update(dice_score)
                                test_hd95_score.update(hd95_score)

                            logging.info('Avg Dice scores: {}'.format(test_dice_score.avg))
                            logging.info('Avg HD95 scores: {}'.format(test_hd95_score.avg))
        torch.cuda.empty_cache()

