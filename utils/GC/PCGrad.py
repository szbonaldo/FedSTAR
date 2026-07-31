import copy
import random
import torch


def _project_conflicting(grads, reduction='mean'):
    pc_grad = copy.deepcopy(grads)
    for g_i in pc_grad:
        random.shuffle(grads)
        for g_j in grads:
            g_i_g_j = torch.dot(g_i, g_j)
            if g_i_g_j < 0:
                g_i -= (g_i_g_j) * g_j / (g_j.norm() ** 2)
    merged_grad = torch.zeros_like(grads[0]).to(grads[0].device)
    if reduction == 'mean':
        merged_grad = torch.stack([g for g in pc_grad]).mean(dim=0)
    elif reduction == 'sum':
        merged_grad = torch.stack([g for g in pc_grad]).sum(dim=0)
    return merged_grad
