import torch

def split_mask_random(mask: torch.Tensor):
    """
    mask: (1, M) bool tensor
    return:
        selected_mask: (1, M) bool
        remaining_mask: (1, M) bool
    """
    assert mask.dim() == 2 and mask.size(0) == 1
    device = mask.device

    # 找到可用模态索引
    available = torch.where(mask[0])[0]  # (K,)
    assert len(available) > 0, "mask 中至少要有一个 True"

    # 随机选一个
    rand_idx = available[torch.randint(len(available), (1,), device=device)]

    # 构造 selected mask
    selected_mask = torch.zeros_like(mask)
    selected_mask[0, rand_idx] = True

    # 剩余模态
    remaining_mask = mask & (~selected_mask)

    return selected_mask, remaining_mask
