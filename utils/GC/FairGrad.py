import logging

import numpy as np
import torch


def fairgrad(grads, num_tasks):
    """FairGrad with SGD
    Args:
        grads: tensor [num_tasks, dim]
    Return:
        g: manipulated gradient
    """
    alpha = 2.0
    w = torch.ones(num_tasks) / num_tasks
    GG = torch.mm(grads, grads.t()).cpu()

    niter = 20
    w_best = None
    obj_best = np.inf
    w.requires_grad = True
    optimizer = torch.optim.SGD([w], lr=0.1, momentum=0.5)
    for i in range(niter):
        optimizer.zero_grad()
        obj = torch.linalg.norm(
            torch.mv(GG, w) - torch.pow(1 / (w + 1e-8), 1 / alpha)
        ) ** 2
        if obj.item() < obj_best:
            obj_best = obj.item()
            w_best = w.clone()
        obj.backward()
        torch.nn.utils.clip_grad_norm_(w, max_norm=1.0)
        optimizer.step()
        w.data.clamp_(min=1e-8)
    w.requires_grad = False
    ww = w_best.to(grads.device)
    ww = ww / ww.sum()
    logging.info(f"weight:{ww}")
    g = (grads * ww.view(-1, 1)).sum(0)
    return g.detach()