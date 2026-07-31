import torch

@torch.no_grad()
def find_feasible_u(V, iters=2000, margin=1e-4, eps=1e-12):
    """
    尝试找到 u 使得 V@u >= margin（可行域）。
    这是一个感知机式/投影式的可行修正：每次把最违反的约束“推回去”。
    """
    # 初始用均值方向（常常比随机好）
    u = V.mean(dim=0)
    u = u / (u.norm() + eps)

    for _ in range(iters):
        dots = V @ u
        m = dots.min()
        if m >= margin:
            return u, True

        # 找到最违反的那条约束
        idx = torch.argmin(dots)
        v_bad = V[idx]

        # 让 v_bad^T u 增大：u <- u + step * v_bad
        # step 取到刚好把它推到 margin 附近（近似）
        step = (margin - dots[idx]) / (v_bad.norm()**2 + eps)
        u = u + step * v_bad
        u = u / (u.norm() + eps)

    return u, False

def maximize_product_projection(V, iters=300, lr=1.0, eps=1e-8, margin=1e-6):
    """
    maximize sum log(v_i^T u)
    s.t. ||u||=1 and v_i^T u >= margin

    V: (n, d)  (建议先把每行 v_i 归一化，会更稳定)
    """
    # 建议归一化每个 v_i（不改变夹角约束的符号，数值更稳）
    Vn = V / (V.norm(dim=1, keepdim=True) + eps)

    # 1) 先找可行起点
    u, ok = find_feasible_u(Vn, margin=margin)
    if not ok:
        raise ValueError("找不到使所有 v_i·u >= 0 的方向：这些向量可能不在同一半球（约束不可行）。")

    # 2) 在可行域内做梯度上升，使用 backtracking line search 保证不出界
    u = u.clone().requires_grad_(True)

    for _ in range(iters):
        dots = Vn @ u  # (n,)
        obj = torch.log(dots).sum()  # maximize
        obj.backward()
        grad = u.grad.detach()
        u.grad.zero_()

        # Riemannian / 切空间梯度：去掉沿 u 的分量（保持在单位球面上更新更稳）
        grad = grad - (grad @ u.detach()) * u.detach()

        # 线搜索：确保更新后仍满足所有 dots >= margin
        step = lr
        with torch.no_grad():
            for _ls in range(30):
                u_new = u.detach() + step * grad
                u_new = u_new / (u_new.norm() + eps)
                if (Vn @ u_new).min().item() >= margin:
                    u.data.copy_(u_new)
                    break
                step *= 0.5
            else:
                # 找不到可行步长，可能到了边界/数值不稳定，做一次可行修正
                u_fix, _ = find_feasible_u(Vn, margin=margin)
                u.data.copy_(u_fix)
    return u.detach()