# models/dsnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.ensemble.ensemble_inc import Ensemble


class Model(nn.Module):
    """
    DSNet wrapper.

    作用：
    1. 内部使用原始 DSNet / Ensemble。
    2. 对外返回格式伪装成 mmformer，兼容现有 LocalUpdate。
    3. 测试时只返回 fuse_pred，兼容 test_dice_hd95_softmax。
    """

    def __init__(
            self,
            num_cls=4,
            width_ratio=1.0,
            exchange=False,
            use_region_fusion=False,
            fusion_hidden_dim=32,
            mask_emb_dim=8,
    ):
        super().__init__()
        self.num_cls = num_cls
        self.mask_type = "idt"
        self.is_training = True

        self.dsnet = Ensemble(
            in_channels=4,
            out_channels=num_cls,
            output="list",
            exchange=exchange,
            feature=False,
            modality_specific_norm=True,
            width_ratio=width_ratio,
            sharing=True,
            use_region_fusion=use_region_fusion,
            fusion_hidden_dim=fusion_hidden_dim,
            mask_emb_dim=mask_emb_dim,
        )

    def _apply_mask(self, x, mask):
        """
        x:    [B, 4, H, W, D]
        mask: [B, 4]
        """
        mask = mask.bool()
        mask_view = mask.to(dtype=x.dtype, device=x.device).view(x.size(0), 4, 1, 1, 1)
        return x * mask_view

    def forward(self, x, mask):
        mask = mask.bool()
        x = self._apply_mask(x, mask)

        self.dsnet.is_training = self.is_training

        if self.is_training:
            out_logits, de_fe = self.dsnet(x, mask)

            # DSNet 原始输出：
            # out_logits[0:4] 是四个单模态 logits
            # out_logits[-1] 是可见模态平均融合 logits
            sep_logits = tuple(out_logits[:4])
            fuse_logits = out_logits[-1]

            sep_preds = tuple(
                F.softmax(logit, dim=1) if not isinstance(logit, int) else 0
                for logit in sep_logits
            )
            fuse_pred = F.softmax(fuse_logits, dim=1)

            # DSNet 没有 mmformer 那种 4 级 prm deep supervision。
            # 为了最小兼容当前 prmloss 逻辑，这里用最终融合预测作为一个 prm 输出。
            prm_preds = (fuse_pred,)

            kd_pred = F.log_softmax(fuse_logits, dim=1)

            # 当前最基本 DSNet 训练不会用这些 feature，保留占位即可。
            sep_feature = tuple(de_fe[:4]) if isinstance(de_fe, list) else None
            x5_inter = de_fe[-1] if isinstance(de_fe, list) else None
            multi_feature = de_fe[-1] if isinstance(de_fe, list) else None

            return (
                fuse_pred,
                sep_preds,
                prm_preds,
                kd_pred,
                sep_logits,
                fuse_logits,
                sep_feature,
                x5_inter,
                multi_feature,
            )

        # 测试阶段：返回 softmax 后的融合概率图
        return self.dsnet(x, mask)