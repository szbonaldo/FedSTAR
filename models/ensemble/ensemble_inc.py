import torch
import torch.nn as nn
import torch.nn.functional as F
from models.ensemble.unet3d_parallel import UNet as UNetPara


class MaskContextRegionFusion(nn.Module):
    """
    Region-aware fusion gate with input:
        gate_input_m = [h_m, c_S, e_mask]

    h_m:
        modality-specific decoder feature, [B, F, H, W, D]

    c_S:
        visible-modality context feature, masked mean of available modality features

    e_mask:
        available-modality mask embedding, expanded to spatial grid

    输出：
        fuse_logits: [B, C, H, W, D]
        fuse_feat:   [B, F, H, W, D]
        alpha:       [B, M, C, H, W, D]
    """
    def __init__(
            self,
            num_modal=4,
            num_cls=4,
            feat_dim=32,
            mask_emb_dim=8,
            hidden_dim=32,
    ):
        super().__init__()
        self.num_modal = num_modal
        self.num_cls = num_cls
        self.feat_dim = feat_dim
        self.mask_emb_dim = mask_emb_dim

        self.mask_embed = nn.Sequential(
            nn.Linear(num_modal, mask_emb_dim),
            nn.ReLU(inplace=True),
        )

        in_ch = feat_dim * 2 + mask_emb_dim

        self.gate = nn.Sequential(
            nn.Conv3d(in_ch, hidden_dim, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv3d(hidden_dim, num_cls, kernel_size=1, bias=True),
        )

        # 重要：最后一层零初始化，使训练初始时 score 近似全 0。
        # 对可见模态 softmax 后接近平均融合，不会一开始破坏原 DSNet。
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, logits_list, feat_list, mask):
        """
        logits_list: list length M, each [B, C, H, W, D]
        feat_list:   list length M, each [B, F, H, W, D]
        mask:        [B, M] bool
        """
        mask = mask.bool()
        B = mask.size(0)
        M = self.num_modal

        logits_stack = torch.stack(logits_list, dim=1)  # [B, M, C, H, W, D]
        feat_stack = torch.stack(feat_list, dim=1)      # [B, M, F, H, W, D]

        _, _, _, H, W, D = logits_stack.shape

        visible = mask.bool()
        visible_f = visible.float().view(B, M, 1, 1, 1, 1)

        # c_S: 当前可用模态的上下文特征
        context = (feat_stack * visible_f).sum(dim=1) / visible_f.sum(dim=1).clamp_min(1.0)

        # e_mask: 当前可用模态组合 embedding
        mask_emb = self.mask_embed(mask.float())  # [B, mask_emb_dim]
        mask_emb = mask_emb[:, :, None, None, None].expand(-1, -1, H, W, D)

        score_list = []

        for m in range(M):
            h_m = feat_stack[:, m]  # [B, F, H, W, D]

            gate_in = torch.cat(
                [h_m, context, mask_emb],
                dim=1
            )

            score_m = self.gate(gate_in)  # [B, C, H, W, D]
            score_list.append(score_m)

        score = torch.stack(score_list, dim=1)  # [B, M, C, H, W, D]

        # 不可用模态不参与 softmax
        score = score.masked_fill(
            ~visible[:, :, None, None, None, None],
            -1e9
        )

        # 在模态维度做 softmax
        alpha = torch.softmax(score, dim=1)  # [B, M, C, H, W, D]

        # 融合 logits
        fuse_logits = (alpha * logits_stack).sum(dim=1)

        # 融合 feature：类别维 alpha 做平均，作为 feature 级权重
        alpha_feat = alpha.mean(dim=2, keepdim=True)  # [B, M, 1, H, W, D]
        fuse_feat = (alpha_feat * feat_stack).sum(dim=1)

        return fuse_logits, fuse_feat, alpha


class Ensemble(nn.Module):
    def __init__(self, in_channels, out_channels,
                 output='list',
                 exchange=False,
                 feature=False,
                 modality_specific_norm=True,
                 width_ratio=1.,
                 sharing=True,
                 use_region_fusion=False,
                 fusion_hidden_dim=32,
                 mask_emb_dim=8,
                 **kwargs):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.output = output
        self.feature = feature
        self.modality_specific_norm = modality_specific_norm
        self.width_ratio = width_ratio
        self.sharing = sharing
        self.use_region_fusion = use_region_fusion
        self.last_fusion_alpha = None
        if self.modality_specific_norm and sharing:
            self.module = UNetPara(1, out_channels, num_modalities=in_channels, parallel=True,
                            exchange=exchange, feature=feature, width_multiplier=width_ratio)
        else:
            raise NotImplementedError()
        feat_dim = int(32 * width_ratio)

        if self.use_region_fusion:
            self.region_fusion = MaskContextRegionFusion(
                num_modal=in_channels,
                num_cls=out_channels,
                feat_dim=feat_dim,
                mask_emb_dim=mask_emb_dim,
                hidden_dim=fusion_hidden_dim,
            )
        else:
            self.region_fusion = None
        # else:
        #     if sharing:
        #         self.module = UNet(1, out_channels, width_multiplier=width_ratio)
        #     elif not sharing:
        #         self.module = nn.ModuleList()
        #         for ii in range(in_channels):
        #             self.module.append(UNet(1, out_channels, width_multiplier=width_ratio))
        #     else:
        #         raise NotImplementedError()
        self.is_training = False
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                torch.nn.init.kaiming_normal_(m.weight) #

        # self.weights = nn.parameter.Parameter(torch.ones(in_channels) / in_channels, requires_grad=True)

    def forward(self, x, mask, target=None, weights=None):
        x = [x[:, i:i + 1] for i in range(self.in_channels)]

        if self.modality_specific_norm:
            (out, de_fe) = self.module(x)
        else:
            if self.sharing:
                out = [self.module(x_i) for x_i in x]
            else:
                out = [self.module[ii](x_i) for ii, x_i in enumerate(x)]

        if self.output == 'list' and self.is_training:
            preserved = list(range(self.in_channels))
            for num in range(self.in_channels):
                if mask[0, num] == False:
                    preserved.remove(num)

            if self.use_region_fusion:
                out_mul, de_fe_mul, alpha = self.region_fusion(out, de_fe, mask)
                self.last_fusion_alpha = alpha
            else:
                out_all = torch.stack(out, dim=0)
                out_mul = torch.mean(out_all[preserved], dim=0)

                de_fe_all = torch.stack(de_fe, dim=0)
                de_fe_mul = torch.mean(de_fe_all[preserved], dim=0)

                self.last_fusion_alpha = None

            out.append(out_mul)
            de_fe.append(de_fe_mul)

            return out, de_fe

        preserved = list(range(self.in_channels))
        for num in range(self.in_channels):
            if mask[0, num] == False:
                preserved.remove(num)

        if self.use_region_fusion:
            out_mul, de_fe_mul, alpha = self.region_fusion(out, de_fe, mask)
            self.last_fusion_alpha = alpha
            return nn.Softmax(dim=1)(out_mul)

        out = torch.stack(out, dim=0)

        if weights is None:
            self.last_fusion_alpha = None
            return nn.Softmax(dim=1)(torch.mean(out[preserved], dim=0))
        else:
            self.last_fusion_alpha = None
            w = weights[preserved] / weights[preserved].sum()
            return nn.Softmax(dim=1)(torch.einsum('mncwhd,m->ncwhd', out[preserved], w))

    def shared_module_zero_grad(self,):
        for module in self.shared_modules:
            module.zero_grad()

    def DiceCoef(self, preds, targets, num_cls):
        eps = 1e-7
        class_num = num_cls
        sigmoid = nn.Softmax(dim=1)
        preds = sigmoid(preds)
        loss = torch.zeros(class_num, device=preds.device)
        for i in range(class_num):
            pred = preds[:, i, :, :, :]
            target = targets[:, i, :, :, :]
            intersection = (pred * target).sum()

            loss[i] += 1 - ((2.0 * intersection) / (pred.sum() + target.sum() + eps))
        return torch.mean(loss)
