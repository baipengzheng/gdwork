# ...existing code...
import math
from typing import List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------
# 新增：样本级门控模块（独立于 CrossStitchFusion）
# 说明：参考 EpNet/相关工作思路——用 cls_token 预测 per-sample scaling，
# 然后在进入 cross-stitch 融合前对每一路的特征进行缩放（不修改 fusion 参数本身）。
# ---------------------------
class SampleGating(nn.Module):
    """
    Sample-level gating predicted from cls_token.

    - granularity="level": produces (B, num_levels, 1) scale per level -> broadcast to channels
    - granularity="channel": produces (B, num_levels, out_channels) per-channel scales

    Scale computation: scale = 1.0 + 0.5 * tanh(mlp(cls)), initialized to 1.0 (identity).
    """
    def __init__(self,
                 num_levels: int,
                 out_channels: int,
                 cls_dim: int,
                 hidden: int = 128,
                 granularity: str = "level"):
        super().__init__()
        assert granularity in ("level", "channel")
        self.num_levels = num_levels
        self.out_channels = out_channels
        self.granularity = granularity
        out_size = num_levels if granularity == "level" else (num_levels * out_channels)
        self.mlp = nn.Sequential(
            nn.LayerNorm(cls_dim),
            nn.Linear(cls_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, out_size)
        )
        # init last linear to zeros so initial scale == 1.0
        with torch.no_grad():
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, cls_token: torch.Tensor):
        """
        cls_token: (B, cls_dim)
        returns:
          scales: (B, num_levels, 1) if 'level' else (B, num_levels, out_channels)
        """
        B = cls_token.shape[0]
        logits = self.mlp(cls_token)  # (B, out_size)
        if self.granularity == "level":
            logits = logits.view(B, self.num_levels, 1)
            scales = 1.0 + 0.5 * torch.tanh(logits)  # in (0.5,1.5)
        else:
            logits = logits.view(B, self.num_levels, self.out_channels)
            scales = 1.0 + 0.5 * torch.tanh(logits)
        return scales


# ---------------------------
# existing CrossStitchFusion follows (unchanged, expects inputs already maps (B,C,H,W))
# ---------------------------
class CrossStitchFusion(nn.Module):
    """
    Cross-stitch fusion for two backbones' multi-scale features with explicit init and alignment helpers.

    Key points:
     - per-level 1x1 projection to out_channels (weights initialized)
     - per-level per-channel gating parameter p (sigmoid -> weight for stream A)
     - spatial alignment: 'resize_b_to_a' (default), 'resize_both_to_min', or 'learned_downsample'
     - level alignment: if lists differ in length, will broadcast/resize to match reference (see forward)
    """
    def __init__(self,
                 num_levels: int,
                 in_channels_a: List[int],
                 in_channels_b: List[int],
                 out_channels: int = 256,
                 init_balance: float = 0.9,
                 align_mode: str = "resize_b_to_a",
                 use_learned_downsample: bool = False):
        super().__init__()
        if not (len(in_channels_a) == len(in_channels_b) == num_levels):
            raise ValueError("in_channels_a/b must match num_levels")
        self.num_levels = num_levels
        self.out_channels = out_channels
        self.align_mode = align_mode
        self.use_learned_downsample = use_learned_downsample

        # projection convs
        self.proj_a = nn.ModuleList([nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_a])
        self.proj_b = nn.ModuleList([nn.Conv2d(c, out_channels, kernel_size=1) for c in in_channels_b])

        # optional learned downsample convs for stream B -> A (per-level)
        if use_learned_downsample:
            self.down_b = nn.ModuleList([nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=2, padding=1)
                                         for _ in range(num_levels)])
        else:
            self.down_b = None

        # gating params p (num_levels, out_channels)
        p_init = float(min(max(init_balance, 1e-6), 1 - 1e-6))
        logit = math.log(p_init / (1 - p_init))
        self.p = nn.Parameter(torch.full((num_levels, out_channels), logit, dtype=torch.float32))

        self._init_weights()

    def _init_weights(self):
        # init projection convs (kaiming), biases zero
        for conv in list(self.proj_a) + list(self.proj_b):
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
            if conv.bias is not None:
                nn.init.zeros_(conv.bias)
        if self.down_b is not None:
            for conv in self.down_b:
                nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
                if conv.bias is not None:
                    nn.init.zeros_(conv.bias)
        # p already initialized via constructor

    def _match_num_levels(self, feats_ref: List[torch.Tensor], feats_other: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Ensure feats_other has same number of levels as feats_ref.
        Strategy: if other has fewer levels, upsample/duplicate its highest-res levels;
                  if other has more, select a subset evenly.
        """
        Lref = len(feats_ref); Loth = len(feats_other)
        if Lref == Loth:
            return feats_other
        if Loth < Lref:
            # duplicate nearest-levels by simple interpolation of spatial shapes
            out = []
            for i in range(Lref):
                # map i -> idx in other
                idx = int(round(i * (Loth - 1) / max(1, Lref - 1)))
                t = feats_other[idx]
                # if spatial differs, resize to reference later in forward
                out.append(t)
            return out
        else:
            # more levels in other: select evenly spaced indices
            out = []
            for i in range(Lref):
                idx = int(round(i * (Loth - 1) / max(1, Lref - 1)))
                out.append(feats_other[idx])
            return out

    def forward(self,
                features_a: List[torch.Tensor],
                features_b: List[torch.Tensor]) -> List[torch.Tensor]:
        """
        Args:
          features_a / features_b: lists len = num_levels (or will be adapted), each (B,C,H,W)
        Returns:
          fused: list len = num_levels, each (B, out_channels, H_ref, W_ref)
        """
        # basic checks and adapt number of levels
        if len(features_a) != self.num_levels:
            raise ValueError("features_a length must equal num_levels")
        # adapt features_b to same number of levels as a
        if len(features_b) != self.num_levels:
            features_b = self._match_num_levels(features_a, features_b)

        fused = []
        device = features_a[0].device
        for lvl in range(self.num_levels):
            a = features_a[lvl].to(device)
            b = features_b[lvl].to(device)
            pa = self.proj_a[lvl](a)  # (B,out,H,W)
            pb = self.proj_b[lvl](b)

            Ha, Wa = pa.shape[-2], pa.shape[-1]
            Hb, Wb = pb.shape[-2], pb.shape[-1]

            # align spatial sizes
            if self.align_mode == "resize_b_to_a":
                if (Hb, Wb) != (Ha, Wa):
                    # if learned downsample is requested and pb larger, apply learned downsample iteratively
                    if self.use_learned_downsample and Hb >= Ha:
                        while pb.shape[-2] > Ha and pb.shape[-1] > Wa:
                            pb = self.down_b[lvl](pb)
                        if pb.shape[-2] != Ha or pb.shape[-1] != Wa:
                            pb = F.interpolate(pb, size=(Ha, Wa), mode="bilinear", align_corners=False)
                    else:
                        pb = F.interpolate(pb, size=(Ha, Wa), mode="bilinear", align_corners=False)
            elif self.align_mode == "resize_both_to_min":
                Hmin = min(Ha, Hb); Wmin = min(Wa, Wb)
                if (Ha, Wa) != (Hmin, Wmin):
                    pa = F.interpolate(pa, size=(Hmin, Wmin), mode="bilinear", align_corners=False)
                if (Hb, Wb) != (Hmin, Wmin):
                    pb = F.interpolate(pb, size=(Hmin, Wmin), mode="bilinear", align_corners=False)
            else:
                raise ValueError("unknown align_mode")

            w = torch.sigmoid(self.p[lvl]).view(1, -1, 1, 1).to(device)
            fused_lvl = w * pa + (1.0 - w) * pb
            fused.append(fused_lvl)
        return fused

# ---------------------------
# 辅助：在进入 CrossStitchFusion 前应用样本级门控
# ---------------------------
def apply_sample_gating_to_feature_list(features: List[torch.Tensor],
                                         scales: torch.Tensor):
    """
    features: list len = L, each (B,C,H,W)
    scales: if shape (B, L, 1) -> broadcast per-channel;
            if shape (B, L, C) -> per-channel scales.
    returns gated features list
    """
    B = features[0].shape[0]
    gated = []
    for lvl, feat in enumerate(features):
        C = feat.shape[1]
        if scales.dim() == 3 and scales.size(1) == len(features) and scales.size(2) == 1:
            s = scales[:, lvl, :].view(B, 1, 1, 1)  # (B,1,1,1)
            gated.append(feat * s)
        elif scales.dim() == 3 and scales.size(1) == len(features) and scales.size(2) == C:
            s = scales[:, lvl, :].view(B, C, 1, 1)  # (B,C,1,1)
            gated.append(feat * s)
        else:
            # fallback: no gating
            gated.append(feat)
    return gated

# convenience wrapper (keeps fusion layer parameters if used inside training)
def fuse_two_backbones_feats(features_a: List[torch.Tensor],
                             features_b: List[torch.Tensor],
                             out_channels: int = 256,
                             init_balance: float = 0.9,
                             align_mode: str = "resize_b_to_a",
                             use_learned_downsample: bool = False,
                             use_sample_gating: bool = False,
                             cls_token: Optional[torch.Tensor] = None,
                             cls_dim: Optional[int] = None,
                             gate_granularity: str = "level"):
    """
    Example usage:
      gate = SampleGating(num_levels, out_channels, cls_dim, granularity=...)
      scales = gate(cls_token)  # (B,L,1) or (B,L,C)
      gated_a = apply_sample_gating_to_feature_list(features_a, scales)
      fusion = CrossStitchFusion(...)
      fused = fusion(gated_a, features_b)
    This wrapper builds modules on-the-fly for quick experiments.
    """
    num_levels = len(features_a)
    in_a = [f.shape[1] for f in features_a]
    in_b = [f.shape[1] for f in features_b]
    device = features_a[0].device

    # optionally compute gating scales from cls_token and apply to stream A (or both streams if desired)
    if use_sample_gating:
        if cls_token is None or cls_dim is None:
            raise ValueError("cls_token and cls_dim must be provided when use_sample_gating=True")
        gate = SampleGating(num_levels=num_levels, out_channels=out_channels, cls_dim=cls_dim,
                            granularity=gate_granularity).to(device)
        scales = gate(cls_token.to(device))  # (B,L,1) or (B,L,C)
        # apply gating to features_a only (non-intrusive). If you want symmetric gating apply to both.
        features_a = apply_sample_gating_to_feature_list(features_a, scales)

    fusion = CrossStitchFusion(num_levels=num_levels,
                               in_channels_a=in_a,
                               in_channels_b=in_b,
                               out_channels=out_channels,
                               init_balance=init_balance,
                               align_mode=align_mode,
                               use_learned_downsample=use_learned_downsample).to(device)
    return fusion(features_a, features_b)

# ---------------------------
# 分析辅助函数与单元测试（放在模块末尾）
# ---------------------------
def analyze_feature_lists(before_feats: List[torch.Tensor],
                          after_feats: List[torch.Tensor],
                          prefix: str = ""):
    """
    简明统计：逐层打印 shape、全局 mean/std、L2 norm 以及 spatial-average per-channel std。
    before_feats / after_feats: list of (B,C,H,W)
    """
    print(f"\n=== Feature analysis {prefix} ===")
    L = len(before_feats)
    for i in range(L):
        b = before_feats[i]
        a = after_feats[i]
        assert b.dim() == 4 and a.dim() == 4
        B, Cb, Hb, Wb = b.shape
        _, Ca, Ha, Wa = a.shape
        mean_b = float(b.mean().detach().cpu())
        std_b = float(b.std().detach().cpu())
        norm_b = float(torch.norm(b).detach().cpu())
        mean_a = float(a.mean().detach().cpu())
        std_a = float(a.std().detach().cpu())
        norm_a = float(torch.norm(a).detach().cpu())

        # per-channel spatial std (averaged across channels) - indicates texture variation
        pc_std_b = float(b.view(B, Cb, -1).std(dim=-1).mean().detach().cpu())
        pc_std_a = float(a.view(B, Ca, -1).std(dim=-1).mean().detach().cpu())

        print(f"Level {i}: before shape={tuple(b.shape)}, after shape={tuple(a.shape)}")
        print(f"  before mean={mean_b:.6f}, std={std_b:.6f}, L2norm={norm_b:.4f}, per-ch-spatial-std(avg)={pc_std_b:.6f}")
        print(f"   after mean={mean_a:.6f}, std={std_a:.6f}, L2norm={norm_a:.4f}, per-ch-spatial-std(avg)={pc_std_a:.6f}")
        if norm_b > 1e-6:
            print(f"   norm ratio after/before={norm_a / norm_b:.4f}")
    print(f"=== End analysis {prefix} ===\n")


if __name__ == "__main__":
    """
    Quick local test:
      - 构造两路伪特征（不同 channel），三层金字塔
      - 测试无门控融合与有样本级门控（来自随机 cls_token）的差异
      - 打印融合前后统计信息
    """
    torch.manual_seed(42)
    device = "cpu"

    # 构造伪特征（stream A: 更少 channel，stream B: 更多 channel）
    B = 1
    feats_a = [
        torch.randn(B, 128, 64, 64, device=device),
        torch.randn(B, 256, 32, 32, device=device),
        torch.randn(B, 512, 16, 16, device=device),
    ]
    feats_b = [
        torch.randn(B, 192, 64, 64, device=device),
        torch.randn(B, 384, 32, 32, device=device),
        torch.randn(B, 768, 16, 16, device=device),
    ]

    # 没有 sample gating 的融合（baseline）
    fused_baseline = fuse_two_backbones_feats(features_a=feats_a,
                                             features_b=feats_b,
                                             out_channels=256,
                                             init_balance=0.9,
                                             align_mode="resize_b_to_a",
                                             use_learned_downsample=False,
                                             use_sample_gating=False)

    analyze_feature_lists(feats_a, fused_baseline, prefix="baseline (no sample gating)")

    # 使用 sample gating：模拟一个 cls_token（例如从 ViT 得到）
    cls_dim = 1024
    cls_token = torch.randn(B, cls_dim, device=device)

    fused_with_gate = fuse_two_backbones_feats(features_a=feats_a,
                                               features_b=feats_b,
                                               out_channels=256,
                                               init_balance=0.9,
                                               align_mode="resize_b_to_a",
                                               use_learned_downsample=False,
                                               use_sample_gating=True,
                                               cls_token=cls_token,
                                               cls_dim=cls_dim,
                                               gate_granularity="level")

    analyze_feature_lists(feats_a, fused_with_gate, prefix="with sample gating (applied to A)")

    # 对比 baseline vs gated（逐层打印 L2 norm ratio）
    print("Compare baseline vs gated (L2 norms per level):")
    for i in range(len(fused_baseline)):
        nb = float(torch.norm(fused_baseline[i]).detach().cpu())
        ng = float(torch.norm(fused_with_gate[i]).detach().cpu())
        print(f" Level {i}: baseline_norm={nb:.4f}, gated_norm={ng:.4f}, ratio(gated/baseline)={(ng/nb if nb>1e-6 else float('nan')):.4f}")

    print("\nTest finished. Suggestions:")
    print(" - 若 gated 对少数层改变明显，可实验将 gating 应用于两路或改为 per-channel 粒度。")
    print(" - 真实使用时请用真实 cls_token（来自 ViT），并先冻结 backbone 只训练 gating+fusion+head 以验证增益。")
