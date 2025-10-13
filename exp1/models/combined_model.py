# 整合 backbone + backbone_fused + FPN + Head 为单一模型，便于训练和推理
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataProcess import CombinedSegDetDataset
from neck_CFPNet import CFPNet
from head import EfficientDecoupledHead
from typing import List, Tuple, Dict, Any, Optional


class IntegratedModel(nn.Module):
    """
    使用 CFPNet (neck) 提取多尺度特征，并将这些特征传入 EfficientDecoupledHead (head)。
    特征多尺度顺序： [P2, P3, P4, P5] ，其中 P2 为最高分辨率。
    """

    def __init__(self, num_classes: int, device: Optional[torch.device] = None):
        super().__init__()
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # neck 和 head
        self.neck = CFPNet()
        # 根据 CFPNet 源码，选取的特征通道数分别为:
        # P2: init_conv -> 32
        # P3: CFP_Block_1 输出 -> 64
        # P4: CFP_Block_2 输出 -> 128
        # P5: output2_cat -> 259 (按 CFPNet 中拼接通道数)
        in_channels_list = [32, 64, 128, 259]
        self.head = EfficientDecoupledHead(in_channels_list=in_channels_list, num_classes=num_classes, num_anchors=1)

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor], torch.Tensor, List[torch.Tensor]]:
        """
        x: input image tensor (N,C,H,W)
        返回: head.forward 的原始输出 (cls_logits_list, reg_preds_list, seg_output, mask_coeff_list)
        """
        # 复用 CFPNet 内部模块，按 CFPNet.forward 的顺序生成中间特征
        # 用于保证不需要修改原 CFPNet.forward 实现
        # note: 直接调用 neck.forward() 会返回 classifier upsample 输出，我们这里需要中间特征
        # 下面按 neck 的 forward 流程逐步运行其子模块以提取多尺度特征
        # 输入 x 在 device 上
        x = x.to(self.device)

        # init conv
        output0 = self.neck.init_conv(x)                # P2 candidate (channels=32)

        # down-sample injections
        down_1 = self.neck.down_1(x)                    # 1/2
        down_2 = self.neck.down_2(x)                    # 1/4
        down_3 = self.neck.down_3(x)                    # 1/8

        # first concat + block1
        output0_cat = self.neck.bn_prelu_1(torch.cat([output0, down_1], dim=1))
        output1_0 = self.neck.downsample_1(output0_cat)
        output1 = self.neck.CFP_Block_1(output1_0)      # P3 (channels=64)

        # second concat + block2
        output1_cat = self.neck.bn_prelu_2(torch.cat([output1, output1_0, down_2], dim=1))
        output2_0 = self.neck.downsample_2(output1_cat)
        output2 = self.neck.CFP_Block_2(output2_0)      # P4 (channels=128)

        # third concat -> P5 candidate
        output2_cat = self.neck.bn_prelu_3(torch.cat([output2, output2_0, down_3], dim=1))  # channels ~259

        # assemble features in head-expected order: highest resolution first
        features = [output0, output1, output2, output2_cat]

        # pass to head
        cls_logits_list, reg_preds_list, seg_output, mask_coeff_list = self.head(features)

        return cls_logits_list, reg_preds_list, seg_output, mask_coeff_list


def build_dataloader(seg_root: str, det_root: str, det_csv: str, processor_path: str, batch_size: int = 1, num_workers: int = 2) -> DataLoader:
    """
    构建 CombinedSegDetDataset -> DataLoader，接口与 one_stage_train.py 保持一致。
    """
    dataset = CombinedSegDetDataset(
        seg_root=seg_root,
        det_root=det_root,
        det_csv=det_csv,
        config_path=processor_path,
        processor_path=processor_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=False, drop_last=False)
    return loader


def fuse_backbone_features(featuresmap: List[List[torch.Tensor]]) -> List[torch.Tensor]:
    """
    将每个 backbone 的同一尺度特征按通道顺序 concat 成单个特征图列表。

    输入:
      featuresmap: list of backbones -> each item is a list/tuple of level tensors (C,H,W)
                   e.g. [[b0_lvl0,b0_lvl1,b0_lvl2,b0_lvl3], [b1_lvl0,...], ...]

    返回:
      fused: list of length n_levels, 每项为 Tensor (C_total, H, W)
    """
    assert isinstance(featuresmap, (list, tuple)) and len(featuresmap) > 0, "featuresmap must be non-empty list"
    # 确定尺度数
    n_levels = None
    for b in featuresmap:
        assert isinstance(b, (list, tuple)), "each backbone entry must be list/tuple of level tensors"
        if n_levels is None:
            n_levels = len(b)
        else:
            assert len(b) == n_levels, "all backbones must provide same number of levels"

    fused: List[torch.Tensor] = []
    for lvl in range(n_levels):
        lvl_tensors = []
        for b in featuresmap:
            t = b[lvl]
            assert t is not None, f"backbone level tensor at lvl {lvl} is None"
            assert isinstance(t, torch.Tensor) and t.ndim == 3, "each level tensor must be (C,H,W)"
            lvl_tensors.append(t)
        # 检查空间尺寸一致
        H, W = lvl_tensors[0].shape[1], lvl_tensors[0].shape[2]
        for t in lvl_tensors:
            assert t.shape[1] == H and t.shape[2] == W, "spatial size mismatch among tensors to concat"
        # 在通道维度 (dim=0) 拼接
        fused_lvl = torch.cat(lvl_tensors, dim=0)
        fused.append(fused_lvl)
    return fused


def fuse_cls_tokens(cls_tokens: Optional[List[Optional[torch.Tensor]]]) -> Optional[torch.Tensor]:
    """
    将每个 backbone 的 cls token 合并（若全部为 None 返回 None）。
    合并策略：按顺序 cat 到一起（展平后 concat）。
    """
    if cls_tokens is None:
        return None
    toks = [t for t in cls_tokens if t is not None]
    if len(toks) == 0:
        return None
    flat = [t.view(-1) for t in toks]
    return torch.cat(flat, dim=0)


if __name__ == "__main__":
    # 简要示例：加载一批数据并通过 integrated model 前向一次
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = IntegratedModel(num_classes=80, device=device)
    model.eval()

    # 请根据项目路径调整下面三项
    seg_root = "../data/seg_data"
    det_root = "../data/detect_data"
    det_csv = "../data/detect_data/label.csv"
    processor_path = "../weights/"

    loader = build_dataloader(seg_root, det_root, det_csv, processor_path, batch_size=1, num_workers=0)
    with torch.no_grad():
        for batch in loader:
            # 从 dataset 得到 processor 输出（one_stage_train 风格）
            processed = batch.get("processed_inputs", None)
            if processed is None:
                # 如果 dataset 返回 image tensor，尝试使用 "image" 字段（保持与 dataset 接口一致）
                processed = batch.get("image", None)
                # 若 processed 为 tensor 则包装为 dict expected by model (assume already tensor)
                if isinstance(processed, torch.Tensor):
                    inputs = processed.to(device)
                else:
                    # 若 dataset 提供 processor outputs as dict (like one_stage_train), use that:
                    inputs = processed
            else:
                # processed 预期为 dict of tensors, 找到图像 tensor key 进行前向
                # 这里选择通用处理：若 processed 是 dict，尝试取第一个 tensor 并用其作为输入
                if isinstance(processed, dict):
                    # pick first tensor value
                    first_tensor = next((v for v in processed.values() if isinstance(v, torch.Tensor)), None)
                    assert first_tensor is not None, "processed dict contains no tensor"
                    inputs = first_tensor.to(device)
                else:
                    inputs = processed.to(device)

            # inputs 应为 (N,C,H,W)
            cls_logits, reg_preds, seg_feat, mask_coeffs = model(inputs)
            print("forward ok")
            break