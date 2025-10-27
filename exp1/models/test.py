import os
from typing import Optional, Sequence
import torch
import numpy as np
import matplotlib.pyplot as plt


def visualize_feature_pt(
        pt_path: str,
        aggregate: str = "mean",  # "mean" or "max" or "sum" or "channel"
        channel_idx: Optional[int] = None,
        figsize: tuple = (6, 6),
        cmap: str = "viridis",
        save_fig: bool = False,
        out_dir: Optional[str] = None,
):
    """
    读取 single .pt（按照 one_stage_solve 保存的结构），打印调试信息并绘制每个 backbone 的 feature map 热力图。
    - pt 文件结构预期:
        { "names": <image_name>, "features": { "featuresmap": [tensor,...], "cls_token": [...] } }
      其中每个 tensor 期望为 (C,H,W) 或 (1,C,H,W)/(B,C,H,W)（会自动 squeeze batch dim）。
    参数:
      - aggregate: how to reduce channel dim -> "mean"/"max"/"sum"/"channel"
      - channel_idx: 指定 channel 下标（仅当 aggregate=="channel" 或者想查看特定通道时有用）
      - save_fig: 是否把图片保存为文件
      - out_dir: 保存目录（默认为 pt 文件所在目录）
    """
    data = torch.load(pt_path, map_location="cpu")
    name = data.get("names", None)
    feats_container = data.get("features", {})
    feats_map_list = feats_container.get("featuresmap", None)
    cls_list = feats_container.get("cls_token", None)

    print(f"Load: {pt_path}")
    print(f"  image name: {name}")

    for f in feats_map_list[0]:
        print(f.shape)
    # 打印总体信息：特征图个数（backbone 数量）
    print(f"  total feature maps (backbones): {len(feats_map_list)}")


def visualize_dir(dir_path: str, pattern: str = ".pt", **kwargs):
    """遍历目录，按文件顺序逐个调用 visualize_feature_pt 打印并显示热力图。"""
    files = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith(pattern)])
    if not files:
        print("No files found in", dir_path)
        return
    for p in files:
        visualize_feature_pt(p, **kwargs)


if __name__ == "__main__":
    # 示例用法（在本地运行）
    # python exp1/models/visualize_features.py
    example_pt = f"D:\study\graduation_work\gdexp1\exp1\data\detect_data\\000000_task2.pt"  # 替换为你的 .pt 文件路径或目录
    if os.path.isfile(example_pt):
        visualize_feature_pt(example_pt, aggregate="mean", save_fig=False)
    else:
        # 如果没有指定文件，尝试展示当前目录下所有 .pt
        visualize_dir(".", aggregate="mean", save_fig=False)
