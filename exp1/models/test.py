import os
from typing import Optional, Sequence
import torch
import numpy as np
import matplotlib.pyplot as plt


def visualize_feature_pt(
    pt_path: str,
    aggregate: str = "mean",       # "mean" or "max" or "sum" or "channel"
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
    if feats_map_list is None:
        print("  WARNING: no 'featuresmap' found in file.")
        return

    # 打印总体信息：特征图个数（backbone 数量）
    print(f"  total feature maps (backbones): {len(feats_map_list[0])}")

    # ensure output dir
    if save_fig and out_dir is None:
        out_dir = os.path.dirname(pt_path)

    for b_idx, fmap in enumerate(feats_map_list[0]):
        # fmap may be numpy or torch tensor
        if fmap is None:
            print(f"  backbone[{b_idx}]: None")
            continue

        if isinstance(fmap, np.ndarray):
            t = torch.from_numpy(fmap)
        elif isinstance(fmap, torch.Tensor):
            t = fmap
        else:
            print(f"  backbone[{b_idx}]: unsupported type {type(fmap)}")
            continue

        # squeeze possible batch dim
        if t.ndim == 4 and t.shape[0] == 1:
            t = t.squeeze(0)
        if t.ndim == 4 and t.shape[0] != 1:
            # unexpected batch>1, take first
            t = t[0]
        if t.ndim != 3:
            print(f"  backbone[{b_idx}]: unexpected tensor shape {t.shape}, skip")
            continue

        C, H, W = t.shape
        stats = {
            "dtype": t.dtype,
            "min": float(t.min()),
            "max": float(t.max()),
            "mean": float(t.mean()),
            "std": float(t.std()),
            "shape": (C, H, W),
        }
        # 打印该 backbone 的特征图个数（channels 视为通道维）与 shape
        print(f"  backbone[{b_idx}] shape={C}x{H}x{W}, dtype={stats['dtype']}, min={stats['min']:.4f}, max={stats['max']:.4f}, mean={stats['mean']:.4f}")

        # reduce channels to single heatmap
        if aggregate == "mean":
            heat = t.mean(dim=0)
        elif aggregate == "max":
            heat, _ = t.max(dim=0)
        elif aggregate == "sum":
            heat = t.sum(dim=0)
        elif aggregate == "channel":
            if channel_idx is None:
                channel_idx = 0
            if channel_idx < 0 or channel_idx >= C:
                print(f"    requested channel_idx {channel_idx} out of range (0..{C-1}), using 0")
                channel_idx = 0
            heat = t[channel_idx]
            print(f"    showing channel {channel_idx}")
        else:
            raise ValueError("aggregate must be one of ['mean','max','sum','channel']")

        heat_np = heat.detach().cpu().numpy()

        # normalize for better visualization (optional)
        vmin, vmax = np.percentile(heat_np, [1, 99])
        plt.figure(figsize=figsize)
        plt.imshow(heat_np, cmap=cmap, interpolation="bilinear", vmin=vmin, vmax=vmax)
        plt.title(f"{os.path.basename(pt_path)}  backbone[{b_idx}]  {C}x{H}x{W}  agg={aggregate}")
        plt.axis("off")
        plt.colorbar(fraction=0.046, pad=0.04)

        if save_fig:
            out_fname = f"{os.path.splitext(os.path.basename(pt_path))[0]}_b{b_idx}_agg-{aggregate}"
            if aggregate == "channel":
                out_fname += f"_ch{channel_idx}"
            out_fname += ".png"
            out_path = os.path.join(out_dir, out_fname)
            plt.savefig(out_path, bbox_inches="tight", dpi=150)
            print(f"    saved figure -> {out_path}")

        plt.show()
        plt.close()

    # 打印 cls_token 的信息（如果存在）
    if cls_list is None:
        print("  WARNING: no 'cls_token' found in features.")
    else:
        # cls_list 预期为 per-backbone 列表
        print(f"  cls_token list length: {len(cls_list)}")
        for i, ct in enumerate(cls_list):
            if ct is None:
                print(f"    backbone[{i}] cls_token: None")
            elif isinstance(ct, torch.Tensor):
                print(f"    backbone[{i}] cls_token shape: {tuple(ct.shape)} dtype: {ct.dtype}")
            else:
                print(f"    backbone[{i}] cls_token type: {type(ct)}")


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
    example_pt = r"D:\study\graduation_work\gdexp1\exp1\models\saved_features\00000_rotate0_task1.pt"  # 替换为你的 .pt 文件路径或目录
    if os.path.isfile(example_pt):
        visualize_feature_pt(example_pt, aggregate="mean", save_fig=False)
    else:
        # 如果没有指定文件，尝试展示当前目录下所有 .pt
        visualize_dir(".", aggregate="mean", save_fig=False)