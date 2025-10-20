import os
from pathlib import Path
from typing import Dict, Any, List, Optional

import torch
import numpy as np


def load_saved_embeddings(save_dir: str, map_to_numpy: bool = True) -> Dict[str, Dict[str, Any]]:
    """
    加载 backbone.save() 保存的每个 .pt 文件（每个文件一个样本的 dict）。
    返回一个 mapping:
      key: 保存文件名 或 original_filepath 如果存在
      value: {
        "original_filepath": str,
        "cls_token": torch.Tensor or None (or numpy if map_to_numpy True),
        "features": { "level_0": {"tensor": Tensor/ndarray, "Hp":int, "Wp":int}, ... }
      }
    """
    p = Path(save_dir)
    if not p.exists() or not p.is_dir():
        raise ValueError(f"{save_dir} is not a valid directory")

    out: Dict[str, Dict[str, Any]] = {}
    for fn in sorted(p.glob("*.pt")):
        try:
            data = torch.load(fn, map_location="cpu")
        except Exception as e:
            print(f"skip {fn.name}: load error {e}")
            continue

        orig = data.get("original_filepath") or data.get("original_file") or fn.stem
        cls = data.get("cls_token", None)
        feats = data.get("features", {})

        # convert tensors -> numpy if requested
        if map_to_numpy:
            cls_np = cls.numpy() if (cls is not None and isinstance(cls, torch.Tensor)) else cls
            feats_out = {}
            for lvl, v in feats.items():
                t = v.get("tensor", None)
                if isinstance(t, torch.Tensor):
                    arr = t.numpy()
                else:
                    arr = t
                feats_out[lvl] = {"tensor": arr, "Hp": int(v.get("Hp")) if v.get("Hp") is not None else None,
                                  "Wp": int(v.get("Wp")) if v.get("Wp") is not None else None}
            out_key = orig if isinstance(orig, str) else fn.stem
            out[out_key] = {"original_filepath": orig, "cls_token": cls_np, "features": feats_out}
        else:
            out_key = orig if isinstance(orig, str) else fn.stem
            out[out_key] = {"original_filepath": orig, "cls_token": cls, "features": feats}

    return out


def stack_cls_tokens(mapping: Dict[str, Dict[str, Any]]) -> Optional[np.ndarray]:
    """尝试将所有样本的 cls_token 堆叠为 (N, D) numpy 数组；若有缺失或维度不一致则返回 None"""
    keys = sorted(mapping.keys())
    tokens: List[np.ndarray] = []
    for k in keys:
        cls = mapping[k]["cls_token"]
        if cls is None:
            return None
        arr = cls if isinstance(cls, np.ndarray) else (cls.numpy() if isinstance(cls, torch.Tensor) else None)
        if arr is None:
            return None
        tokens.append(arr.reshape(-1))
    # check dims
    shapes = {t.shape for t in tokens}
    if len(shapes) != 1:
        return None
    return np.stack(tokens, axis=0)


def example_usage():
    save_dir = r"d:\study\graduation_work\gdexp1\exp1\models\saved_embeddings"  # 修改为你的保存目录
    mapping = load_saved_embeddings(save_dir, map_to_numpy=True)
    print(f"loaded {len(mapping)} samples from {save_dir}")

    # 打印前几个样本的信息
    for i, (k, v) in enumerate(mapping.items()):
        if i >= 5:
            break
        print(f"{i}: key={k}, original={v['original_filepath']}")
        cls = v["cls_token"]
        if cls is not None:
            print(f"    cls_token shape: {np.asarray(cls).shape}")
        for lvl, info in v["features"].items():
            tensor = info["tensor"]
            print(f"    {lvl}: tensor shape {np.asarray(tensor).shape}, Hp={info.get('Hp')} Wp={info.get('Wp')}")

    # 尝试堆叠 cls token
    stacked = stack_cls_tokens(mapping)
    if stacked is not None:
        print("stacked cls_token shape:", stacked.shape)
        # 示例：保存为 numpy 文件
        np.save(os.path.join(save_dir, "cls_tokens_stacked.npy"), stacked)
    else:
        print("cannot stack cls tokens (missing or inconsistent dims)")


if __name__ == "__main__":
    example_usage()
