import torch
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os

# Simple saliency utilities that accept transformer token tensors (from pretain_model outputs)
# and visualize saliency over the original image.
#
# Two lightweight methods implemented:
# - "l2": per-patch L2 norm of token embeddings
# - "dot": absolute dot-product between cls_token and patch token (global-aware)
#
# Usage:
# - import pretain_model (it will run and provide `outputs`, `inputs`, `config`)
# - call visualize_saliency_from_pretain(pretain_model.outputs, pretain_model.inputs, pretain_model.config, method='l2')
# Outputs two PNGs in current working dir (saliency_<method>.png)

def _infer_patch_grid_length(L, img_h, img_w, config):
    patch_size = getattr(config, "patch_size", None)
    if patch_size is not None:
        Hp = img_h // patch_size
        Wp = img_w // patch_size
        has_cls = (L == Hp * Wp + 1)
        return Hp, Wp, has_cls
    # fallback: try square grid detection
    if int(np.sqrt(L - 1)) ** 2 == (L - 1):
        Hp = Wp = int(np.sqrt(L - 1)); has_cls = True
    elif int(np.sqrt(L)) ** 2 == L:
        Hp = Wp = int(np.sqrt(L)); has_cls = False
    else:
        Hp = Wp = int(np.sqrt(max(1, L))); has_cls = (L == Hp * Wp + 1)
    return Hp, Wp, has_cls

def tokens_to_map(tokens: torch.Tensor, Hp: int, Wp: int, drop_cls: bool):
    # tokens: (B, L, D)
    B, L, D = tokens.shape
    if drop_cls:
        if tokens.shape[1] == Hp * Wp + 1:
            tokens = tokens[:, 1:, :]
        else:
            tokens = tokens[:, :Hp * Wp, :]
    # -> (B, D, Hp, Wp)
    return tokens.permute(0, 2, 1).contiguous().view(B, D, Hp, Wp)

def compute_saliency_map(tokens: torch.Tensor, cls_token: torch.Tensor, img_size: tuple,
                         config, method: str = "l2", normalize=True):
    """
    tokens: Transformer last_hidden_state or any hidden_state (B, L, D)
    cls_token: (B, D) or None
    img_size: (H_img, W_img)
    config: model config (may contain patch_size)
    method: 'l2' or 'dot'
    returns: saliency map upsampled to img_size as numpy array (H, W) in [0,1]
    """
    device = tokens.device
    B, L, D = tokens.shape
    img_h, img_w = img_size
    Hp, Wp, has_cls = _infer_patch_grid_length(L, img_h, img_w, config)
    drop_cls = has_cls

    # convert tokens to spatial map (B, D, Hp, Wp)
    feat_map = tokens_to_map(tokens, Hp, Wp, drop_cls)  # (B, D, Hp, Wp)

    if method == "l2":
        # per-location L2 norm across channels
        sal = torch.norm(feat_map, p=2, dim=1, keepdim=True)  # (B,1,Hp,Wp)
    elif method == "dot":
        if cls_token is None:
            # fallback to l2
            sal = torch.norm(feat_map, p=2, dim=1, keepdim=True)
        else:
            # use first sample only if batch>1
            cls = cls_token.unsqueeze(-1).unsqueeze(-1)  # (B,D,1,1)
            # dot: sum over channels of abs(cls * feat)
            dot = (feat_map * cls).sum(dim=1, keepdim=True).abs()  # (B,1,Hp,Wp)
            sal = dot
    else:
        raise ValueError("Unknown method")

    # pick first sample
    sal = sal[0:1]  # (1,1,Hp,Wp)
    # upsample to image size
    sal_up = F.interpolate(sal, size=(img_h, img_w), mode="bilinear", align_corners=False)  # (1,1,H,W)
    sal_up = sal_up.squeeze().detach().cpu().numpy()

    if normalize:
        mn, mx = float(sal_up.min()), float(sal_up.max())
        if mx - mn > 1e-6:
            sal_up = (sal_up - mn) / (mx - mn)
        else:
            sal_up = (sal_up - mn)

    return sal_up

def overlay_heatmap_on_image(pil_img: Image.Image, sal_map: np.ndarray, cmap="jet", alpha=0.5):
    img_np = np.asarray(pil_img.convert("RGB")).astype(np.float32) / 255.0  # H,W,3
    cmap_fn = plt.get_cmap(cmap)
    heat = cmap_fn(sal_map)[:, :, :3]  # H,W,3
    blended = (1 - alpha) * img_np + alpha * heat
    blended = (blended * 255.0).clip(0, 255).astype(np.uint8)
    return Image.fromarray(blended)

def visualize_saliency_from_pretain(method="l2", out_fname=None):
    """
    Imports pretain_model (runs it if not already executed), reads `outputs`, `inputs`, `config`, `image`
    and produces a visualization file.
    """
    import pretain_model  # will run / has run and expose variables
    outputs = getattr(pretain_model, "outputs")
    inputs = getattr(pretain_model, "inputs")
    config = getattr(pretain_model, "config")
    # original pil image used in pretain_model
    pil_img = getattr(pretain_model, "image")

    # choose tokens (last_hidden_state) and cls_token
    tokens = outputs.last_hidden_state  # (B, L, D)
    # prefer explicit cls token if present
    L = tokens.shape[1]
    img_h = inputs['pixel_values'].shape[-2]
    img_w = inputs['pixel_values'].shape[-1]
    Hp, Wp, has_cls = _infer_patch_grid_length(L, img_h, img_w, config)
    if has_cls and tokens.shape[1] == Hp * Wp + 1:
        cls_token = tokens[:, 0, :]
    else:
        cls_token = None

    sal = compute_saliency_map(tokens, cls_token, (img_h, img_w), config, method=method)

    vis = overlay_heatmap_on_image(pil_img, sal, alpha=0.5)
    if out_fname is None:
        out_fname = f"saliency_{method}.png"
    vis.save(out_fname)
    print(f"Saved {out_fname} (method={method})")
    return out_fname

if __name__ == "__main__":
    # produce two visualizations (L2 norm and cls-dot)
    os.makedirs("saliency_vis", exist_ok=True)
    os.chdir("saliency_vis")
    try:
        visualize_saliency_from_pretain(method="l2", out_fname="saliency_l2.png")
        visualize_saliency_from_pretain(method="dot", out_fname="saliency_dot.png")
    except Exception as e:
        print("Error generating saliency:", e)
        print("Make sure pretain_model.py runs successfully and defines `outputs`, `inputs`, `config`, `image`.")