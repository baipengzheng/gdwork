import torch
from transformers import AutoConfig, AutoImageProcessor, AutoModel
from transformers.image_utils import load_image
import os
from collections import OrderedDict
import math
import torch.nn as nn

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

# 检查设备
device = "cpu"
print("Using device:", device)

# 1. 下载配置和处理器
# config = AutoConfig.from_pretrained("facebook/dinov3-convnext-small-pretrain-lvd1689m")
# config.save_pretrained("./weights/7B/")
#
# processor = AutoImageProcessor.from_pretrained("facebook/dinov3-convnext-small-pretrain-lvd1689m")
# processor.save_pretrained("./weights/7B/")

config = AutoConfig.from_pretrained("./weights/7B/")
processor = AutoImageProcessor.from_pretrained("./weights/7B/")

# 2. 加载模型架构
model = AutoModel.from_config(config)

# 3. 加载本地权重（自动处理设备）
state_dict = torch.load(
    "./weights/7B/dinov3_vit7b.pth",
    map_location=device
)


# 键名转换（根据实际权重调整）
new_state_dict = OrderedDict()
for key, value in state_dict.items():
    if key.startswith("backbone."):
        new_key = key.replace("backbone.", "")
        new_state_dict[new_key] = value
    else:
        new_state_dict[key] = value

model.load_state_dict(new_state_dict, strict=False)
model = model.to(device)  # 将模型移动到当前设备

# 4. 推理测试
url = "http://images.cocodataset.org/val2017/000000039769.jpg"
image = load_image(url)
inputs = processor(images=image, return_tensors="pt").to(device)

# Ensure the model returns hidden states (per-layer tokens)
# This also allows extracting cls token and multiple hidden layers for FPN input
model.config.output_hidden_states = True

# request hidden states explicitly
outputs = model(**inputs, output_hidden_states=True, return_dict=True)
print(model)
print("last_hidden_state shape:", outputs.last_hidden_state.shape)
print("num hidden states (including embedding layer):", len(outputs.hidden_states))

# ---------------------------
# 从 hidden_states 构建可送入 FPN 的特征图，并提取 cls token
# ---------------------------
# 说明：此处做鲁棒处理以兼容不同 backbone（ViT/Hybrid/Conv-like）
# - 若模型含 cls token，通常 token length = 1 + Hp*Wp
# - 通过 config.patch_size 优先计算 Hp,Wp；否则尝试基于 token 数推断平方网格

B, L, D = outputs.last_hidden_state.shape
# image spatial size from processor inputs
img_h = inputs['pixel_values'].shape[-2]
img_w = inputs['pixel_values'].shape[-1]
patch_size = getattr(config, "patch_size", None)

if patch_size is not None:
    Hp = img_h // patch_size
    Wp = img_w // patch_size
    has_cls = (L == Hp * Wp + 1)
else:
    # try infer assuming square patch grid (common for ViT-like)
    if int(math.sqrt(L - 1)) ** 2 == (L - 1):
        Hp = Wp = int(math.sqrt(L - 1))
        has_cls = True
    elif int(math.sqrt(L)) ** 2 == L:
        Hp = Wp = int(math.sqrt(L))
        has_cls = False
    else:
        # fallback: assume single spatial dimension (treat as 1D tokens)
        Hp = int(math.sqrt(max(1, L)))  # best-effort
        Wp = Hp
        has_cls = (L == Hp * Wp + 1)

# helper: convert token tensor (B, L, D) -> (B, D, Hp, Wp)
def tokens_to_map(tokens: torch.Tensor, drop_cls: bool):
    # tokens: (B, L, D)
    if drop_cls:
        if tokens.shape[1] == Hp * Wp + 1:
            tokens = tokens[:, 1:, :]
        else:
            # try to slice last Hp*Wp tokens if mismatch
            tokens = tokens[:, :Hp * Wp, :]
    # reshape
    return tokens.permute(0, 2, 1).contiguous().view(B, D, Hp, Wp)

# select a few hidden layers to provide multi-scale features to FPN
# choose from the tail: last layer, mid-late, and mid (if available)
num_hidden = len(outputs.hidden_states)
# prefer indices: [-1, -3, -6] (clamp to valid)
candidate_idxs = [num_hidden - 1, max(0, num_hidden - 3), max(0, num_hidden - 6)]
# unique and preserve order
selected_idxs = []
for idx in candidate_idxs:
    if idx not in selected_idxs:
        selected_idxs.append(idx)

# projection convs to desired fpn channels
fpn_channels = 256
proj_convs = nn.ModuleList([nn.Conv2d(D, fpn_channels, kernel_size=1) for _ in selected_idxs]).to(device)

features_for_fpn = []
for i, idx in enumerate(selected_idxs):
    hs = outputs.hidden_states[idx]  # (B, L, D)
    feat_map = tokens_to_map(hs, drop_cls=has_cls)  # (B, D, Hp, Wp)
    proj = proj_convs[i]
    feat_proj = proj(feat_map)  # (B, fpn_channels, Hp, Wp)
    features_for_fpn.append(feat_proj)

# cls token extraction
if has_cls and outputs.last_hidden_state.shape[1] == Hp * Wp + 1:
    cls_token = outputs.last_hidden_state[:, 0, :]  # (B, D)
else:
    # fallback: global average of tokens
    cls_token = outputs.last_hidden_state.mean(dim=1)  # (B, D)

# print results
print("Inferred Hp,Wp:", Hp, Wp, "has_cls:", has_cls)
for i, f in enumerate(features_for_fpn):
    print(f"feature[{selected_idxs[i]}] -> shape:", f.shape)
print("cls_token shape:", cls_token.shape)

# 说明（简短）
# - features_for_fpn: list of tensors (B, fpn_channels, Hp, Wp) 可直接作为 FPN 的多尺度输入（如需不同空间分辨率，可再下/上采样）
# - cls_token: 全局图像向量，可用于 FiLM 调制 prototypes、生成 global bias、或作为 head 的条件输入
