import math
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from transformers import AutoConfig, AutoImageProcessor, AutoModel
import os
from PIL import Image
import numpy as np


class backbone(nn.Module):
    def __init__(self, config_path, weight_path, is_freeze_backbone=None, is_save_embedding=None, device="cuda"):
        super(backbone, self).__init__()
        # 传入的config_path为一个list
        # weight_path也为一个list
        # 是否采用多主干融合
        # 是否冻结主干
        # 是否保存主干得到的embeddings 传入了地址则保存embeddings 否则不保存
        """ backbone 加载 """
        if len(config_path) != len(weight_path):
            raise ValueError("config_path and weight_path must have the same length")
        self.config_path = config_path
        self.weight_path = weight_path
        self.device = device
        self.backbone_feature_shape = self.output_shape()
        self.config_list = []
        self.weight_list = nn.ModuleList()  # 使用 ModuleList 注册模型
        for config, weight in zip(config_path, weight_path):
            print('config', config)
            print('weight', weight)
            cfg = AutoConfig.from_pretrained(config)
            processor = AutoImageProcessor.from_pretrained(config)
            self.config_list.append({"config": cfg, "processor": processor})
            # 2. 加载模型架构
            model = AutoModel.from_config(cfg)
            # 3. 加载本地权重（先加载到CPU以优化显存）
            state_dict = torch.load(weight, map_location='cpu')
            # 键名转换（根据实际权重调整）
            # new_state_dict = OrderedDict()
            # for key, value in state_dict.items():
            #     if key.startswith("backbone."):
            #         new_key = key.replace("backbone.", "")
            #         new_state_dict[new_key] = value
            #     else:
            #         new_state_dict[key] = value
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device)  # 一次性移动到目标设备
            self.weight_list.append(model)
            print("load backbone", model)
        # 保存 freeze 标志为实例属性（True 表示冻结该 backbone）
        if is_freeze_backbone is None:
            self.freeze_flags = [True] * len(self.weight_list)
        else:
            if len(is_freeze_backbone) != len(self.weight_list):
                raise ValueError("is_freeze_backbone must have the same length as weight_list")
            self.freeze_flags = list(is_freeze_backbone)
        # 根据 freeze_flags 实际设置参数 requires_grad / eval，优化显存使用
        with torch.no_grad():
            for model, freeze in zip(self.weight_list, self.freeze_flags):
                if freeze:
                    model.eval()
                    for p in model.parameters():
                        p.requires_grad = False
        # 保存 is_save_embedding / save_dir 信息（不要用可变默认参数）
        self.is_save_embedding = is_save_embedding
        if isinstance(is_save_embedding, str) and len(is_save_embedding) > 0:
            self.save_dir = is_save_embedding
            os.makedirs(self.save_dir, exist_ok=True)
        else:
            self.save_dir = None
    def output_shape(self):
        patch_size = 16
        desired_sizes = [(56, 56), (28, 28), (14, 14), (7, 7)]
        stride_sequence = [4, 8, 16, 32]

        hidden_size = 0
        if self.config_list:
            hidden_size = getattr(self.config_list[0]["config"], "hidden_size", 0)

        backbone_feature_shape: Dict[str, Dict[str, Any]] = {}
        for idx, spatial_size in enumerate(desired_sizes):
            stride = stride_sequence[idx] if idx < len(stride_sequence) else stride_sequence[-1]
            level_name = f"stage{idx + 1}"
            backbone_feature_shape[level_name] = {
                "channels": hidden_size,
                "stride": stride,
                "patch_size": patch_size,
                "spatial_size": spatial_size,
            }
        return backbone_feature_shape
    
    def forward(self, inputs):
        """
        inputs: 可以是 processor 返回的 dict（含 pixel_values）或直接的 image tensor (B,C,H,W)
        返回: list 每个 backbone 的 feats_dict（其中 feat tensors 已被 detach().cpu() 以减小 GPU 占用）
        """
        print('inputs', inputs['pixel_values'].shape)
        all_feats = []  # 存储所有主干的特征
        # 把所有 tensor 移到 self.device（non_blocking 当 DataLoader pin_memory=True 时有用）
        inputs = {k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in
                  inputs.items()}

        for model, config_processor, freeze in zip(self.weight_list, self.config_list, self.freeze_flags):
            config = config_processor["config"]
            model.config.output_hidden_states = True

            # 若该 backbone 冻结则在 no_grad 下执行以节省内存
            if freeze:
                with torch.no_grad():
                    output = model(**inputs, output_hidden_states=True, return_dict=True)
            else:
                output = model(**inputs, output_hidden_states=True, return_dict=True)

            feats_dict = extract_vit_features(output, inputs, config, num_select=4,
                                              selected_relative_idxs=[-1, -3, -6, -9])

            # 立即把大张量移到 CPU，减少 GPU 峰值占用
            for lvl in feats_dict.get("features", []):
                if isinstance(lvl.get("feat_map"), torch.Tensor):
                    lvl["feat_map"] = lvl["feat_map"].detach().cpu()
            if feats_dict.get("cls_token") is not None and isinstance(feats_dict["cls_token"], torch.Tensor):
                feats_dict["cls_token"] = feats_dict["cls_token"].detach().cpu()

            all_feats.append(feats_dict)

            # 释放不再需要的 GPU 变量，降低峰值显存（若使用 CPU-only 则此调用无害）
            try:
                del output
                torch.cuda.empty_cache()
            except Exception:
                pass

        return all_feats  # 返回所有主干的特征列表


def extract_vit_features(outputs, inputs, config, num_select: int = 4,
                         selected_relative_idxs: Optional[List[int]] = None):
    """
    从 HuggingFace model output 中抽取多层特征图与 cls_token。
    Args:
      outputs: model(..., output_hidden_states=True, return_dict=True) 的返回对象
      inputs: processor 返回的 inputs dict（用于读取输入图像大小）
      config: 模型 config（用于读取 patch_size）
      num_select: 最多抽取多少个层（从尾部选择）
      selected_relative_idxs: 可自定义层的相对索引列表（例如 [-1, -3, -6, -9]）
    Returns:
      dict {
        "features": [ { "level_idx": int, "feat_map": Tensor(B, D, Hp, Wp), "Hp":int, "Wp":int }, ... ],
        "cls_token": Tensor(B, D) or None,
        "selected_idxs": list_of_indices
      }
    Notes:
      - 若 outputs.hidden_states 不存在会抛错
      - 兼容包含 cls token 或不含 cls token 的 ViT 输出
    """
    if not hasattr(outputs, "hidden_states"):
        raise RuntimeError("outputs must contain hidden_states; call model with output_hidden_states=True")

    hidden_states = outputs.hidden_states  # tuple/list of (B, L, D)
    num_hidden = len(hidden_states)
    # 默认相对索引：从尾部挑 num_select 个层（靠近尾部的稀疏选择）
    if selected_relative_idxs is None:
        # 为设置则默认隔着选取
        rel = [-1, -3, -5, -7]
        selected_relative_idxs = rel[:num_select]
    # normalize relative indexes to positive indices
    sel_idxs = []
    for ridx in selected_relative_idxs:
        idx = num_hidden + ridx
        sel_idxs.append(idx)
    # image size 有点奇怪
    img_h = inputs['pixel_values'].shape[-2]
    img_w = inputs['pixel_values'].shape[-1]

    # helper to infer Hp,Wp and whether it has cls token from a given token tensor length L
    def infer_grid(L):
        patch_size = getattr(config, "patch_size", None)
        if patch_size is None:
            patch_size = 16
        if patch_size is not None:
            Hp = img_h // patch_size
            Wp = img_w // patch_size
            has_cls = (L == Hp * Wp + 1)
            return Hp, Wp, has_cls

    def tokens_to_map(tokens: torch.Tensor, Hp: int, Wp: int, drop_cls: bool):
        # tokens: (B, L, D)
        if drop_cls:
            if tokens.shape[1] == Hp * Wp + 1:
                tokens = tokens[:, 1:, :]
            else:
                tokens = tokens[:, :Hp * Wp, :]
        B, L, D = tokens.shape
        return tokens.permute(0, 2, 1).contiguous().view(B, D, Hp, Wp)

    features = []
    # use last_hidden_state to infer grid (best-effort)
    print('shape', outputs.last_hidden_state.shape)

    L = outputs.last_hidden_state.shape[1]
    Hp, Wp, has_cls = infer_grid(L)

    for idx in sel_idxs:
        hs = hidden_states[idx]  # (B, L, D)
        print('idx', idx)
        print('hs_shape', hs.shape)
        if hs.ndim == 4:
            features.append({"level_idx": idx, "feat_map": hs, "Hp": hs.shape[-2], "Wp": hs.shape[-1]})
            continue
        try:
            feat_map = tokens_to_map(hs, Hp, Wp, drop_cls=has_cls)
        except Exception:
            # fallback: try to infer per-layer
            L_i = hs.shape[1]
            Hp_i, Wp_i, has_cls_i = infer_grid(L_i)
            feat_map = tokens_to_map(hs, Hp_i, Wp_i, drop_cls=has_cls_i)
            # override Hp/Wp for reporting
            features.append({"level_idx": idx, "feat_map": feat_map, "Hp": Hp_i, "Wp": Wp_i})
            continue
        features.append({"level_idx": idx, "feat_map": feat_map, "Hp": Hp, "Wp": Wp})

    # cls token extraction (prefer last_hidden_state cls)
    print('outputs.last_hidden_state.shape[1]', outputs.last_hidden_state.shape[1])
    print('has_cls', has_cls)
    if outputs.last_hidden_state.shape[1] == Hp * Wp + 1:
        cls_token = outputs.last_hidden_state[:, 0, :].detach()
        print('cls_token', cls_token)
    else:
        cls_token = None

    # collect 4D hidden_states and map spatial size -> last index having that size
    spatial_map = {}  # (H,W) -> (idx, tensor)
    seq_map = []  # fallback list of (idx, tensor) for sequence tokens

    for idx, hs in enumerate(hidden_states):
        if isinstance(hs, torch.Tensor) and hs.ndim == 4:
            H = hs.shape[-2]
            W = hs.shape[-1]
            # keep the last occurrence for each (H,W)
            spatial_map[(H, W)] = (idx, hs)
        else:
            seq_map.append((idx, hs))

    # prefer explicitly the canonical pyramid sizes if present, otherwise take available unique sizes
    desired_sizes = [(56, 56), (28, 28), (14, 14), (7, 7)]
    selected = []
    for size in desired_sizes:
        if size in spatial_map:
            selected.append(spatial_map[size][0])

    # if not enough, supplement with remaining unique sizes sorted by H desc
    if len(selected) < num_select:
        remaining = [v for k, v in sorted(spatial_map.items(), key=lambda x: -x[0][0])]  # sort by H desc
        for idx, _ in remaining:
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= num_select:
                break

    # as a final fallback, use last hidden layers (original relative idx behavior)
    if len(selected) < num_select:
        num_hidden = len(hidden_states)
        rel = selected_relative_idxs if selected_relative_idxs is not None else [-1, -3, -5, -7]
        for ridx in rel:
            idx = num_hidden + ridx
            if idx not in selected:
                selected.append(idx)
            if len(selected) >= num_select:
                break

    sel_idxs = selected[:num_select]

    return {"features": features, "cls_token": cls_token, "selected_idxs": sel_idxs}


if __name__ == "__main__":
    # 设置设备
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # 配置路径 - 这里使用示例模型，实际使用时替换为您的本地路径
    model_name = "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
    config_path = ["../weights/"]  # 列表形式，支持多主干
    weight_path = ["../weights/dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth"]  # 列表形式，与config_path对应
    # exp1\weights\dinov3_convnext_tiny_pretrain_lvd1689m-21b726bb.pth

    # 确保权重目录存在
    os.makedirs(config_path[0], exist_ok=True)

    # 下载配置和处理器（如果不存在）
    if not os.path.exists(os.path.join(config_path[0], "config.json")):
        print("Downloading config and processor...")
        # config = AutoConfig.from_pretrained(model_name)
        # config.save_pretrained(config_path[0])
        # processor = AutoImageProcessor.from_pretrained(model_name)
        # processor.save_pretrained(config_path[0])

    # 创建测试图像（随机噪声图像，模拟真实图像输入）
    print("Creating test image...")
    test_image = Image.fromarray(np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8))

    # 初始化backbone - 单主干测试（仅测试冻结結情况）
    print("===== 开始初始化主干网络 =====")
    # 明确使用冻结模式
    backbone_model = backbone(
        config_path=config_path,
        weight_path=weight_path,
        is_freeze_backbone=[True],  # 冻结第一个主干
        device=device
    )
    print("主干网络初始化完成")
    print(f"主干网络数量: {len(backbone_model.weight_list)}")
    print(f"冻结状态: {backbone_model.freeze_flags}")

    # 检查参数冻结状态
    print("\n===== 检查参数冻结状态 =====")
    param_check_count = 0
    for param in backbone_model.weight_list[0].parameters():
        print(f"参数requires_grad: {param.requires_grad} (预期: False)")
        param_check_count += 1
        if param_check_count >= 5:  # 只检查前5个参数
            break

    # 预处理图像
    print("\n===== 开始图像预处理 =====")
    processor = AutoImageProcessor.from_pretrained(config_path[0])
    print(f"处理器类型: {type(processor)}")
    inputs = processor(images=test_image, return_tensors="pt").to(device)
    print(f"预处理后输入: {inputs.keys()}")
    print(f"图像张量形状: {inputs['pixel_values'].shape}")

    # 测试前向传播（冻结模式）
    print("\n===== 开始前向传播测试 =====")
    # 设置模型为评估模式（冻结时应使用eval模式）
    backbone_model.eval()
    print(f"模型模式: {'训练' if backbone_model.training else '评估'} (预期: 评估)")

    # 冻结模式下不应计算梯度
    with torch.no_grad():
        print("开始特征提取...")
        features = backbone_model(inputs)
        print(f"特征提取完成，返回特征数量: {len(features)}")

    # 详细打印特征结构
    print("\n===== 特征结构详细信息 =====")
    for i, feat_dict in enumerate(features):
        print(f"\n主干网络 {i + 1} 特征:")
        print(f"  特征图数量: {len(feat_dict['features'])}")
        print(f"  选中的层索引: {feat_dict['selected_idxs']}")
        print(f"  是否包含cls token: {feat_dict['cls_token'] is not None}")

        if feat_dict['cls_token'] is not None:
            print(f"  cls token形状: {feat_dict['cls_token'].shape}")

        # 打印每个特征图的详细信息
        for j, feat in enumerate(feat_dict['features']):
            print(f"\n  特征图 {j + 1}:")
            print(f"    层索引: {feat['level_idx']}")
            print(f"    特征图形状: {feat['feat_map'].shape}")
            print(f"    空间维度: Hp={feat['Hp']}, Wp={feat['Wp']}")
            print(f"    数据类型: {feat['feat_map'].dtype}")
            print(f"    设备位置: {feat['feat_map'].device}")

    # 验证梯度状态（冻结模式下不应有梯度）
    print("\n===== 梯度状态验证 =====")
    # 尝试计算损失并反向传播（理论上不应产生梯度）
    sample_feat = features[0]['features'][0]['feat_map']
    loss = sample_feat.mean()
    print(f"损失值: {loss.item()}")

    try:
        loss.backward()
        print("反向传播执行完成")
    except Exception as e:
        print(f"反向传播过程中出现异常: {str(e)}")

    # 检查是否有梯度（冻结模式下应无梯度）
    print("\n参数梯度检查:")
    has_grad = False
    param_check_count = 0
    for param in backbone_model.weight_list[0].parameters():
        if param.grad is not None:
            has_grad = True
        print(f"参数梯度存在: {param.grad is not None} (预期: False)")
        param_check_count += 1
        if param_check_count >= 5:  # 只检查前5个参数
            break

    print("\n===== 所有测试完成 =====")
