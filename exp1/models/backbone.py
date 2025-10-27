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
                if isinstance(lvl, torch.Tensor):
                    lvl= lvl.detach().cpu()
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
                         selected_relative_idxs: Optional[List[int]] = None,
                         desired_sizes: Optional[List[tuple]] = None):
    """
    从 HuggingFace 输出中抽取最多 num_select 个多尺度特征图并返回 cls token。
    要点：
      - 优先按 desired_sizes 匹配已存在的 4D hidden_states；
      - 补齐时按空间面积从小到大选择不同层（保证不同层优先）;
      - 若无法得到不同层，则打印警告并用最后一层替代以保证返回数量；
      - 不使用 try/except，遇到不可转换的层会打印错误信息并跳过。
    返回结构：{"features": [ { "level_idx": int, "feat_map": Tensor(B,C,H,W), "Hp":int, "Wp":int } ... ],
           "cls_token": Tensor or None, "selected_idxs": [int,...] }
    """
    if not hasattr(outputs, "hidden_states"):
        print("ERROR: outputs has no hidden_states; call model with output_hidden_states=True")
        return {"features": [], "cls_token": None, "selected_idxs": []}

    if desired_sizes is None:
        desired_sizes = [(56, 56), (28, 28), (7, 7), (7, 7)]

    hidden_states = outputs.hidden_states  # tuple/list
    num_hidden = len(hidden_states)

    # helpers
    img_h = inputs['pixel_values'].shape[-2]
    img_w = inputs['pixel_values'].shape[-1]

    def infer_grid_from_L(L, patch_size=None):
        if patch_size is None:
            patch_size = getattr(config, "patch_size", 16)
        Hp = img_h // patch_size
        Wp = img_w // patch_size
        has_cls = (L == Hp * Wp + 1)
        return Hp, Wp, has_cls

    def can_map_tokens(tokens, Hp, Wp):
        # tokens shape (B, L, D)
        L = tokens.shape[1]
        needed = Hp * Wp
        return L >= needed  # allow L == needed or L == needed+1 (with cls)

    def tokens_to_map_safe(tokens, Hp, Wp, drop_cls):
        # 前置保证: 已经检查过 can_map_tokens
        # tokens: (B, L, D)
        B, L, D = tokens.shape
        if drop_cls and L == Hp * Wp + 1:
            t = tokens[:, 1: Hp * Wp + 1, :]
        else:
            t = tokens[:, : Hp * Wp, :]
        # reshape to (B, D, Hp, Wp)
        t = t.permute(0, 2, 1).contiguous().view(B, D, Hp, Wp)
        return t

    # 收集所有 4D hidden_states 的空间尺寸映射 (H,W) -> list of (idx, tensor)
    spatial_map = {}  # (H,W) -> list of (idx, tensor)
    for idx, hs in enumerate(hidden_states):
        if isinstance(hs, torch.Tensor) and hs.ndim == 4:
            H = int(hs.shape[-2])
            W = int(hs.shape[-1])
            spatial_map.setdefault((H, W), []).append((idx, hs))

    # 可用的 4D 层索引集合（按出现顺序）
    available_4d_idxs = []
    for (H, W), lst in spatial_map.items():
        for (idx, _) in lst:
            if idx not in available_4d_idxs:
                available_4d_idxs.append(idx)

    # 1) 优先按 desired_sizes 选择（保持顺序），确保索引唯一
    selected_idxs: List[int] = []
    for size in desired_sizes:
        if len(selected_idxs) >= num_select:
            break
        if size in spatial_map:
            for idx, _ in spatial_map[size]:
                if idx not in selected_idxs:
                    selected_idxs.append(idx)
                    break

    # 2) 若不足，从剩余可用 4D 层按面积升序补齐（保证不同层）
    if len(selected_idxs) < num_select:
        remaining = []
        for (H, W), lst in spatial_map.items():
            area = H * W
            for idx, _ in lst:
                if idx not in selected_idxs:
                    remaining.append(((H, W), idx, area))
        remaining_sorted = sorted(remaining, key=lambda x: x[2])  # 按 area
        for (H, W), idx, _ in remaining_sorted:
            if len(selected_idxs) >= num_select:
                break
            if idx not in selected_idxs:
                selected_idxs.append(idx)

    # 3) 若仍不足，尝试从 token 层中推断可映射层（按从后向前优先）
    if len(selected_idxs) < num_select:
        # 生成 candidate token indices (exclude already chosen)
        token_candidates = [i for i in range(num_hidden) if i not in selected_idxs]
        # prefer later layers (closer to output)
        token_candidates = sorted(token_candidates, reverse=True)
        for idx in token_candidates:
            if len(selected_idxs) >= num_select:
                break
            hs = hidden_states[idx]
            if isinstance(hs, torch.Tensor) and hs.ndim == 3:
                L = hs.shape[1]
                Hp, Wp, has_cls = infer_grid_from_L(L)
                if can_map_tokens(hs, Hp, Wp):
                    selected_idxs.append(idx)

    # 4) 最终回退：仍不足时，用最后一层填充并打印警告（保证返回数量）
    if len(selected_idxs) < num_select:
        last_idx = num_hidden - 1
        print(f"WARNING: only found {len(selected_idxs)} distinct selectable layers, "
              f"padding with last layer idx {last_idx} to reach {num_select}")
        while len(selected_idxs) < num_select:
            selected_idxs.append(last_idx)

    # 确保所选索引数量为 num_select
    selected_idxs = selected_idxs[:num_select]

    # 构建 features 列表：每项为 dict 保持统一格式
    features: List[Dict[str, Any]] = []
    for idx in selected_idxs:
        hs = hidden_states[idx]
        if isinstance(hs, torch.Tensor) and hs.ndim == 4:
            H = int(hs.shape[-2])
            W = int(hs.shape[-1])
            feat_map = hs  # (B, C, H, W)
            features.append(feat_map)
            continue

        # 非 4D token 序列，尝试推断该层的 grid 并检查可映射性
        if isinstance(hs, torch.Tensor) and hs.ndim == 3:
            L = hs.shape[1]
            Hp, Wp, has_cls = infer_grid_from_L(L)
            if not can_map_tokens(hs, Hp, Wp):
                print(f"ERROR: cannot map tokens -> spatial for layer idx={idx}, L={L}, needed={Hp*Wp}. Skipping layer.")
                continue
            # safe mapping
            feat_map = tokens_to_map_safe(hs, Hp, Wp, drop_cls=has_cls)
            features.append(feat_map)
            continue

        # 其他类型跳过并打印信息
        print(f"ERROR: hidden_states[{idx}] has unsupported type/ndim: {type(hs)} ndim={getattr(hs,'ndim',None)}")

    # 如果最终得到的 features 少于 num_select，使用最后一层的 4D 映射作为替代并 warning
    if len(features) < num_select:
        last_idx = num_hidden - 1
        last_hs = hidden_states[last_idx]
        if isinstance(last_hs, torch.Tensor) and last_hs.ndim == 4:
            H = int(last_hs.shape[-2])
            W = int(last_hs.shape[-1])
            print(f"WARNING: features collected {len(features)} < {num_select}, appending last 4D layer idx {last_idx}")
            while len(features) < num_select:
                features.append(last_hs)
        elif isinstance(last_hs, torch.Tensor) and last_hs.ndim == 3:
            L = last_hs.shape[1]
            Hp, Wp, has_cls = infer_grid_from_L(L)
            if can_map_tokens(last_hs, Hp, Wp):
                last_map = tokens_to_map_safe(last_hs, Hp, Wp, drop_cls=has_cls)
                print(f"WARNING: features collected {len(features)} < {num_select}, appending last token layer idx {last_idx} mapped to {Hp}x{Wp}")
                while len(features) < num_select:
                    features.append( last_map)
            else:
                print(f"ERROR: cannot use last layer idx {last_idx} to pad features (L={L}, needed={Hp*Wp}). Returning collected features.")
        else:
            print(f"ERROR: last hidden state idx {last_idx} unsupported, returning collected features.")

    # 按空间面积从小到大排序 features
    features = sorted(features, key=lambda x: int(x.shape[-2]) * int(x.shape[-1]))

    # cls token 提取（如果可用且合理）
    cls_token = None
    if hasattr(outputs, "last_hidden_state"):
        last_hs = outputs.last_hidden_state
        L_last = last_hs.shape[1]
        # 如果 last_hidden_state 长度与任一 feature 对应的 Hp*Wp+1 匹配，则认为包含 cls token
        for f in features:
            if L_last == f.shape[-2] * f.shape[-1] + 1:
                cls_token = last_hs[:, 0, :].detach()
                break
        if cls_token is None:
            print("INFO: last_hidden_state does not appear to contain cls token for inferred grids; cls_token set to None")

    # sel_idxs_final = [int(f["level_idx"]) for f in features][:num_select]
    # print(f"INFO: selected feature levels: {sel_idxs_final}")
    for fm in features:
        
        print(f"  Selected feature , shape: {tuple(fm.shape) if isinstance(fm, torch.Tensor) else type(fm)}")

    return {"features": features[:num_select], "cls_token": cls_token}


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
