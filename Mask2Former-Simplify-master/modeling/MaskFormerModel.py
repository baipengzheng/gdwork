#!/usr/bin/env python
# -*- encoding: utf-8 -*-
import torch
from torch import nn
from addict import Dict

from .backbone.resnet import ResNet, resnet_spec
from .backbone.swin import D2SwinTransformer
from .pixel_decoder.msdeformattn import MSDeformAttnPixelDecoder
from .transformer_decoder.mask2former_transformer_decoder import MultiScaleMaskedTransformerDecoder
from exp1.models.backbone import backbone


class MaskFormerHead(nn.Module):
    def __init__(self, cfg, input_shape):        
        super().__init__()        
        self.pixel_decoder = self.pixel_decoder_init(cfg, input_shape)
        self.predictor = self.predictor_init(cfg)
    
    def pixel_decoder_init(self, cfg, input_shape):
        common_stride = cfg.MODEL.SEM_SEG_HEAD.COMMON_STRIDE
        transformer_dropout = cfg.MODEL.MASK_FORMER.DROPOUT
        transformer_nheads = cfg.MODEL.MASK_FORMER.NHEADS
        transformer_dim_feedforward = 1024
        transformer_enc_layers = cfg.MODEL.SEM_SEG_HEAD.TRANSFORMER_ENC_LAYERS
        conv_dim = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        mask_dim = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        transformer_in_features =  cfg.MODEL.SEM_SEG_HEAD.DEFORMABLE_TRANSFORMER_ENCODER_IN_FEATURES # ["res3", "res4", "res5"]

        pixel_decoder = MSDeformAttnPixelDecoder(input_shape,
                                                transformer_dropout,
                                                transformer_nheads,
                                                transformer_dim_feedforward,
                                                transformer_enc_layers,
                                                conv_dim,
                                                mask_dim,
                                                transformer_in_features,
                                                common_stride)
        return pixel_decoder

    def predictor_init(self, cfg):
        in_channels = cfg.MODEL.SEM_SEG_HEAD.CONVS_DIM
        num_classes = cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES
        hidden_dim = cfg.MODEL.MASK_FORMER.HIDDEN_DIM
        num_queries = cfg.MODEL.MASK_FORMER.NUM_OBJECT_QUERIES
        nheads = cfg.MODEL.MASK_FORMER.NHEADS
        dim_feedforward = cfg.MODEL.MASK_FORMER.DIM_FEEDFORWARD
        dec_layers = cfg.MODEL.MASK_FORMER.DEC_LAYERS - 1
        pre_norm = cfg.MODEL.MASK_FORMER.PRE_NORM
        mask_dim = cfg.MODEL.SEM_SEG_HEAD.MASK_DIM
        enforce_input_project = False
        mask_classification = True
        predictor = MultiScaleMaskedTransformerDecoder(in_channels, 
                                                        num_classes, 
                                                        mask_classification,
                                                        hidden_dim,
                                                        num_queries,
                                                        nheads,
                                                        dim_feedforward,
                                                        dec_layers,
                                                        pre_norm,
                                                        mask_dim,
                                                        enforce_input_project)
        return predictor

    def forward(self, features, mask=None):
        mask_features, transformer_encoder_features, multi_scale_features = self.pixel_decoder.forward_features(features)       
        predictions = self.predictor(multi_scale_features, mask_features, mask)        
        return predictions

class MaskFormerModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone = self.build_backbone(cfg)
        self.sem_seg_head = MaskFormerHead(cfg, self.backbone_feature_shape)

    def build_backbone(self, cfg):
        model_type = cfg.MODEL.BACKBONE.TYPE
        self.backbone = None
        if model_type == 'hot':
            # channels = [64, 128, 256, 512]
            self.backbone = backbone(config_path=cfg.MODEL.config_path,weight_path=cfg.MODEL.weight_path,is_freeze_backbone=[False])
            # self.backbone_feature_shape = dict()
            # for i, channel in enumerate(channels):
            #     self.backbone_feature_shape[f'res{i+2}'] = Dict({'channel': channel, 'stride': 2**(i+2)})
            self.backbone_feature_shape = backbone.output_shape()           

        elif model_type == 'cold':
            # 加载冻结模型
            # self.backbone_feature_shape = backbone.output_shape() 需要定义
            self.backbone = backbone(config_path=cfg.MODEL.config_path,weight_path=cfg.MODEL.weight_path,is_freeze_backbone=[True])
            self.backbone_feature_shape = backbone.output_shape() 

        else:
            raise NotImplementedError('Do not support model type!')
        return backbone
    def fuse_backbone_features(self,featuresmap: List[List[torch.Tensor]]) -> List[torch.Tensor]:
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


    def fuse_cls_tokens(self,cls_tokens: Optional[List[Optional[torch.Tensor]]]) -> Optional[torch.Tensor]:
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

    def forward(self, inputs):
        features = self.backbone(inputs)
        if features is None:
            # 判断 从 inputs 中加载 pt 
            features = self.fuse_backbone_features(inputs.get('featuresmap'))
            cls_tokens = self.fuse_cls_tokens(inputs.get('cls_token'))
            
        outputs = self.sem_seg_head(features)
        return outputs