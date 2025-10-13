import os
from typing import List, Optional, Dict, Any
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

# 在该函数中预先调用处理过程为每个数据生成其对应的特征图
class TwoStagePrecompute:
    """
    用于预先计算数据集上每个样本的 backbone 特征（每个 backbone 最多 4 个尺度）。
    使用方法（示例）：
        pre = TwoStagePrecompute(backbone_model, dataset, device='cuda')
        pre.run_and_store(save_to_disk=False)
        feats = pre.get_features_for_neck([uid1, uid2])  # 返回每个 backbone 的 4 个尺度，按 batch 堆叠
    """
    def __init__(self,
                 backbone_model: torch.nn.Module,
                 dataset,
                 batch_size: int = 1,
                 num_workers: int = 2,
                 device: Optional[str] = None,
                 save_dir_per_backbone: Optional[List[str]] = None):
        self.backbone = backbone_model
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.device = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        self.save_dir_per_backbone = save_dir_per_backbone
        # allocate storage for each sample by dataset index (uid)
        self.samples_features: List[Optional[Dict[str, Any]]] = [None] * len(self.dataset)
        # 如果需要磁盘保存，创建目录
        if save_dir_per_backbone:
            for d in save_dir_per_backbone:
                os.makedirs(d, exist_ok=True)

    def _normalize_processed_inputs(self, proc_dict):
        """
        处理 processor 返回的 dict，去掉样本内 batch 维 (1,C,H,W) 导致的 (B,1,C,H,W)
        """
        if proc_dict is None:
            return None
        new = {}
        for k, v in proc_dict.items():
            if isinstance(v, torch.Tensor):
                # (B,1,C,H,W) -> (B,C,H,W)
                if v.ndim == 5 and v.shape[1] == 1:
                    new[k] = v.squeeze(1)
                else:
                    new[k] = v
            else:
                new[k] = v
        return new

    def run_and_store(self, save_to_disk: bool = False, progress: bool = True):
        """
        遍历 dataset，逐样本用 backbone 前向并提取特征，存入 self.samples_features。
        save_to_disk: 若为 True，会把每个样本每个 backbone 的 feature dict 保存为 .pt 文件（按 save_dir_per_backbone）
        """
        dataloader = DataLoader(self.dataset,
                                batch_size=self.batch_size,
                                shuffle=False,
                                num_workers=self.num_workers,
                                pin_memory=False,
                                drop_last=False)

        self.backbone.eval()
        it = tqdm(enumerate(dataloader), total=len(dataloader)) if progress else enumerate(dataloader)

        with torch.no_grad():
            for batch_idx, batch in it:
                # 支持 dataset 返回 processed_inputs 或 image tensor
                processed = batch.get('processed_inputs', None)
                inputs = None
                if processed is not None:
                    inputs = self._normalize_processed_inputs(processed)
                else:
                    # fallback: dataset 可能直接返回 image tensor (已被 DataLoader 堆叠为 batch)
                    img = batch.get('image', None)
                    if img is None:
                        print(f"Warning: batch {batch_idx} has no inputs, skipping")
                        continue
                    # dataset 的 image 可能已是 tensor (B,C,H,W)
                    if isinstance(img, torch.Tensor):
                        inputs = {'pixel_values': img}
                    else:
                        # 非 tensor（PIL 等），尝试调用 dataset.processor（如果存在）
                        proc = getattr(self.dataset, "processor", None)
                        if proc is None:
                            raise RuntimeError("No processor available to convert PIL image to tensor")
                        single = proc(images=img, return_tensors="pt")
                        inputs = self._normalize_processed_inputs(single)

                # 确保输入 tensor 在正确设备
                inputs = {k: (v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                          for k, v in inputs.items()}

                # 前向得到每个 backbone 的 feats_dict 列表
                feats_all_backbones = self.backbone(inputs)  # list of feats_dict (backbone.forward 已做 detach().cpu())

                # batch 维度处理：本代码期望 batch_size==1 时逐样本存储；若 batch_size>1，请按索引处理
                batch_size = None
                # 尝试推断 batch_size
                for v in inputs.values():
                    if isinstance(v, torch.Tensor):
                        batch_size = v.shape[0]
                        break
                if batch_size is None:
                    batch_size = 1

                for b_idx in range(batch_size):
                    # 获取 uid 对应项（dataset 里应该有 uid 信息）
                    uid_val = None
                    u = batch.get('uid', None)
                    if u is None:
                        # 没有 uid，从索引推断（按顺序）
                        uid_val = batch_idx * self.batch_size + b_idx
                    else:
                        if isinstance(u, torch.Tensor):
                            try:
                                uid_val = int(u[b_idx].item())
                            except Exception:
                                uid_val = int(u.item())
                        elif isinstance(u, (list, tuple)):
                            uid_val = int(u[b_idx])
                        else:
                            uid_val = int(u)

                    # 基本元信息
                    image_path = None
                    ip = batch.get('image_path', None)
                    if ip is not None:
                        if isinstance(ip, (list, tuple)):
                            image_path = ip[b_idx]
                        elif isinstance(ip, torch.Tensor):
                            try:
                                image_path = ip[b_idx]
                            except Exception:
                                image_path = ip
                        else:
                            image_path = ip

                    task_type = None
                    tt = batch.get('task_type', None)
                    if tt is not None:
                        if isinstance(tt, (list, tuple)):
                            task_type = tt[b_idx]
                        elif isinstance(tt, torch.Tensor):
                            try:
                                task_type = int(tt[b_idx].item())
                            except Exception:
                                task_type = int(tt.item())
                        else:
                            task_type = tt

                    # 查找可能存在的 label（dataset.index_list 里 detection 项含 label）
                    label = None
                    try:
                        idx_entry = self.dataset.index_list[uid_val]
                        label = idx_entry.get('label', None)
                    except Exception:
                        label = None

                    # 构造 per-backbone 保存结构
                    per_backbone_features = []
                    per_backbone_cls = []

                    for backbone_idx, feats_dict in enumerate(feats_all_backbones):
                        # feats_dict['features'] 是 list of { 'level_idx','feat_map'(B,C,H,W),'Hp','Wp' }
                        level_maps = []
                        for lvl in feats_dict.get('features', []):
                            fmap = lvl.get('feat_map')
                            if isinstance(fmap, torch.Tensor):
                                # 取出当前样本的切片并转为 CPU (backbone.forward 已 detach.cpu 但以防)
                                # fmap shape (B,C,H,W)
                                try:
                                    sample_map = fmap[b_idx].detach().cpu().clone()
                                except Exception:
                                    # 如果 fmap 已无 batch dim (C,H,W)，直接使用
                                    sample_map = fmap.detach().cpu().clone()
                                level_maps.append(sample_map)
                        # 确保每个 backbone 返回 4 个尺度：不足时使用最后一个尺度重复补齐
                        if len(level_maps) == 0:
                            level_maps = [None] * 4
                        elif len(level_maps) < 4:
                            last = level_maps[-1]
                            while len(level_maps) < 4:
                                level_maps.append(last)
                        else:
                            level_maps = level_maps[:4]
                        per_backbone_features.append(level_maps)

                        # cls token 处理
                        cls_token = feats_dict.get('cls_token', None)
                        if isinstance(cls_token, torch.Tensor):
                            try:
                                ct = cls_token[b_idx].detach().cpu().clone()
                            except Exception:
                                ct = cls_token.detach().cpu().clone()
                            per_backbone_cls.append(ct)
                        else:
                            per_backbone_cls.append(None)

                    # 存入全局索引
                    sample_record = {
                        'uid': uid_val,
                        'image_path': image_path,
                        'task_type': task_type,
                        'label': label,
                        'backbone_features': per_backbone_features,  # list per backbone -> list of 4 tensors (C,H,W) 或 None
                        'backbone_cls': per_backbone_cls
                    }
                    self.samples_features[uid_val] = sample_record

                    # 可选：保存到磁盘
                    if save_to_disk and self.save_dir_per_backbone:
                        for bi, feat_list in enumerate(per_backbone_features):
                            save_dir = self.save_dir_per_backbone[min(bi, len(self.save_dir_per_backbone)-1)]
                            base = os.path.splitext(os.path.basename(image_path))[0] if image_path else f"uid_{uid_val}"
                            task_s = f"task{task_type}" if task_type is not None else "task_unknown"
                            out_path = os.path.join(save_dir, f"{base}_{task_s}_backbone{bi}.pt")
                            torch.save({
                                'uid': uid_val,
                                'image_path': image_path,
                                'task_type': task_type,
                                'label': label,
                                'features': feat_list,
                                'cls': per_backbone_cls[bi]
                            }, out_path)

    def get_features_for_neck(self, uids: List[int]):
        """
        给定若干 uid，返回结构化的特征，方便送入 neck。
        返回:
          list_per_backbone:  for each backbone -> list of 4 tensors each shape (B, C, H, W)
          meta: list of sample metas 对应 uids
        """
        batch_size = len(uids)
        n_backbones = 0
        # 首先确保所有 uid 都有预计算结果
        recs = []
        for uid in uids:
            rec = self.samples_features[uid]
            if rec is None:
                raise RuntimeError(f"Features for uid {uid} not computed. Run run_and_store first.")
            recs.append(rec)
            n_backbones = max(n_backbones, len(rec['backbone_features']))

        # 为每个 backbone, 每个尺度堆叠 batch
        per_backbone_outputs = []
        for bi in range(n_backbones):
            # per_scale_lists: 4 lists each append tensors for samples
            per_scale = [ [] for _ in range(4) ]
            for rec in recs:
                feats = rec['backbone_features']
                # feats may be shorter; safe access
                if bi < len(feats):
                    feat_list = feats[bi]
                else:
                    feat_list = [None]*4
                for lvl_idx in range(4):
                    t = feat_list[lvl_idx]
                    if t is None:
                        # 如果缺失，用 zeros 填充 (batch element 必须有同样 shape) -> 使用 previous non-none shape 或 raise
                        # 这里尝试寻找同尺度的第一个非 None 用作 shape 参考
                        ref_shape = None
                        for rec2 in recs:
                            candidate = (rec2['backbone_features'][min(bi, len(rec2['backbone_features'])-1)][lvl_idx]
                                         if min(bi, len(rec2['backbone_features'])-1) < len(rec2['backbone_features']) else None)
                            if candidate is not None:
                                ref_shape = candidate.shape
                                break
                        if ref_shape is None:
                            raise RuntimeError("Cannot infer shape for missing feature level")
                        t = torch.zeros(ref_shape, dtype=torch.float32)
                    per_scale[lvl_idx].append(t)
            # stack each scale across batch dim -> (B,C,H,W)
            per_scale_stacked = [ torch.stack(lst, dim=0) for lst in per_scale ]
            per_backbone_outputs.append(per_scale_stacked)
        # meta list
        metas = [{'uid': r['uid'], 'image_path': r['image_path'], 'task_type': r['task_type'], 'label': r['label']} for r in recs]
        return per_backbone_outputs, metas