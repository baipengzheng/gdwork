import os
import json
import csv
from typing import Callable, List, Optional, Tuple, Dict, Any, Union
from PIL import Image, ImageDraw
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoImageProcessor, AutoConfig

class SegmentationFromJsonDataset(Dataset):
    def __init__(self,
                 root_dir: str,
                 image_exts: List[str] = (".jpg", ".png", ".jpeg"),
                 transform: Optional[Callable] = None,
                 to_tensor: bool = True):
        super().__init__()
        self.root_dir = root_dir
        self.image_exts = tuple([e.lower() for e in image_exts])
        self.transform = transform
        self.to_tensor = to_tensor

        self.samples: List[Tuple[str,str]] = []
        for fname in sorted(os.listdir(root_dir)):
            low = fname.lower()
            if low.endswith(self.image_exts):
                stem = os.path.splitext(fname)[0]
                img_path = os.path.join(root_dir, fname)
                json_path = os.path.join(root_dir, stem + ".json")
                if os.path.exists(json_path):
                    self.samples.append((img_path, json_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        img_path, json_path = self.samples[idx]
        image = Image.open(img_path).convert("RGB")
        mask_np = load_mask_from_json(json_path, image.size)

        if self.transform is not None:
            image, mask_np = self.transform(image, mask_np)
        
        if self.to_tensor and self.transform is None:
            image = pil_to_tensor(image)
            mask = torch.from_numpy(mask_np.astype(np.int64))
            return image, mask
        else:
            return image, mask_np

def pil_to_tensor(img: Image.Image) -> torch.FloatTensor:
    arr = np.array(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1).copy()
    return torch.from_numpy(arr)


def load_mask_from_json(json_path: str, image_size: Tuple[int, int]) -> np.ndarray:
    W_img, H_img = image_size
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 创建空白mask
    mask_img = Image.new("L", (W_img, H_img), 0)
    draw = ImageDraw.Draw(mask_img)

    # 绘制所有多边形
    for shape in data["shapes"]:
        points = shape["points"]
        flattened = [coord for point in points for coord in point]  # 展平坐标列表
        draw.polygon(flattened, outline=1, fill=1)

    return np.array(mask_img, dtype=np.int64)

def decode_simple_rle(counts: List[int], size: List[int]) -> np.ndarray:
    H, W = int(size[0]), int(size[1])
    flat = []
    val = 0
    for c in counts:
        flat.extend([val] * int(c))
        val = 1 - val
    arr = np.array(flat, dtype=np.uint8)
    if arr.size < H * W:
        arr = np.pad(arr, (0, H * W - arr.size), constant_values=0)
    arr = arr[:H * W].reshape((H, W))
    return arr.astype(np.int64)

class DetectionFromCSVDataset(Dataset):
    def __init__(self,
                 root_dir: str,
                 csv_path: str,
                 image_exts: List[str] = (".jpg", ".png", ".jpeg"),
                 transform: Optional[Callable] = None,
                 to_tensor: bool = True):
        super().__init__()
        self.root_dir = root_dir
        self.csv_path = csv_path
        self.image_exts = tuple(e.lower() for e in image_exts)
        self.transform = transform
        self.to_tensor = to_tensor
        self.samples = self._parse_csv_with_boxes()
        
    def _parse_csv_with_boxes(self) -> List[Tuple[str, int, Optional[str]]]:
        samples = []
        
        with open(self.csv_path, newline='', encoding='utf-8') as f:
            reader = csv.reader(f)
            rows = list(reader)
            
        if len(rows) == 0:
            raise ValueError(f"CSV {self.csv_path} is empty")
        
        first_row = rows[0]
        has_header = self._detect_header(first_row)
        has_boxes_column = self._detect_boxes_column(first_row, has_header)
        
        start_idx = 1 if has_header else 0
        
        for i, row in enumerate(rows[start_idx:], start_idx):
            if len(row) < 2:
                continue
                
            filename = row[0].strip()
            try:
                label = int(row[1])
            except ValueError:
                continue
                
            boxes_str = None
            if has_boxes_column and len(row) > 2:
                boxes_str = row[2].strip()
                if not boxes_str:
                    boxes_str = None
            
            img_path = self._resolve_image_path(filename)
            if img_path is None:
                continue
                
            samples.append((img_path, label, boxes_str))
            
        if len(samples) == 0:
            raise ValueError("No valid samples found in CSV and root_dir")
            
        return samples
    
    def _detect_header(self, first_row: List[str]) -> bool:
        if len(first_row) < 2:
            return False
            
        def _is_int(x):
            try:
                int(x)
                return True
            except (ValueError, TypeError):
                return False
                
        return not _is_int(first_row[1])
    
    def _detect_boxes_column(self, first_row: List[str], has_header: bool) -> bool:
        if has_header:
            header_lower = [col.strip().lower() for col in first_row]
            boxes_keywords = ['boxes', 'bbox', 'boundingbox', 'bounding_box']
            return any(keyword in header_lower for keyword in boxes_keywords)
        else:
            return len(first_row) >= 3 and first_row[2].strip() != ''
    
    def _resolve_image_path(self, filename: str) -> Optional[str]:
        img_path = os.path.join(self.root_dir, filename) if not os.path.isabs(filename) else filename
        
        if os.path.exists(img_path):
            return img_path
            
        base, ext = os.path.splitext(img_path)
        for e in self.image_exts:
            alt_path = base + e
            if os.path.exists(alt_path):
                return alt_path
                
        return None
    
    def _parse_boxes_string(self, boxes_str: str, image_size: Tuple[int, int]) -> torch.Tensor:
        try:
            if ',' in boxes_str:
                coords = [float(x.strip()) for x in boxes_str.split(',')]
            else:
                coords = [float(x) for x in boxes_str.split()]
            
            if len(coords) == 4:
                return torch.tensor([coords], dtype=torch.float32)
                
        except (ValueError, AttributeError):
            pass
            
        return torch.empty((0, 4), dtype=torch.float32)
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx: int):
        img_path, label, boxes_str = self.samples[idx]
        
        image = Image.open(img_path).convert("RGB")
        W, H = image.size
        
        if boxes_str is not None:
            boxes = self._parse_boxes_string(boxes_str, (W, H))
            if boxes.numel() == 0:
                boxes = torch.tensor([[0.0, 0.0, float(W - 1), float(H - 1)]], dtype=torch.float32)
        else:
            boxes = torch.tensor([[0.0, 0.0, float(W - 1), float(H - 1)]], dtype=torch.float32)
        
        labels = torch.tensor([label], dtype=torch.int64)
        target = {'boxes': boxes, 'labels': labels}
        
        if self.transform is not None:
            image, target = self.transform(image, target)
        
        if self.to_tensor and self.transform is None:
            image = self._pil_to_tensor(image)
            
        return image, target
    
    def _pil_to_tensor(self, image: Image.Image) -> torch.Tensor:
        return torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
    
    def get_sample_info(self, idx: int) -> dict:
        img_path, label, boxes_str = self.samples[idx]
        return {
            'image_path': img_path,
            'label': label,
            'boxes_string': boxes_str,
            'has_boxes': boxes_str is not None
        }

class CombinedSegDetDataset(Dataset):
    def __init__(self,
                 seg_root: Optional[str] = None,
                 det_root: Optional[str] = None,
                 det_csv: Optional[str] = None,
                 config_path: Optional[str] = None, 
                 processor_path: Optional[str] = None,  
                 transform: Optional[Callable] = None,
                 to_tensor: bool = True,
                 device: str = "cuda"):
        super().__init__()
        self.transform = transform
        self.to_tensor = to_tensor
        self.device = device

        # 加载图像处理器
        cfg = AutoConfig.from_pretrained(config_path)
        self.processor = AutoImageProcessor.from_pretrained(processor_path)
        print(f"Loaded processor from: {processor_path}")

        # 收集分割样本和目标检测样本
        self.seg_samples: List[Tuple[str, str]] = []
        seg_ds = SegmentationFromJsonDataset(root_dir=seg_root, transform=None, to_tensor=False)
        self.seg_samples = list(seg_ds.samples)
        self.det_samples: List[Tuple[str, int, Optional[str]]] = []
        det_ds = DetectionFromCSVDataset(root_dir=det_root, csv_path=det_csv, transform=None, to_tensor=False)
        self.det_samples = list(det_ds.samples)

        # 构建统一索引列表
        self.index_list = []
        uid = 0
        
        # 添加分割样本
        for img_path, json_path in self.seg_samples:
            self.index_list.append({
                'uid': uid, 
                'task_type': 1, 
                'img_path': img_path, 
                'json_path': json_path
            })
            uid += 1
        
        # 添加检测样本
        for img_path, label, boxes_str in self.det_samples:
            self.index_list.append({
                'uid': uid, 
                'task_type': 2, 
                'img_path': img_path, 
                'label': int(label),
                'boxes_str': boxes_str
            })
            uid += 1

        if len(self.index_list) == 0:
            raise ValueError("Combined dataset is empty. Provide at least one valid dataset.")

    def __len__(self):
        return len(self.index_list)

    def __getitem__(self, idx: int) -> Dict[str, Union[torch.Tensor, Image.Image, int, str, Tuple[int, int]]]:
        entry = self.index_list[idx]
        task_type = entry['task_type']
        img_path = entry['img_path']
        uid = entry['uid']
        
        # 加载图像
        image = Image.open(img_path).convert("RGB")
        W, H = image.size
        
        # 初始化统一的结果字典
        result = {
            'image': image,
            'task_type': task_type,
            'uid': uid,
            'image_path': img_path,
            'original_size': (W, H)
        }

        if task_type == 1:
            # 处理分割任务
            json_path = entry['json_path']
            mask_np = load_mask_from_json(json_path, (W, H))
            
            # 使用 processor 处理图像
            if self.processor is not None:
                # processor 返回 dict（张量位于 CPU），不要在 dataset 中移动到 GPU
                inputs = self.processor(images=image, return_tensors="pt")
                result['processed_inputs'] = inputs
            
            # 应用变换（如果提供）
            if self.transform is not None:
                transformed = self.transform(image, mask_np)
                result['image'] = transformed[0]
                result['segmentation_mask'] = transformed[1]
            else:
                result['segmentation_mask'] = mask_np
            
            # 转换为Tensor（如果需要）
            if self.to_tensor and self.transform is None:
                result['image'] = pil_to_tensor(result['image'])
                result['segmentation_mask'] = torch.from_numpy(
                    result['segmentation_mask'].astype(np.int64))
                
        else:
            # 处理检测任务
            label = int(entry['label'])
            # 默认采用的是边界boxes 
            boxes = torch.tensor([[0.0, 0.0, float(W - 1), float(H - 1)]], 
                                dtype=torch.float32)
            labels = torch.tensor([label], dtype=torch.int64)
            
            # 使用 processor 处理图像
            if self.processor is not None:
                inputs = self.processor(images=image, return_tensors="pt")
                result['processed_inputs'] = inputs
            
            # 初始化检测目标
            detection_data = {
                'boxes': boxes,
                'labels': labels
            }
            
            # 应用变换（如果提供）
            if self.transform is not None:
                transformed = self.transform(image, detection_data)
                result['image'] = transformed[0]
                detection_data = transformed[1]
            
            # 添加检测相关字段
            result['detection_boxes'] = detection_data['boxes']
            result['detection_labels'] = detection_data['labels']
            
            # 转换为Tensor（如果需要）
            if self.to_tensor and self.transform is None:
                result['image'] = pil_to_tensor(result['image'])

        return result