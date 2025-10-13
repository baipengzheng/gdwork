import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class EfficientDecoupledHead(nn.Module):
    """
    高效的解耦头，同时处理目标检测（分类+回归）和实例分割任务。
    输入: FPN 输出的多尺度特征图 (例如 [P2, P3, P4, P5])
    输出: 分类得分、边界框偏移、实例掩码特征
    """
    def __init__(self, in_channels_list, num_classes, num_anchors=1, seg_channels=256, reg_max=16):
        """
        初始化 EfficientDecoupledHead
        :param in_channels_list: FPN 各层输入通道数列表, 例如 [P2_ch, P3_ch, P4_ch, P5_ch]
        :param num_classes: 类别数量 (不包括背景)
        :param num_anchors: 每个位置的锚点数量 (Anchor-Based 方法通常>1, Anchor-Free 通常为1)
        :param seg_channels: 实例分割分支的中间通道数
        :param reg_max: 回归分布的最大值 (用于DFL)
        """
        super(EfficientDecoupledHead, self).__init__()
        self.num_classes = num_classes
        self.num_anchors = num_anchors
        self.in_channels_list = in_channels_list
        self.reg_max = reg_max

        # 所有 FPN 层共享的初始特征变换 (1x1 Conv 降维)
        self.shared_stem = nn.ModuleList()
        for i in range(len(in_channels_list)):
            self.shared_stem.append(nn.Sequential(
                nn.Conv2d(in_channels_list[i], 256, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(inplace=True)
            ))

        # --- 检测分支 (分类 + 回归) ---
        self.cls_subnet = nn.ModuleList()  # 分类子网
        self.reg_subnet = nn.ModuleList()  # 回归子网

        # 为每个FPN层创建检测子网络
        for i in range(len(in_channels_list)):
            # 分类分支
            cls_branch = nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(inplace=True),
                nn.Conv2d(256, num_anchors * num_classes, kernel_size=3, stride=1, padding=1)
            )
            # 回归分支: 输出通道数为 num_anchors * 4 * (reg_max + 1) 用于DFL
            reg_branch = nn.Sequential(
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(inplace=True),
                nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1, bias=False),
                nn.BatchNorm2d(256),
                nn.SiLU(inplace=True),
                nn.Conv2d(256, 4 * num_anchors * (reg_max + 1), kernel_size=3, stride=1, padding=1) # DFL 设计
            )
            self.cls_subnet.append(cls_branch)
            self.reg_subnet.append(reg_branch)

        # --- 实例分割分支 ---
        # 假设使用分辨率最高的特征图（如P2）进行分割
        self.seg_head = nn.Sequential(
            nn.Conv2d(in_channels_list[0], seg_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(seg_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(seg_channels, seg_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(seg_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(seg_channels, seg_channels, kernel_size=1) # 输出分割特征
        )

        # 可选的掩码系数预测（用于YOLACT式方法）
        self.mask_coeff_pred = nn.ModuleList()
        for i in range(len(in_channels_list)):
            mask_coeff_branch = nn.Conv2d(256, num_anchors * 32, kernel_size=3, stride=1, padding=1)
            self.mask_coeff_pred.append(mask_coeff_branch)

        # DFL 的投影卷积（用于将回归分布积分成最终坐标）
        self.proj_conv = nn.Conv2d(self.reg_max + 1, 1, 1, bias=False)
        # 初始化DFL的投影矩阵（固定参数，不需要学习）
        self.proj = nn.Parameter(torch.linspace(0, self.reg_max, self.reg_max + 1), requires_grad=False)
        self.proj_conv.weight = nn.Parameter(self.proj.view(1, self.reg_max + 1, 1, 1).clone().detach(), requires_grad=False)

        self._initialize_biases()

    def _initialize_biases(self):
        """初始化检测头的偏置"""
        prior_prob = 1e-2
        # 初始化分类卷积的偏置
        for conv in self.cls_subnet:
            b = conv[-1].bias.view(self.num_anchors, -1)
            b.data.fill_(-math.log((1 - prior_prob) / prior_prob))
            conv[-1].bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
            # 初始化权重
            w = conv[-1].weight
            w.data.fill_(0.)
            conv[-1].weight = torch.nn.Parameter(w, requires_grad=True)

        # 初始化回归卷积的偏置（通常设为1.0用于缩放）
        for conv in self.reg_subnet:
            b = conv[-1].bias.view(self.num_anchors, -1)
            b.data.fill_(1.0)
            conv[-1].bias = torch.nn.Parameter(b.view(-1), requires_grad=True)
            w = conv[-1].weight
            w.data.fill_(0.)
            conv[-1].weight = torch.nn.Parameter(w, requires_grad=True)

    def forward(self, features):
        """
        前向传播
        :param features: 来自FPN的特征图列表 [P2, P3, P4, P5]
        :return: 元组 (cls_logits_list, reg_preds_list, seg_output, [mask_coeff_list])
        """
        assert len(features) == len(self.in_channels_list), "特征图数量与初始化时指定的通道数列表长度不符!"

        cls_logits_list = []   # 存储各层分类输出
        reg_preds_list = []    # 存储各层回归输出
        mask_coeff_list = []   # 存储各层掩码系数输出

        # 1. 对每个FPN层的特征进行共享stem处理
        stemmed_features = []
        for i, feat in enumerate(features):
            stemmed_feat = self.shared_stem[i](feat)
            stemmed_features.append(stemmed_feat)

        # 2. 检测分支 (分类 + 回归)
        for i, stem_feat in enumerate(stemmed_features):
            cls_logits = self.cls_subnet[i](stem_feat)
            reg_preds = self.reg_subnet[i](stem_feat)
            cls_logits_list.append(cls_logits)
            reg_preds_list.append(reg_preds)

            # 生成掩码系数（如果使用）
            mask_coeff = self.mask_coeff_pred[i](stem_feat)
            mask_coeff_list.append(mask_coeff)

        # 3. 实例分割分支 (使用最高分辨率的特征图，如P2)
        seg_output = self.seg_head(features[0])

        return cls_logits_list, reg_preds_list, seg_output, mask_coeff_list

    @staticmethod
    def _make_grid(nx=20, ny=20):
        """生成网格坐标"""
        yv, xv = torch.meshgrid([torch.arange(ny), torch.arange(nx)], indexing='ij')
        return torch.stack((xv, yv), 2).view(1, 1, ny, nx, 2).float()


    # 新增：生成 anchors 的方法（anchor-based 需要）
    def generate_anchors(self, feature_maps, strides=None, sizes=None, ratios=None, scales=None, image_size=None, clip=True):
        """
        新增：为每个 FPN level 生成 anchors（xyxy 格式）
        参数说明（中文）：
        - feature_maps: list，FPN 层的特征图 tensor 列表 或者 (H,W) 元组列表
        - strides: 每层对应的 stride 列表，默认 [4,8,16,32]（会截取所需长度）
        - sizes: 每层的基准 anchor 大小列表，可为 None（此时使用 stride*4 作为基准）
        - ratios: anchor 宽高比列表，默认 [0.5, 1.0, 2.0]
        - scales: 相对于基准大小的缩放列表（长度通常等于 num_anchors），默认自动生成与 num_anchors 对应的尺度
        - image_size: (H_img, W_img)，若提供则在 clip=True 时将 anchor 裁剪到图像范围
        - clip: 是否将生成的 anchor 裁剪到图像边界
        返回：
        - anchors_per_level: list，每层为 Tensor，shape (H*W*num_anchors, 4)，格式为 (x1, y1, x2, y2)
        说明：确保每个 spatial location 生成的 anchor 数量严格等于 self.num_anchors
        """
        # 支持传入 feature_maps 为 tensor 列表或尺寸列表
        shapes = []
        for fm in feature_maps:
            if isinstance(fm, torch.Tensor):
                shapes.append((fm.shape[-2], fm.shape[-1]))  # (H, W)
            else:
                shapes.append(tuple(fm))

        # 默认 stride（常见 P2,P3,P4,P5）
        default_strides = [4, 8, 16, 32, 64]
        if strides is None:
            strides = default_strides[:len(shapes)]
        assert len(strides) == len(shapes), "strides 长度需与 feature_maps 层数一致"

        # 默认基准大小（可按需求修改），使用 stride*4
        if sizes is None:
            sizes = [s * 4 for s in strides]
        assert len(sizes) == len(shapes)

        # 默认 ratios
        if ratios is None:
            ratios = [1.0]  # 使用 1:1 比例作为默认，避免额外倍增 anchors

        # 默认 scales：如果指定了 num_anchors 则生成等间隔的尺度
        if scales is None:
            if self.num_anchors == 1:
                scales = [1.0]
            else:
                scales = [2 ** (i / self.num_anchors) for i in range(self.num_anchors)]

        anchors_per_level = []
        for (H, W), stride, base_size in zip(shapes, strides, sizes):
            # 生成网格中心点坐标（以像素为单位）
            shifts_x = (torch.arange(0, W).float() + 0.5) * stride
            shifts_y = (torch.arange(0, H).float() + 0.5) * stride
            shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing='ij')  # H x W
            cx = shift_x.reshape(-1)
            cy = shift_y.reshape(-1)

            # 构建 (scale, ratio) 组合，确保最终组合数 == self.num_anchors
            combos = [(s, r) for s in scales for r in ratios]
            if len(combos) < self.num_anchors:
                # 若组合不足，重复 scales 以补齐
                extra = []
                idx = 0
                while len(combos) + len(extra) < self.num_anchors:
                    extra.append((scales[idx % len(scales)], ratios[idx % len(ratios)]))
                    idx += 1
                combos = combos + extra
            # 截断或保持到 self.num_anchors 个组合
            combos = combos[:self.num_anchors]

            # 为每个组合计算 w,h
            wh_list = []
            for sc, r in combos:
                w = base_size * sc * math.sqrt(r)
                h = base_size * sc / math.sqrt(r)
                wh_list.append((w, h))

            # 构建 anchors：对每个中心和每个 (w,h) 产生 anchor
            cx_rep = cx.unsqueeze(1).repeat(1, len(wh_list))  # (H*W, K)
            cy_rep = cy.unsqueeze(1).repeat(1, len(wh_list))
            wh = torch.tensor(wh_list, dtype=torch.float32, device=cx.device)  # (K, 2)
            w = wh[:, 0].unsqueeze(0)  # (1, K)
            h = wh[:, 1].unsqueeze(0)

            x1 = (cx_rep - 0.5 * w).reshape(-1)
            y1 = (cy_rep - 0.5 * h).reshape(-1)
            x2 = (cx_rep + 0.5 * w).reshape(-1)
            y2 = (cy_rep + 0.5 * h).reshape(-1)

            anchors = torch.stack([x1, y1, x2, y2], dim=1)  # (H*W*K, 4)

            # 可选：裁剪到图像范围
            if clip and image_size is not None:
                H_img, W_img = image_size
                anchors[:, 0].clamp_(min=0, max=W_img - 1)
                anchors[:, 2].clamp_(min=0, max=W_img - 1)
                anchors[:, 1].clamp_(min=0, max=H_img - 1)
                anchors[:, 3].clamp_(min=0, max=H_img - 1)

            anchors_per_level.append(anchors)

        return anchors_per_level


# --- 使用示例 ---
if __name__ == "__main__":
    # 假设FPN输出四个尺度的特征图: [P2, P3, P4, P5]
    # 模拟输入
    p2 = torch.randn(2, 128, 80, 80)   # shape: (2, 128, 80, 80)
    p3 = torch.randn(2, 256, 40, 40)   # shape: (2, 256, 40, 40)
    p4 = torch.randn(2, 512, 20, 20)   # shape: (2, 512, 20, 20)
    p5 = torch.randn(2, 1024, 10, 10)  # shape: (2, 1024, 10, 10)
    fpn_features = [p2, p3, p4, p5]    # shape: list of 4 tensors with shapes above

    in_channels_list = [128, 256, 512, 1024] # 对应P2, P3, P4, P5的通道数
    num_classes = 80

    # 创建解耦头 (假设是Anchor-Based, 设置num_anchors=3)
    head = EfficientDecoupledHead(in_channels_list, num_classes, num_anchors=3)

    # 前向传播
    cls_logits, reg_preds, seg_feature, mask_coeffs = head(fpn_features)  
    # cls_logits: list of 4 tensors, each shape (N, num_anchors*num_classes, Hi, Wi)
    # reg_preds: list of 4 tensors, each shape (N, 4*num_anchors*(reg_max+1), Hi, Wi)
    # seg_feature: tensor shape (N, seg_channels, 80, 80)
    # mask_coeffs: list of 4 tensors, each shape (N, num_anchors*32, Hi, Wi)

    print("Detection outputs:")
    for i, (cls, reg) in enumerate(zip(cls_logits, reg_preds)):
        print(f"Level {i}: cls shape {cls.shape}, reg shape {reg.shape}")

    print(f"Segmentation feature shape: {seg_feature.shape}")
    for i, coeff in enumerate(mask_coeffs):
        print(f"Mask coefficients level {i}: {coeff.shape}")

    # 生成 anchors（以 P2 特征图为例）
    anchors = head.generate_anchors([p2])
    # anchors[0] shape: (80*80*num_anchors*num_ratios, 4)  # 具体为 (H*W*K, 4)
    print(f"Anchors shape: {anchors[0].shape}")