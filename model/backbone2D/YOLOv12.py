# File: model/backbone2D/YOLOv12.py
# A scalable implementation of the YOLOv12 backbone, designed for the YOWOv3 project.

import torch
import torch.nn as nn
import math

# =================================================================================
# 1. HELPER MODULES (Copied from our previous work and YOLOv8.py)
# =================================================================================
def autopad(k, p=None, d=1):
    if d > 1:
        k = d * (k - 1) + 1 if isinstance(k, int) else [d * (x - 1) + 1 for x in k]
    if p is None:
        p = k // 2 if isinstance(k, int) else [x // 2 for x in k]
    return p

class Conv(nn.Module):
    default_act = nn.SiLU()
    def __init__(self, c1, c2, k=1, s=1, p=None, g=1, d=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, autopad(k, p, d), groups=g, dilation=d, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = self.default_act if act is True else (act if isinstance(act, nn.Module) else nn.Identity())

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class Bottleneck(nn.Module):
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
    def forward(self, x):
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))

class C2f(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
    def forward(self, x):
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

class C3k(nn.Module):
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        super().__init__()
        c_ = int(c2 * e)
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
    def forward(self, x):
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))

class C3k2(C2f):
    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )

class AAttn(nn.Module):
    def __init__(self, dim, num_heads, area=1):
        super().__init__()
        self.area = area; self.num_heads = num_heads
        self.head_dim = dim // num_heads
        all_head_dim = self.head_dim * self.num_heads
        self.qkv = Conv(dim, all_head_dim * 3, 1, act=False)
        self.proj = Conv(all_head_dim, dim, 1, act=False)
        self.pe = Conv(all_head_dim, dim, 7, 1, 3, g=dim, act=False)
    def forward(self, x):
        B, C, H, W = x.shape; N = H * W
        qkv = self.qkv(x).flatten(2).transpose(1, 2)
        if self.area > 1:
            qkv = qkv.reshape(B * self.area, N // self.area, C * 3); B, N, _ = qkv.shape
        q, k, v = (qkv.view(B, N, self.num_heads, self.head_dim * 3).permute(0, 2, 3, 1).split([self.head_dim, self.head_dim, self.head_dim], dim=2))
        attn = (q.transpose(-2, -1) @ k) * (self.head_dim**-0.5); attn = attn.softmax(dim=-1)
        x = v @ attn.transpose(-2, -1); x = x.permute(0, 3, 1, 2); v = v.permute(0, 3, 1, 2)
        if self.area > 1:
            x = x.reshape(B // self.area, N * self.area, C); v = v.reshape(B // self.area, N * self.area, C); B, N, _ = x.shape
        x = x.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        v = v.reshape(B, H, W, C).permute(0, 3, 1, 2).contiguous()
        x = x + self.pe(v)
        return self.proj(x)

class ABlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=1.2, area=1):
        super().__init__()
        self.attn = AAttn(dim, num_heads=num_heads, area=area)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(Conv(dim, mlp_hidden_dim, 1), Conv(mlp_hidden_dim, dim, 1, act=False))
    def forward(self, x):
        x = x + self.attn(x); return x + self.mlp(x)

class A2C2f(nn.Module):
    def __init__(self, c1, c2, n=1, a2=True, area=1, e=0.5):
        super().__init__()
        self.c = int(c2 * e)
        assert self.c % 32 == 0, f"A2C2f hidden channels ({self.c}) must be a multiple of 32"
        self.cv1 = Conv(c1, self.c, 1, 1)
        self.cv2 = Conv((1 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(
            nn.Sequential(*(ABlock(self.c, self.c // 32, 2.0, area) for _ in range(2)))
            if a2 else C3k(self.c, self.c, 2, True, 1) for _ in range(n)
        )
    def forward(self, x):
        y = [self.cv1(x)]; y.extend(m(y[-1]) for m in self.m); return self.cv2(torch.cat(y, 1))

class CSP(torch.nn.Module):
    def __init__(self, in_ch, out_ch, n=1, add=True):
        super().__init__()
        self.conv1 = Conv(in_ch, out_ch // 2)
        self.conv2 = Conv(in_ch, out_ch // 2)
        self.conv3 = Conv((2 + n) * out_ch // 2, out_ch)
        self.res_m = torch.nn.ModuleList(Residual(out_ch // 2, add) for _ in range(n))
    def forward(self, x):
        y = [self.conv1(x), self.conv2(x)]; y.extend(m(y[-1]) for m in self.res_m)
        return self.conv3(torch.cat(y, dim=1))

class Residual(torch.nn.Module):
    def __init__(self, ch, add=True):
        super().__init__(); self.add_m = add
        self.res_m = torch.nn.Sequential(Conv(ch, ch, 3), Conv(ch, ch, 3))
    def forward(self, x):
        return self.res_m(x) + x if self.add_m else self.res_m(x)

# =================================================================================
# 2. SCALABLE YOLOv12 BACKBONE (BODY + FPN)
# =================================================================================

def make_divisible(x, divisor):
    """Returns nearest x divisible by divisor."""
    if isinstance(divisor, torch.Tensor):
        divisor = int(divisor.max())  # to int
    return math.ceil(x / divisor) * divisor

class YOLOv12_FPN(torch.nn.Module):
    """ FPN inspired by YOLOv8, adapted for dynamic YOLOv12 channel sizes. """
    def __init__(self, ch_p3, ch_p4, ch_p5):
        super().__init__()
        self.up = torch.nn.Upsample(None, 2)
        self.h1 = CSP(ch_p4 + ch_p5, ch_p4, n=2, add=False)
        self.h2 = CSP(ch_p3 + ch_p4, ch_p3, n=2, add=False)
        self.h3 = Conv(ch_p3, ch_p3, 3, 2)
        self.h4 = CSP(ch_p3 + ch_p4, ch_p4, n=2, add=False)
        self.h5 = Conv(ch_p4, ch_p4, 3, 2)
        self.h6 = CSP(ch_p4 + ch_p5, ch_p5, n=2, add=False)

    def forward(self, x):
        p3, p4, p5 = x
        h1 = self.h1(torch.cat([self.up(p5), p4], 1))
        h2 = self.h2(torch.cat([self.up(h1), p3], 1))
        h4 = self.h4(torch.cat([self.h3(h2), h1], 1))
        h6 = self.h6(torch.cat([self.h5(h4), p5], 1))
        return h2, h4, h6

class YOLOv12(torch.nn.Module):
    def __init__(self, depth_multiple, width_multiple, pretrain_path=None):
        super().__init__()
        self.pretrain_path = pretrain_path

        # Base "nano" architecture from yolov12.yaml
        backbone_cfg = [
            [-1, 1, Conv, [64, 3, 2]],      # 0-P1/2
            [-1, 1, Conv, [128, 3, 2]],     # 1-P2/4
            [-1, 2, C3k2, [256, False, 0.25]], # 2
            [-1, 1, Conv, [256, 3, 2]],     # 3-P3/8  -> save this index for FPN
            [-1, 2, C3k2, [512, False, 0.25]], # 4
            [-1, 1, Conv, [512, 3, 2]],     # 5-P4/16 -> save this index for FPN
            [-1, 4, A2C2f, [512, True, 4]],   # 6
            [-1, 1, Conv, [1024, 3, 2]],    # 7-P5/32
            [-1, 4, A2C2f, [1024, True, 1]],# 8       -> save this index for FPN
        ]

        # --- Build Body ---
        self.body = nn.ModuleList()
        ch_out = [3]  # Input channels
        self.save_indices = []

        for i, (f, r, m_class, args) in enumerate(backbone_cfg):
            # Scale repeats and channels
            r = max(round(r * depth_multiple), 1) if r > 1 else 1
            args[0] = make_divisible(args[0] * width_multiple, 8)
            if len(args) > 2 and isinstance(args[2], float): # Scale C3k2 hidden channels
                args[0] = make_divisible(args[0] / (0.5/args[2]), 8)

            c_in = ch_out[-1]
            layer = m_class(c_in, *args)
            self.body.append(layer)
            ch_out.append(args[0])

            # Track which layers' outputs to pass to the FPN
            if i in [4, 6, 8]:
                self.save_indices.append(len(self.body) - 1)

        # --- Build FPN ---
        ch_p3, ch_p4, ch_p5 = (ch_out[i+1] for i in self.save_indices)
        self.fpn = YOLOv12_FPN(ch_p3, ch_p4, ch_p5)
        
    def forward(self, x):
        features = []
        p_outputs = []
        for i, layer in enumerate(self.body):
            x = layer(x)
            if i in self.save_indices:
                p_outputs.append(x)
        
        return self.fpn(p_outputs)

    # In file: model/backbone2D/YOLOv12.py

    def load_pretrain(self):
        if self.pretrain_path is None:
            print("YOLOv12: No pretrained weights provided, training from scratch.")
            return
        
        print(f"YOLOv12: Loading pretrained weights from {self.pretrain_path}")
        try:
            # 1. Load the checkpoint file. We know it's a dictionary.
            ckpt = torch.load(self.pretrain_path, map_location='cpu')

            # 2. Access the full model object from the dictionary using the key 'model'.
            # This is the step that fixes the "'dict' object has no attribute 'model'" error.
            pretrained_model = ckpt['model']

            # 3. Get the state_dict (the dictionary of weights) from that model object.
            # This is the step that fixes the "Expected state_dict to be dict-like..." error.
            state_dict = pretrained_model.state_dict()

            # 4. Load the weights into our custom backbone.
            self.load_state_dict(state_dict, strict=False)
            
            print("YOLOv12: Pretrained weights loaded successfully.")

        except Exception as e:
            print(f"Error loading pretrained weights for YOLOv12: {e}")

# =================================================================================
# 3. BUILDER FUNCTION (Called by the factory)
# =================================================================================
def build_yolov12(config):
    ver = config['BACKBONE2D']['YOLOv12']['ver']
    assert ver in ['n', 's', 'm', 'l', 'x'], f"Wrong version of YOLOv12: {ver}!"
    
    # Scaling factors from yolov12.yaml
    scales = {
        'n': [0.50, 0.25, 1024],
        's': [0.50, 0.50, 1024],
        'm': [0.50, 1.00, 512],
        'l': [1.00, 1.00, 512],
        'x': [1.00, 1.50, 512],
    }
    
    depth_multiple, width_multiple, _ = scales[ver]
    pretrain_path = config['BACKBONE2D']['YOLOv12']['PRETRAIN'].get(ver, None)

    return YOLOv12(depth_multiple, width_multiple, pretrain_path)