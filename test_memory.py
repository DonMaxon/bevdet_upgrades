"""
Quick GPU memory test for BEVDet-R50 on GTX 1050 (4GB).
Builds the model from config and runs a forward pass with synthetic data.
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import torch
import warnings
warnings.filterwarnings('ignore')
from mmdet3d.core.bbox import LiDARInstance3DBoxes

from mmcv import Config
from mmdet3d.models import build_detector

def print_gpu_mem(tag):
    if torch.cuda.is_available():
        used = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"[{tag}] allocated={used:.2f}GB  reserved={reserved:.2f}GB")

def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"Total VRAM: {total:.2f}GB")
    print()

    # Build model from config
    cfg = Config.fromfile('configs/bevdet/bevdet-r50.py')
    cfg.model.pretrained = None  # skip downloading ResNet pretrained weights
    cfg.model.img_backbone.pretrained = None

    print("Building BEVDet-R50 model...")
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    model = model.to(device)
    model.eval()
    print_gpu_mem("After model load")

    # Synthetic input: batch=1, 6 cameras, 3x256x704
    B, N, C, H, W = 1, 6, 3, 256, 704
    imgs        = torch.randn(B, N, C, H, W, device=device)
    sensor2egos = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(B, N, 1, 1)
    ego2globals = torch.eye(4, device=device).view(1, 1, 4, 4).repeat(B, N, 1, 1)
    intrins     = torch.eye(3, device=device).view(1, 1, 3, 3).repeat(B, N, 1, 1)
    post_rots   = torch.eye(3, device=device).view(1, 1, 3, 3).repeat(B, N, 1, 1)
    post_trans  = torch.zeros(B, N, 3, device=device)
    bda         = torch.eye(3, device=device).unsqueeze(0).repeat(B, 1, 1)

    # fmt: imgs, sensor2egos, ego2globals, intrins, post_rots, post_trans, bda
    img_inputs = [imgs, sensor2egos, ego2globals, intrins,
                  post_rots, post_trans, bda]

    # Minimal img_metas required by BEVDet
    img_metas = [[{
        'scene_token': 'test',
        'sample_idx': 0,
        'img_shape': [(H, W, C)] * N,
        'ori_shape': [(900, 1600, 3)] * N,
        'lidar2img': [torch.eye(4).numpy()] * N,
        'cam_intrinsic': [torch.eye(4).numpy()] * N,
        'pad_shape': [(H, W, C)] * N,
        'scale_factor': 1.0,
        'flip': False,
        'box_type_3d': LiDARInstance3DBoxes,
        'box_mode_3d': 1,
    }]]

    print("Running forward pass (inference)...")
    with torch.no_grad():
        try:
            result = model(return_loss=False,
                           img_inputs=[img_inputs],
                           img_metas=img_metas)
            print("Forward pass SUCCESS")
            print_gpu_mem("After forward pass")
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"\nForward pass failed: {type(e).__name__}: {e}")
            print_gpu_mem("After failed forward")

    print("\nDone.")

if __name__ == '__main__':
    main()
