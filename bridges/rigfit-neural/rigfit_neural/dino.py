"""Fast CUDA fp16 DINOv2 dense feature extractor for rigfit-neural."""

from __future__ import annotations

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F


class TorchDinoExtractor:
    """Drop-in replacement for OnnxDinoExtractor using PyTorch CUDA fp16 SDPA (~10ms/img at 518x518)."""

    def __init__(
        self,
        model_name: str = "vit_base_patch14_dinov2.lvd142m",
        img_size: int = 518,
        device: str = "cuda",
        chunk_size: int = 24,
    ):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.img_size = int(img_size)
        self.grid = self.img_size // 14
        self.chunk_size = int(chunk_size)
        self.use_fp16 = self.device.type == "cuda"
        m = timm.create_model(model_name, pretrained=True, num_classes=0, dynamic_img_size=True).to(self.device).eval()
        if self.use_fp16:
            m = m.half()
        self.model = m
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

    def extract(self, imgs_rgb: list[np.ndarray]) -> np.ndarray:
        """Return L2-normalized dense patch features [B, C, G, G] float32."""
        if not imgs_rgb:
            return np.zeros((0, 768, self.grid, self.grid), dtype=np.float32)
        resized = []
        for im in imgs_rgb:
            arr = np.asarray(im, dtype=np.uint8)[..., :3]
            if arr.shape[0] != self.img_size or arr.shape[1] != self.img_size:
                arr = cv2.resize(arr, (self.img_size, self.img_size), interpolation=cv2.INTER_LINEAR)
            resized.append(arr)
        batch_np = np.stack(resized, axis=0)
        outs = []
        with torch.inference_mode():
            for i in range(0, len(resized), self.chunk_size):
                x = torch.from_numpy(batch_np[i : i + self.chunk_size]).to(self.device, non_blocking=True)
                x = x.permute(0, 3, 1, 2).float().mul_(1.0 / 255.0)
                x = (x - self.mean) / self.std
                if self.use_fp16:
                    x = x.half()
                tok = self.model.forward_features(x)[:, 1:, :].float()
                tok = F.normalize(tok, dim=-1)
                b, _, c = tok.shape
                fmap = tok.transpose(1, 2).reshape(b, c, self.grid, self.grid)
                outs.append(fmap.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float32, copy=False)
