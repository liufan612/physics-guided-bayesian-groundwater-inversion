"""Hard prescribed-head columns in normalized coordinates."""
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "WR_rebuild" / "scripts"))
from run_forward_surrogate_baselines import UNetSmall


class HardBCUNet(torch.nn.Module):
    """U-Net whose prescribed-head columns are imposed exactly in normalized space."""
    def __init__(self, stats, base=32):
        super().__init__()
        self.core = UNetSmall(base=base)
        self.register_buffer('x_mean', torch.as_tensor(stats['x_mean'], dtype=torch.float32))
        self.register_buffer('x_std', torch.as_tensor(stats['x_std'], dtype=torch.float32))
        self.register_buffer('head_mean', torch.as_tensor(float(stats['head_mean'])))
        self.register_buffer('head_std', torch.as_tensor(float(stats['head_std'])))

    def forward(self, x):
        out = self.core(x)
        left_raw = x[:, 2, :, 0] * self.x_std[2] + self.x_mean[2]
        right_raw = x[:, 3, :, -1] * self.x_std[3] + self.x_mean[3]
        out = out.clone()
        out[:, 0, :, 0] = (left_raw - self.head_mean) / self.head_std
        out[:, 0, :, -1] = (right_raw - self.head_mean) / self.head_std
        return out
