"""
Configuration for the 3-Tier Predictive MoE Engine.
Controls capacity, device placement, and expert sizing.
"""

from dataclasses import dataclass
from typing import Optional
import torch


@dataclass
class EngineConfig:
    # Model & Expert dimensions
    num_experts: int = 16          # Total pool of experts (e.g. 16 or 64)
    hidden_dim: int = 2048         # Hidden size (d_model)
    intermediate_dim: int = 5632   # FFN intermediate size (SwiGLU / MLP)
    top_k: int = 2                 # How many experts active per token
    dtype: torch.dtype = torch.float16

    # Tier capacities (Number of experts allowed per tier)
    hot_capacity: int = 2          # Tier 2 (GPU VRAM): Max active experts in VRAM
    warm_capacity: int = 6         # Tier 1 (Host RAM): Candidate/recently used experts in pinned RAM
    # Tier 0 (Cold - SSD): Holds all remaining experts (disk storage / mmap)

    # Storage paths
    disk_storage_dir: str = "./storage_cold_pool"

    # Hardware devices
    device_hot: str = "cuda" if torch.cuda.is_available() else "cpu"
    device_warm: str = "cpu"
    
    # Timing & Performance simulation
    pin_memory: bool = True        # Use pinned memory in RAM for fast PCIe DMA transfers
    async_transfer: bool = True    # Use non-blocking CUDA streams for overlap
