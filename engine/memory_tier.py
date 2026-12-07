"""
Tiered Expert Store:
Implements the 3-Tier Memory Hierarchy:
- Tier 2 (Hot): GPU VRAM (fastest, limited capacity)
- Tier 1 (Warm): Host CPU RAM (pinned memory, staging)
- Tier 0 (Cold): NVMe SSD / Disk (high capacity, persistent)
"""

import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import torch
import torch.nn as nn

from engine.config import EngineConfig


class MLPExpert(nn.Module):
    """SwiGLU Feed-Forward Network Expert (standard in LLaMA / Mixtral)."""
    def __init__(self, hidden_dim: int, intermediate_dim: int, dtype: torch.dtype = torch.float32):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.up_proj = nn.Linear(hidden_dim, intermediate_dim, bias=False, dtype=dtype)
        self.down_proj = nn.Linear(intermediate_dim, hidden_dim, bias=False, dtype=dtype)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    def get_memory_bytes(self) -> int:
        """Calculate total parameter size in bytes."""
        total_bytes = 0
        for p in self.parameters():
            total_bytes += p.nelement() * p.element_size()
        return total_bytes


class TieredExpertStore:
    """
    Manages the lifecycle and movement of experts across Hot, Warm, and Cold tiers.
    Enforces capacity limits and uses predictive scoring + LRU for eviction.
    """
    def __init__(self, config: EngineConfig):
        self.config = config
        self.storage_dir = Path(config.disk_storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Active memory pools
        self.hot_pool: Dict[int, MLPExpert] = {}   # In VRAM (or primary device)
        self.warm_pool: Dict[int, MLPExpert] = {}  # In Host RAM (pinned memory)
        self.cold_paths: Dict[int, Path] = {}      # On Disk

        # Access tracking for LRU and Live Scoring
        self.access_count: Dict[int, int] = {i: 0 for i in range(config.num_experts)}
        self.last_accessed: Dict[int, float] = {i: 0.0 for i in range(config.num_experts)}
        self.priority_scores: Dict[int, float] = {i: 0.0 for i in range(config.num_experts)}

        # Performance Metrics
        self.stats = {
            "hot_hits": 0,
            "warm_hits": 0,
            "cold_misses": 0,
            "total_swap_time_ms": 0.0,
            "swaps_warm_to_hot": 0,
            "swaps_cold_to_warm": 0,
            "evictions_to_warm": 0,
            "evictions_to_cold": 0,
        }

        # Non-blocking CUDA stream for PCIe data transfers
        self.transfer_stream = (
            torch.cuda.Stream() if config.device_hot == "cuda" and torch.cuda.is_available() else None
        )

        self._initialize_cold_storage()

    def _initialize_cold_storage(self):
        """Pre-populates disk storage with all expert weight files."""
        print(f"[TierStore] Initializing {self.config.num_experts} experts in Cold Tier ({self.storage_dir})...")
        for expert_id in range(self.config.num_experts):
            file_path = self.storage_dir / f"expert_{expert_id}.pt"
            self.cold_paths[expert_id] = file_path
            
            if not file_path.exists():
                # Create and save a fresh expert module to disk
                expert = MLPExpert(
                    self.config.hidden_dim, 
                    self.config.intermediate_dim, 
                    dtype=self.config.dtype
                )
                torch.save(expert.state_dict(), file_path)

        # Pre-populate Warm pool up to capacity
        initial_warm_count = min(self.config.warm_capacity, self.config.num_experts)
        for expert_id in range(initial_warm_count):
            self._load_cold_to_warm(expert_id)

        # Pre-populate Hot pool up to capacity
        initial_hot_count = min(self.config.hot_capacity, initial_warm_count)
        for expert_id in range(initial_hot_count):
            self._promote_warm_to_hot(expert_id)

    def _load_cold_to_warm(self, expert_id: int):
        """Loads an expert from Disk (Cold) to Host RAM (Warm)."""
        t0 = time.perf_counter()
        file_path = self.cold_paths[expert_id]
        state_dict = torch.load(file_path, map_location="cpu", weights_only=True)
        
        expert = MLPExpert(
            self.config.hidden_dim, 
            self.config.intermediate_dim, 
            dtype=self.config.dtype
        )
        expert.load_state_dict(state_dict)
        expert.eval()

        if self.config.pin_memory and torch.cuda.is_available():
            for p in expert.parameters():
                p.data = p.data.pin_memory()

        self.warm_pool[expert_id] = expert
        duration_ms = (time.perf_counter() - t0) * 1000
        self.stats["swaps_cold_to_warm"] += 1
        self.stats["total_swap_time_ms"] += duration_ms

    def _promote_warm_to_hot(self, expert_id: int):
        """Moves an expert from CPU RAM (Warm) to GPU VRAM (Hot)."""
        t0 = time.perf_counter()
        expert = self.warm_pool.pop(expert_id)
        
        target_device = self.config.device_hot
        if self.transfer_stream is not None:
            with torch.cuda.stream(self.transfer_stream):
                expert.to(device=target_device, non_blocking=True)
            self.transfer_stream.synchronize()
        else:
            expert.to(device=target_device)

        self.hot_pool[expert_id] = expert
        duration_ms = (time.perf_counter() - t0) * 1000
        self.stats["swaps_warm_to_hot"] += 1
        self.stats["total_swap_time_ms"] += duration_ms

    def _evict_hot_to_warm(self, expert_id: int):
        """Demotes an expert from GPU VRAM (Hot) back to CPU RAM (Warm)."""
        expert = self.hot_pool.pop(expert_id)
        expert.to(device="cpu")
        if self.config.pin_memory and torch.cuda.is_available():
            for p in expert.parameters():
                p.data = p.data.pin_memory()

        self.warm_pool[expert_id] = expert
        self.stats["evictions_to_warm"] += 1

    def _evict_warm_to_cold(self, expert_id: int):
        """Evicts an expert from CPU RAM (Warm) to Disk (Cold). Freeing host RAM."""
        if expert_id in self.warm_pool:
            del self.warm_pool[expert_id]
            self.stats["evictions_to_cold"] += 1

    def _select_victim(self, pool: Dict[int, MLPExpert], protected_ids: List[int]) -> int:
        """
        Selects which expert to evict based on Live Scoring:
        Score = Priority Score (from Predictor) + Recency + Frequency
        Lowest score gets evicted.
        """
        now = time.time()
        candidates = [eid for eid in pool.keys() if eid not in protected_ids]
        if not candidates:
            # If all are protected, pick the first non-essential
            candidates = list(pool.keys())

        def compute_retention_score(eid: int) -> float:
            recency = 1.0 / (now - self.last_accessed[eid] + 1e-4)
            freq = self.access_count[eid]
            priority = self.priority_scores.get(eid, 0.0)
            return (priority * 2.0) + (0.5 * recency) + (0.1 * freq)

        victim_id = min(candidates, key=compute_retention_score)
        return victim_id

    def prefetch(self, target_expert_ids: List[int]):
        """
        Proactively loads predicted experts into Hot VRAM before inference starts.
        Evicts unused experts out of Hot tier to guarantee VRAM budget is maintained.
        """
        for eid in target_expert_ids:
            self.priority_scores[eid] = 1.0  # High priority boost

        # Step 1: Evict hot experts not in target list if VRAM is at/near capacity
        while len(self.hot_pool) + len([e for e in target_expert_ids if e not in self.hot_pool]) > self.config.hot_capacity:
            victim_id = self._select_victim(self.hot_pool, protected_ids=target_expert_ids)
            if victim_id in target_expert_ids:
                break
            self._evict_hot_to_warm(victim_id)

        # Step 2: Bring missing target experts into Warm then Hot
        for eid in target_expert_ids:
            if eid in self.hot_pool:
                continue  # Already Hot!

            # If not in Warm, load from Cold
            if eid not in self.warm_pool:
                # Evict from warm if needed
                while len(self.warm_pool) >= self.config.warm_capacity:
                    warm_victim = self._select_victim(self.warm_pool, protected_ids=target_expert_ids)
                    self._evict_warm_to_cold(warm_victim)
                self._load_cold_to_warm(eid)

            # Move from Warm to Hot
            self._promote_warm_to_hot(eid)

    def acquire_expert(self, expert_id: int, current_active_ids: Optional[List[int]] = None) -> MLPExpert:
        """
        Retrieves the expert on the Hot device (VRAM).
        Handles cache hits, warm swaps, and cold loads transparently.
        """
        now = time.time()
        self.access_count[expert_id] += 1
        self.last_accessed[expert_id] = now
        protected = current_active_ids or [expert_id]

        # Case 1: Cache Hit in Hot (VRAM)
        if expert_id in self.hot_pool:
            self.stats["hot_hits"] += 1
            return self.hot_pool[expert_id]

        # Case 2: Hit in Warm (Host RAM)
        if expert_id in self.warm_pool:
            self.stats["warm_hits"] += 1
            # Evict from hot to make room
            while len(self.hot_pool) >= self.config.hot_capacity:
                victim = self._select_victim(self.hot_pool, protected_ids=protected)
                self._evict_hot_to_warm(victim)
            self._promote_warm_to_hot(expert_id)
            return self.hot_pool[expert_id]

        # Case 3: Cold Miss (on Disk)
        self.stats["cold_misses"] += 1
        # Evict from warm to make room
        while len(self.warm_pool) >= self.config.warm_capacity:
            warm_victim = self._select_victim(self.warm_pool, protected_ids=protected)
            self._evict_warm_to_cold(warm_victim)
        self._load_cold_to_warm(expert_id)

        # Evict from hot to make room
        while len(self.hot_pool) >= self.config.hot_capacity:
            hot_victim = self._select_victim(self.hot_pool, protected_ids=protected)
            self._evict_hot_to_warm(hot_victim)
        self._promote_warm_to_hot(expert_id)
        return self.hot_pool[expert_id]

    def get_tier_distribution(self) -> Dict[str, List[int]]:
        """Returns the current placement of all experts."""
        all_experts = set(range(self.config.num_experts))
        hot = sorted(list(self.hot_pool.keys()))
        warm = sorted(list(self.warm_pool.keys()))
        cold = sorted(list(all_experts - set(hot) - set(warm)))
        return {
            "hot_vram": hot,
            "warm_ram": warm,
            "cold_disk": cold
        }

    def get_memory_footprint(self) -> Dict[str, float]:
        """Calculates memory used in MB for each tier."""
        expert_bytes = 3 * self.config.hidden_dim * self.config.intermediate_dim * (
            2 if self.config.dtype == torch.float16 else 4
        )
        expert_mb = expert_bytes / (1024 * 1024)
        return {
            "hot_vram_mb": len(self.hot_pool) * expert_mb,
            "warm_ram_mb": len(self.warm_pool) * expert_mb,
            "cold_disk_mb": (self.config.num_experts - len(self.hot_pool) - len(self.warm_pool)) * expert_mb,
            "total_model_mb": self.config.num_experts * expert_mb,
            "vram_savings_percent": (1.0 - (len(self.hot_pool) / self.config.num_experts)) * 100.0
        }
