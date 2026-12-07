"""
Dynamic MoE Layer:
Implements Sparse Mixture of Experts with tiered dynamic offloading.
Features:
- Gating / Router network selecting Top-K experts per token.
- Seamless forward execution across Hot, Warm, and Cold tiers via TieredExpertStore.
- Cache hit/miss logging for hardware efficiency verification.
"""

from typing import Dict, List, Tuple, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.config import EngineConfig
from engine.memory_tier import TieredExpertStore, MLPExpert


class DynamicMoELayer(nn.Module):
    """
    MoE Layer with dynamic tiered offloading.
    Instead of holding all experts in VRAM simultaneously, it queries TieredExpertStore
    to dynamically execute active experts on the hot device.
    """
    def __init__(self, config: EngineConfig, store: TieredExpertStore):
        super().__init__()
        self.config = config
        self.store = store
        
        # Gating network: maps hidden_dim -> num_experts
        # Kept permanently on the hot device (very small, typically < 1 MB)
        self.gate = nn.Linear(
            config.hidden_dim, 
            config.num_experts, 
            bias=False, 
            dtype=config.dtype
        ).to(config.device_hot)

    def forward(self, hidden_states: torch.Tensor, bias_experts: Optional[List[int]] = None) -> Tuple[torch.Tensor, Dict]:
        """
        Executes sparse MoE forward pass.
        
        Args:
            hidden_states: [batch_size, seq_len, hidden_dim]
            bias_experts: Optional list of predicted experts to emulate specialized token routing
        
        Returns:
            output: [batch_size, seq_len, hidden_dim]
            forward_stats: Execution stats including hit rates and latency
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        x_flat = hidden_states.view(-1, hidden_dim).to(self.config.device_hot)
        num_tokens = x_flat.shape[0]

        # Step 1: Compute gating logits
        logits = self.gate(x_flat)  # [num_tokens, num_experts]

        # If a bias/intent is active, simulate domain-specific routing
        # (reflecting how a trained MoE naturally routes domain queries)
        if bias_experts is not None:
            for eid in bias_experts:
                logits[:, eid] += 3.5

        # Softmax to get probability distribution
        weights = F.softmax(logits, dim=-1)
        topk_weights, topk_indices = torch.topk(weights, self.config.top_k, dim=-1)
        
        # Normalize topk weights so they sum to 1
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)

        # Output accumulator on the hot device
        final_output = torch.zeros_like(x_flat)

        # Step 2: Determine which unique experts were selected across all tokens
        unique_experts_selected = torch.unique(topk_indices).tolist()

        # Step 3: Route tokens to each selected expert
        for expert_id in unique_experts_selected:
            # Find tokens where this expert is part of top_k
            mask = (topk_indices == expert_id)
            token_indices, k_ranks = torch.where(mask)
            
            if token_indices.numel() == 0:
                continue

            # Fetch the expert module (guaranteed to be on device_hot)
            expert_module = self.store.acquire_expert(
                expert_id, 
                current_active_ids=unique_experts_selected
            )

            # Sub-batch of tokens for this expert
            expert_tokens = x_flat[token_indices]
            
            # Forward pass through SwiGLU expert
            expert_out = expert_module(expert_tokens)
            
            # Scale by routing weight
            scale = topk_weights[token_indices, k_ranks].unsqueeze(-1)
            scaled_out = expert_out * scale

            # Scatter-add to final output
            final_output.index_add_(0, token_indices, scaled_out)

        output = final_output.view(batch_size, seq_len, hidden_dim)

        forward_stats = {
            "num_tokens": num_tokens,
            "unique_experts_activated": unique_experts_selected,
            "hot_hits": self.store.stats["hot_hits"],
            "warm_hits": self.store.stats["warm_hits"],
            "cold_misses": self.store.stats["cold_misses"],
        }
        return output, forward_stats
