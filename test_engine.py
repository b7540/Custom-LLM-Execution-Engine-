"""
Verification tests for the 3-Tier Multi-Layer MoE Engine:
1. Enforces strict Hot VRAM and Warm RAM capacity invariants across evictions.
2. Verifies mathematical equivalence between full-sequence prefill and incremental KV-cached decode.
3. Exercises Lookahead Predictor + streaming generation on CUDA.
"""

import torch
from engine.olmoe_runtime import DynamicKVCache, OlmoeEngineModel, OlmoeModelConfig
from engine.tiered_moe_store import MultiLayerTieredStore, TieredStoreConfig


def test_tiered_capacity_and_kv_equivalence():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32  # Use fp32 for tight numerical equivalence check

    cfg = OlmoeModelConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=8,
        num_experts_per_tok=2,
        max_position_embeddings=128,
        dtype=dtype,
    )

    store_cfg = TieredStoreConfig(
        num_layers=cfg.num_hidden_layers,
        num_experts=cfg.num_experts,
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        hot_capacity=6,   # Force frequent Hot <-> Warm <-> Cold evictions (32 total experts, only 6 in VRAM)
        warm_capacity=8,
        device_hot=device,
        dtype=dtype,
        pin_memory=(device == "cuda"),
        enable_lookahead=True,
    )

    store = MultiLayerTieredStore(store_cfg)
    store.enable_synthetic_cold_pool()
    # Deterministic cold weights via fixed seed for reproducible comparison
    torch.manual_seed(42)
    cold_cache = {}
    for l in range(cfg.num_hidden_layers):
        for e in range(cfg.num_experts):
            cold_cache[(l, e)] = (
                torch.randn(cfg.intermediate_size, cfg.hidden_size, dtype=dtype) * 0.02,
                torch.randn(cfg.intermediate_size, cfg.hidden_size, dtype=dtype) * 0.02,
                torch.randn(cfg.hidden_size, cfg.intermediate_size, dtype=dtype) * 0.02,
            )

    # Patch _read_cold_tensors to return deterministic fixed weights across evictions
    def deterministic_read(key):
        g, u, d = cold_cache[key]
        g, u, d = g.clone(), u.clone(), d.clone()
        if device == "cuda":
            g, u, d = g.pin_memory(), u.pin_memory(), d.pin_memory()
        return (g, u, d)

    store._read_cold_tensors = deterministic_read
    store.prewarm_initial()

    assert len(store.hot_pool) <= store_cfg.hot_capacity
    assert len(store.warm_pool) <= store_cfg.warm_capacity

    model = OlmoeEngineModel(cfg, store).to(device)
    model.eval()

    # Compare full 6-token forward pass vs 5-token prefill + 1-token KV-cached decode
    tokens = torch.tensor([[10, 25, 42, 7, 99, 15]], dtype=torch.long, device=device)

    logits_full = model(tokens, kv_cache=None)

    kv = DynamicKVCache(cfg.num_hidden_layers, chunk_size=4)
    _ = model(tokens[:, :5], kv_cache=kv)
    logits_cached = model(tokens[:, 5:], kv_cache=kv)

    max_diff = (logits_full - logits_cached).abs().max().item()
    print(f"[Test] KV-Cache vs Full Forward Max Diff: {max_diff:.2e}")
    assert max_diff < 1e-4, f"KV cache mismatch: {max_diff}"

    # Verify capacity bounds were strictly respected even after heavy swapping
    assert len(store.hot_pool) <= store_cfg.hot_capacity, f"Hot pool overflow: {len(store.hot_pool)}"
    assert len(store.warm_pool) <= store_cfg.warm_capacity, f"Warm pool overflow: {len(store.warm_pool)}"

    # Verify streaming generation works end-to-end
    gen_tokens = [tok for tok, _ in model.stream_generate([10, 25, 42], max_new_tokens=6, temperature=0.0)]
    print(f"[Test] Generated {len(gen_tokens)} tokens: {gen_tokens}")
    assert len(gen_tokens) > 0

    mem = store.get_memory_summary()
    print(f"[Test] Stats: {store.stats}")
    print(f"[Test] Memory summary: {mem}")
    print("[Test] ALL CHECKS PASSED!")


if __name__ == "__main__":
    test_tiered_capacity_and_kv_equivalence()
