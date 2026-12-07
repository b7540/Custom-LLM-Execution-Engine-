"""
Interactive Simulation & Benchmark:
Demonstrates the 3-Tier Predictive MoE Offloading Engine.
Simulates a live multi-turn workload with diverse prompts:
Coding -> Math -> Hindi Story -> Creative Writing -> Surprise Fallback.
"""

import time
import torch
from engine.config import EngineConfig
from engine.memory_tier import TieredExpertStore
from engine.predictor import IntentPredictor
from engine.moe_layer import DynamicMoELayer


def print_banner(text: str):
    print("\n" + "=" * 70)
    print(f" {text}")
    print("=" * 70)


def print_status(store: TieredExpertStore):
    distribution = store.get_tier_distribution()
    footprint = store.get_memory_footprint()

    print("\n[Memory Tier Status]")
    print(f"  🔥 Tier 2 [Hot  - GPU VRAM] : Experts {distribution['hot_vram']} ({footprint['hot_vram_mb']:.1f} MB)")
    print(f"  ⚡ Tier 1 [Warm - Host RAM] : Experts {distribution['warm_ram']} ({footprint['warm_ram_mb']:.1f} MB)")
    print(f"  🧊 Tier 0 [Cold - SSD Disk] : Experts {distribution['cold_disk']} ({footprint['cold_disk_mb']:.1f} MB)")
    print(f"  📉 Total Model Size: {footprint['total_model_mb']:.1f} MB | VRAM Savings: {footprint['vram_savings_percent']:.1f}%")


def run_benchmark():
    print_banner("3-TIER PREDICTIVE MoE OFFLOADING ENGINE")
    
    # 1. Initialize Engine Configuration
    config = EngineConfig(
        num_experts=16,
        hidden_dim=1024,
        intermediate_dim=2816,
        hot_capacity=2,     # Only 2 experts allowed in VRAM!
        warm_capacity=6,    # 6 candidate experts staged in RAM
        dtype=torch.float32
    )

    print(f"• Total Experts Pool   : {config.num_experts}")
    print(f"• Max VRAM Concurrency : {config.hot_capacity} experts")
    print(f"• Staged RAM Capacity  : {config.warm_capacity} experts")
    print(f"• Device Hot           : {config.device_hot.upper()}")
    print(f"• Device Warm          : {config.device_warm.upper()}")

    # 2. Build Memory Store, Predictor, and MoE Layer
    store = TieredExpertStore(config)
    predictor = IntentPredictor()
    moe_layer = DynamicMoELayer(config, store)

    print_status(store)

    # 3. Test Queries across different domains
    queries = [
        ("Query 1 [Coding]", "Write a python function with def fibonacci(n): to optimize recursion with memoization dict"),
        ("Query 2 [Math]", "Calculate the eigenvalue and determinant of the matrix equation A * x = lambda * x"),
        ("Query 3 [Hindi]", "Ek sundar hindi kahani sunao jisme do sachhe dosto ki dosti aur vishwas ki baat ho"),
        ("Query 4 [Creative]", "Write a fictional fantasy story about a celestial traveler who visits dying stars"),
        ("Query 5 [Surprise Shift]", "Can you analyze this general historical fact about ancient empires?"),
    ]

    total_tokens_processed = 0

    for query_label, prompt in queries:
        print_banner(f"Processing {query_label}")
        print(f"Prompt: \"{prompt}\"")

        # Step 1: Predict required experts before token generation starts
        t_pred_start = time.perf_counter()
        prediction = predictor.predict(prompt)
        t_pred_ms = (time.perf_counter() - t_pred_start) * 1000

        print(f"\n[Predictor Dispatcher] (took {t_pred_ms:.3f} ms)")
        print(f"  • Detected Category : {prediction.category.upper()} (Confidence: {prediction.confidence*100:.1f}%)")
        print(f"  • Predicted Primary : Experts {prediction.primary_experts} -> Pre-warming to Hot VRAM")
        print(f"  • Predicted Backup  : Experts {prediction.backup_experts} -> Staging to Warm RAM")

        # Step 2: Proactive Prefetch
        t_prefetch_start = time.perf_counter()
        store.prefetch(prediction.primary_experts)
        t_prefetch_ms = (time.perf_counter() - t_prefetch_start) * 1000
        print(f"  • Prefetch Duration : {t_prefetch_ms:.2f} ms")

        print_status(store)

        # Step 3: Run Forward Pass (Simulating 8 tokens generated)
        seq_len = 8
        tokens = torch.randn(1, seq_len, config.hidden_dim, dtype=config.dtype)
        
        t_exec_start = time.perf_counter()
        output, stats = moe_layer(tokens, bias_experts=prediction.primary_experts)
        t_exec_ms = (time.perf_counter() - t_exec_start) * 1000

        total_tokens_processed += seq_len
        print(f"\n[Execution Summary]")
        print(f"  • Activated Experts : {stats['unique_experts_activated']}")
        print(f"  • Forward Pass Time : {t_exec_ms:.2f} ms ({seq_len / (t_exec_ms / 1000):.1f} tokens/sec)")
        print(f"  • Cumulative Hits   : Hot={store.stats['hot_hits']}, Warm={store.stats['warm_hits']}, Cold={store.stats['cold_misses']}")

    # 4. Final Performance Report
    print_banner("FINAL ENGINE PERFORMANCE REPORT")
    total_accesses = store.stats["hot_hits"] + store.stats["warm_hits"] + store.stats["cold_misses"]
    hot_hit_rate = (store.stats["hot_hits"] / total_accesses) * 100 if total_accesses > 0 else 0
    warm_hit_rate = (store.stats["warm_hits"] / total_accesses) * 100 if total_accesses > 0 else 0
    cold_miss_rate = (store.stats["cold_misses"] / total_accesses) * 100 if total_accesses > 0 else 0

    print(f"Total Token Steps Processed : {total_tokens_processed}")
    print(f"Total Expert Accesses       : {total_accesses}")
    print(f"🔥 Hot VRAM Hit Rate        : {hot_hit_rate:.1f}%  <-- Zero latency compute!")
    print(f"⚡ Warm RAM Hit Rate        : {warm_hit_rate:.1f}%  <-- Fast PCIe swap")
    print(f"🧊 Cold Disk Miss Rate       : {cold_miss_rate:.1f}%")
    print(f"⏱️ Total Swap Overhead Time : {store.stats['total_swap_time_ms']:.2f} ms")
    
    fp = store.get_memory_footprint()
    print(f"💾 VRAM Clutter Eliminated  : {fp['vram_savings_percent']:.1f}%")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
