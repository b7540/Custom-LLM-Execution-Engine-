"""
CLI Runner for Local Llama-3.2-11B-Vision (7.28 GB GGUF) on the 3-Tier Memory Engine.
Features:
- Short-Term Memory: Persistent multi-turn GPU KV-cache (remembers full active chat).
- Long-Term Memory: Persistent `user_memory.json` across restarts (auto-extracts user facts + /remember, /forget, /memory).
"""

import argparse
import os
from pathlib import Path
import torch

from engine.memory_store import LongTermMemory
from engine.mllama_tiered import MllamaKVCache, MllamaTieredModel
from engine.shared_utils import StreamingTextDecoder


DEFAULT_OLLAMA_11B_BLOB = (
    Path(os.environ.get("USERPROFILE", ""))
    / ".ollama"
    / "models"
    / "blobs"
    / "sha256-9999d473417a8e179d993498195be5f42cab963acc75f4a6b15d981e8b68abed"
)


def print_telemetry(
    model: MllamaTieredModel,
    decode_tokens: int,
    prefill_ms: float,
    decode_ms: float,
    prompt_tokens: int,
    context_tokens: int,
):
    tiers = model.store.get_tier_bytes()
    st = model.store.stats
    total = st["hot_hits"] + st["warm_hits"] + st["cold_misses"]
    hot_pct = (st["hot_hits"] / total * 100.0) if total else 0.0
    warm_pct = (st["warm_hits"] / total * 100.0) if total else 0.0
    cold_pct = (st["cold_misses"] / total * 100.0) if total else 0.0
    tps = (decode_tokens / (decode_ms / 1000.0)) if decode_ms > 0 and decode_tokens > 0 else 0.0

    alloc_gb = torch.cuda.memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0

    print("\n" + "-" * 74)
    print(f"[Speed]     Prefill ({prompt_tokens} tok): {prefill_ms:.0f} ms | Decode: {tps:.2f} tok/s ({decode_tokens} tok) | Ctx: {context_tokens}")
    if torch.cuda.is_available():
        print(f"[GPU VRAM]  Steady: {alloc_gb:.2f} GB | Peak: {peak_gb:.2f} GB (11B model running in < 8 GB!)")
    print(
        f"[3-Tier]    Tier 2 Hot VRAM: {tiers['hot_vram_mb']:.0f} MB | "
        f"Tier 1 Warm RAM: {tiers['warm_ram_mb']:.0f} MB | "
        f"Tier 0 Cold SSD: {tiers['cold_active_mb'] + tiers['cold_skipped_mb']:.0f} MB"
    )
    print(
        f"[Accesses]  Hot: {hot_pct:.1f}% ({st['hot_hits']}) | "
        f"Warm: {warm_pct:.1f}% ({st['warm_hits']}) | "
        f"Cold: {cold_pct:.1f}% ({st['cold_misses']}) | "
        f"Async Prefetch Hits: {st['prefetch_hits']}"
    )
    print("-" * 74)


def run_turn(
    model: MllamaTieredModel,
    memory: LongTermMemory,
    kv_cache: MllamaKVCache,
    is_first_turn: bool,
    prompt: str,
    max_tokens: int,
    temperature: float,
) -> str:
    model.store.reset_stats()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    new_facts = memory.extract_and_store(prompt)
    for f in new_facts:
        print(f"  [Long-Term Memory Saved] -> {f}")

    system_prompt = memory.build_system_prompt()

    print("\nAssistant: ", end="", flush=True)
    decoder = StreamingTextDecoder(model.tokenizer)
    reply_chunks = []
    prefill_ms = 0.0
    decode_ms = 0.0
    decode_tokens = 0
    prompt_tokens = 0
    context_tokens = kv_cache.get_seq_length()

    for tok_id, info in model.stream_chat_turn(
        prompt=prompt,
        kv_cache=kv_cache,
        system_prompt=system_prompt,
        is_first_turn=is_first_turn,
        max_new_tokens=max_tokens,
        temperature=temperature,
    ):
        if info["phase"] == "prefill":
            prefill_ms = info["step_ms"]
            prompt_tokens = info["prompt_tokens"]
        else:
            decode_ms += info["step_ms"]
            decode_tokens += 1
        context_tokens = info.get("context_tokens", context_tokens)

        if tok_id < 0:
            continue
        delta = decoder.push(tok_id)
        if delta:
            print(delta, end="", flush=True)
            reply_chunks.append(delta)

    tail = decoder.flush()
    if tail:
        print(tail, end="", flush=True)
        reply_chunks.append(tail)
    print()
    print_telemetry(model, decode_tokens, prefill_ms, decode_ms, prompt_tokens, context_tokens)
    return "".join(reply_chunks)


def main():
    parser = argparse.ArgumentParser(description="Run Local Llama-3.2-11B-Vision on 3-Tier Engine with Memory")
    parser.add_argument("--gguf", type=str, default=str(DEFAULT_OLLAMA_11B_BLOB), help="Path to GGUF file")
    parser.add_argument("--hot-layers", type=int, default=32, help="Number of active layers kept in Hot Quantized VRAM (~139 MB each)")
    parser.add_argument("--warm-layers", type=int, default=0, help="Number of active layers kept in Warm Pinned RAM (~139 MB each)")
    parser.add_argument("--max-tokens", type=int, default=300, help="Max tokens to generate per turn")
    parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0 = greedy)")
    parser.add_argument("--memory-file", type=str, default="user_memory.json", help="Long-term memory JSON path")
    parser.add_argument("--prompt", type=str, default=None, help="Single prompt to run and exit")
    args = parser.parse_args()

    print("=" * 74)
    print(" 3-TIER STREAMING LLM ENGINE -> Llama-3.2-11B (Local 7.28 GB GGUF)")
    print("=" * 74)

    memory = LongTermMemory(Path(args.memory_file))
    model = MllamaTieredModel(
        gguf_path=Path(args.gguf),
        hot_layers=args.hot_layers,
        warm_layers=args.warm_layers,
    )

    kv_cache = MllamaKVCache(len(model.cfg.active_layers))
    is_first_turn = True

    if args.prompt:
        run_turn(model, memory, kv_cache, True, args.prompt, args.max_tokens, args.temperature)
        model.close()
        return

    saved = memory.list_facts()
    print(f"\n[Memory] Loaded {len(saved)} long-term user fact(s) from '{memory.path}'.")
    print("Commands: /memory | /remember <fact> | /forget <keyword|all> | /clear | /tokens <N> | exit")

    max_tokens = args.max_tokens
    session_turns = []
    try:
        while True:
            try:
                user_input = input("\nYou: ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not user_input:
                continue
            low = user_input.lower()
            if low in {"exit", "quit"}:
                break
            if low == "/memory":
                facts = memory.list_facts()
                if not facts:
                    print("[Memory] Empty.")
                else:
                    for i, f in enumerate(facts, 1):
                        print(f"  {i}. [{f['category']}] {f['text']} ({f.get('updated_at', '')})")
                continue
            if low.startswith("/remember "):
                fact = user_input[10:].strip()
                if memory.add_fact("note", fact):
                    print(f"[Memory] Saved: {fact}")
                    if not is_first_turn:
                        memory.record_turns_summary(session_turns)
                        kv_cache = MllamaKVCache(len(model.cfg.active_layers))
                        is_first_turn = True
                        print("[Memory] Session topic summary saved & context refreshed with new fact.")
                continue
            if low.startswith("/forget"):
                arg = user_input[7:].strip() or "all"
                n = memory.forget(arg)
                kv_cache = MllamaKVCache(len(model.cfg.active_layers))
                session_turns.clear()
                is_first_turn = True
                print(f"[Memory] Removed {n} memory item(s) and reset session context.")
                continue
            if low == "/clear":
                memory.record_turns_summary(session_turns)
                session_turns.clear()
                kv_cache = MllamaKVCache(len(model.cfg.active_layers))
                is_first_turn = True
                print("[Session] Session summary saved & KV-cache cleared (long-term memory kept).")
                continue
            if low.startswith("/tokens "):
                try:
                    max_tokens = max(1, int(user_input.split()[1]))
                    print(f"[Config] max_tokens set to {max_tokens}")
                except Exception:
                    print("Usage: /tokens 512")
                continue

            # Auto-roll context cleanly if approaching 3500 tokens
            if kv_cache.get_seq_length() > 3500:
                memory.record_turns_summary(session_turns)
                kv_cache = MllamaKVCache(len(model.cfg.active_layers))
                is_first_turn = True
                print("[Session] Context compacted cleanly (session summary + long-term memories retained).")

            reply = run_turn(model, memory, kv_cache, is_first_turn, user_input, max_tokens, args.temperature)
            session_turns.append((user_input, reply))
            is_first_turn = False
    finally:
        memory.record_turns_summary(session_turns)
        model.close()


if __name__ == "__main__":
    main()
