# Custom 3-Tier LLM Execution Engine

A Windows/CUDA/C++ **3-Tier MoE Execution Engine** built to run **Qwen3-30B-A3B (`Q3_K_M`, 13.70 GiB)** interactively inside **< 8 GB VRAM** (`~6.51 GB` peak VRAM) at **16.16 tok/s** decode on an 8 GB NVIDIA RTX 4060 Laptop GPU + Intel Core Ultra 9 185H.

It also includes tiered runtimes for **Llama-3.2-11B-Vision (`Mllama`)** and **OLMoE** (`run_mllama.py`, `run_llm.py`).

## Architecture

- **Tier 1 — Hot VRAM ([`qwen3moe_tiered.py`](engine/qwen3moe_tiered.py)):** Pins the shared trunk (`~721 MiB`: embeddings/norms/attention/routers/LM head, with `token_embd.weight` cached in RAM) and stores active quantized MoE experts in contiguous 32-slot VRAM slabs (`_gpu_slabs`) without expanding weights to FP16 in memory.
- **Tier 2 — Warm DDR5 RAM:** Holds disjoint overflow backup experts (`hot_pool ∩ warm_pool = ∅`) with buffer recycling (`_free_cpu_slots`).
- **Tier 3 — Cold NVMe SSD ([`gguf_loader.py`](engine/gguf_loader.py)):** Streams uncached expert slices directly from GGUF byte offsets without pinning the full 13.7 GiB file via `mmap`, accelerated by a persistent 6-worker Win32 `HANDLE` pread pool (`cpu_parallel_pread_batch`).
- **Predictive Intent & Branch-Tree Planner ([`cpu_planner.py`](engine/cpu_planner.py)):** Analyzes prompt intent into a hierarchical domain branch tree (`CODE`, `PROBLEM_SOLVING`, `CREATIVE`, `HINDI`, `GENERAL`), dynamically budgets VRAM and RAM headroom (`vram_safety_headroom_gb=0.65`, `ram_safety_headroom_gb=1.00`), and pre-stages probable experts before decode.
- **Custom CUDA & AVX2 Kernels:**
  - [`engine/cuda/quant_kernels.cu`](engine/cuda/quant_kernels.cu): Vectorized `Q8_1` / `__dp4a` kernels for `Q2_K`–`Q6_K`, fused QKV GEMV, in-place QK-Norm + NEOX RoPE, single-launch KV-append + online-softmax GQA decode, GPU-resident `slot_map` MoE indexing, and single-call Attention + Router execution (`launch_layer_attn_and_router_f16`).
  - [`engine/cpu/cpu_quant_avx2.cpp`](engine/cpu/cpu_quant_avx2.cpp): AVX2+FMA+OpenMP CPU evaluator (`cpu_moe_batch_f16`) that runs Warm/Cold missed experts in-place on system RAM while Hot experts execute on the GPU.

## Building Native Kernels (Windows x64)

From a Visual Studio x64 Native Tools environment (or after calling `vcvars64.bat`):

```cmd
:: 1. Build CUDA kernels (adjust -arch=sm_XX to match your GPU, e.g., sm_89 for RTX 40-series)
nvcc.exe -O3 -arch=sm_89 --shared -Xcompiler "/LD /O2" engine\cuda\quant_kernels.cu -o engine\cuda\quant_kernels_v5.dll

:: 2. Build CPU AVX2+FMA+OpenMP & parallel NVMe pread library
cl /O2 /LD /openmp /arch:AVX2 engine\cpu\cpu_quant_avx2.cpp /Fe:engine\cpu\cpu_quant_avx2.dll
```

## Downloading Weights & Running

```powershell
# Download Qwen3-30B-A3B GGUF (supports Q2_K, Q3_K_M, etc. with resume)
python download_30b.py --quant Q3_K_M

# Run Qwen3-30B-A3B interactive or single-prompt mode
python run_qwen3_30b.py --prompt "Write a concise Python function to check if a number is prime." --max-tokens 150

# Run Llama-3.2-11B-Vision (Mllama) tiered engine
python run_mllama.py --prompt "Explain how 3-tier offloading works."
```

## Verification Tests

```powershell
python test_engine.py
python test_qwen3moe.py
```
