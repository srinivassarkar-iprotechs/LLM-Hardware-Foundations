# LLM Hardware Foundations
### What is what, why it matters, and how to decide on your own

---

## 0. The Mental Model First

Running an LLM locally is just **loading a very large file into fast memory and doing math on it repeatedly**.

Every decision — which model, which GPU, which quantization — comes down to:
1. Does it **fit** in memory?
2. How **fast** can the hardware do the math?
3. What is the **quality** tradeoff?

That's it. Everything below is an expansion of these three questions.

---

## 1. The Hardware Stack

```
┌─────────────────────────────────────────┐
│              Your Prompt                │
└────────────────┬────────────────────────┘
                 │
┌────────────────▼────────────────────────┐
│         CPU (Central Processing Unit)   │
│  - Runs the OS, Ollama, Python etc.     │
│  - Does inference if no GPU available   │
│  - Slow for LLMs (~2–15 tok/s)          │
│  YOUR SERVER: 4 cores                   │
└────────────────┬────────────────────────┘
                 │
┌────────────────▼────────────────────────┐
│         System RAM                      │
│  - Staging area for everything          │
│  - Models overflow here from VRAM       │
│  - Slow path if model doesn't fit GPU   │
│  YOUR SERVER: 16 GB (14 GB free)        │
└────────────────┬────────────────────────┘
                 │
┌────────────────▼────────────────────────┐
│         GPU (Graphics Processing Unit)  │
│  - Thousands of cores → parallel math   │
│  - Does inference fast (~20–60 tok/s)   │
│  YOUR SERVER: GTX 1050 Ti               │
└────────────────┬────────────────────────┘
                 │
┌────────────────▼────────────────────────┐
│         VRAM (Video RAM)                │
│  - GPU's own dedicated fast memory      │
│  - THE primary constraint for LLMs      │
│  - Model MUST fit here for GPU speed    │
│  YOUR SERVER: 4096 MiB (~4 GB)          │
└─────────────────────────────────────────┘
```

### Key insight
**VRAM is not RAM.** They are physically separate. If a model doesn't fit in VRAM, it spills into system RAM — and you lose 5–20x speed. This is the single most important thing to understand.

---

## 2. What is a Model, Actually?

A model is a file full of **numbers** (called weights or parameters).

- "7B model" = 7 billion numbers
- At full precision (FP16), each number = 2 bytes
- So 7B model at FP16 = **~14 GB**

That's why a 7B model doesn't fit on your 4 GB GPU at full precision. This is where quantization comes in.

---

## 3. Quantization — The Size/Quality Dial

Quantization = **rounding those numbers to use fewer bits**.

| Format | Bits per weight | 7B model size | Quality loss |
|--------|----------------|---------------|--------------|
| FP16   | 16 bits        | ~14 GB        | None (reference) |
| Q8     | 8 bits         | ~7 GB         | Negligible   |
| Q4_K_M | 4 bits        | ~4–5 GB       | Small, acceptable |
| Q3_K_M | 3 bits         | ~3 GB         | Noticeable   |
| Q2     | 2 bits         | ~2 GB         | Significant  |

**Q4_K_M is the standard default.** It's what Ollama pulls by default. The `_K_M` means it uses a smarter quantization method (k-quants) that preserves quality better than naive 4-bit.

### Rule of thumb for memory estimation
```
Model VRAM (GB) ≈ (Parameters in billions × bits per weight) / 8
```
Example: 7B model at Q4 = (7 × 4) / 8 = **3.5 GB**
Add ~0.5–1 GB for KV cache overhead → **~4–5 GB total**

---

## 4. KV Cache — The Hidden Memory Consumer

When you're having a long conversation, the model stores **past context** as a cache (called KV cache — Key-Value cache from the attention mechanism).

- Short context (2K tokens) → small overhead (~0.2 GB)
- Long context (32K tokens) → large overhead (~2–4 GB)

This is why a model that "fits" at 4K context can OOM at 32K context. Always account for this, not just model weights.

---

## 5. Parameters → Memory → Speed: The Full Picture

```
Parameters (B)  |  Q4 VRAM  |  Fits on your GPU?  |  Speed (GPU)
----------------|-----------|---------------------|---------------
0.5–1B          |  0.5–1 GB |  ✅ Easily           |  Very fast
1.5–3B          |  1–2 GB   |  ✅ Comfortable      |  Fast
3.8–4B          |  2–3 GB   |  ✅ Good fit         |  Good (~25 t/s)
7–8B            |  4–5 GB   |  ⚠️ Spills to RAM   |  Slow hybrid
13–14B          |  7–9 GB   |  ❌ CPU only         |  Very slow
70B             |  35–40 GB |  ❌ Need workstation  |  N/A
```

**Your card (4 GB VRAM): clean fit up to ~3.5B at Q4. Hybrid/slow above that.**

---

## 6. GPU Architecture Matters Too

Not all GPUs are equal even at the same VRAM. What matters:

| Spec | Why it matters |
|------|----------------|
| **Memory bandwidth** | How fast weights move from VRAM to compute cores. LLMs are bandwidth-bound, not compute-bound. |
| **Compute capability** | NVIDIA's version number. Determines what software features work. Your GTX 1050 Ti = 6.1 |
| **CUDA cores** | More = more parallel math, but matters less than bandwidth for inference |

Your GTX 1050 Ti vs a modern RTX 4060:
- Same 4 GB VRAM → same models fit
- 4060 has ~2x the memory bandwidth → ~2x faster inference
- 4060 has compute 8.9 vs your 6.1 → better software support

---

## 7. Compute Capability & Driver Requirements

NVIDIA assigns each GPU a **compute capability** number. It determines software compatibility.

```
GTX 1050 Ti  → Compute 6.1  → Needs driver ≥ 570 for Ollama
RTX 3060     → Compute 8.6  → Works with driver ≥ 550
RTX 4090     → Compute 8.9  → Works with driver ≥ 550
```

**This is exactly why you had to upgrade from 535 → 570.** Your card is compute 6.1, which falls in the bracket that Ollama requires 570+ for.

Check yours anytime:
```bash
nvidia-smi --query-gpu=compute_cap --format=csv,noheader
# → 6.1
```

---

## 8. CPU vs GPU Inference — When Each Happens

| Scenario | Where inference runs | Speed |
|----------|---------------------|-------|
| No GPU / no driver | CPU only | 2–10 t/s |
| Model > VRAM, spills | GPU + CPU hybrid | 5–15 t/s |
| Model fits in VRAM | GPU fully | 20–60 t/s |
| Apple Silicon | Unified (CPU+GPU shared) | 20–50 t/s |

Ollama handles the split automatically via `num_gpu` layers. You can see how many layers went to GPU:
```bash
ollama run phi3.5 --verbose
# Shows: layers GPU/CPU split
```

---

## 9. The Software Stack

```
Your prompt
    │
    ▼
Ollama  (model manager + API server)
    │   - Pulls GGUF models from registry
    │   - Exposes OpenAI-compatible API at :11434
    │   - Handles GPU/CPU layer splitting
    ▼
llama.cpp  (inference engine, C++)
    │   - Actually does the math
    │   - Uses CUDA for NVIDIA GPUs
    ▼
CUDA  (NVIDIA's GPU compute layer)
    │   - Driver-level, ships with nvidia-driver
    ▼
GPU hardware
```

You don't interact with llama.cpp or CUDA directly when using Ollama. But knowing this stack helps when things break.

---

## 10. Model Families — What's What

| Family | Made by | Known for |
|--------|---------|-----------|
| Llama  | Meta    | General purpose, widely supported |
| Qwen   | Alibaba | Strong coding, multilingual |
| Gemma  | Google  | Efficient, good at small sizes |
| Mistral| Mistral AI | Fast, edge-optimized |
| Phi    | Microsoft | Surprisingly capable at small sizes |
| DeepSeek | DeepSeek | Strong reasoning, large models |

All of these are available as GGUF quantized files that Ollama can pull. The naming convention:

```
qwen2.5-coder:7b-instruct-q4_K_M
│             │   │         │
│             │   │         └── Quantization level
│             │   └──────────── Fine-tune type (instruct = chat tuned)
│             └──────────────── Parameter count
└────────────────────────────── Model family + version
```

---

## 11. Tokens — The Unit of Everything

LLMs don't process words, they process **tokens** (roughly 0.75 words each).

- "Kubernetes" = 1 token
- "kubectl apply -f deployment.yaml" = ~7 tokens
- 1 page of text ≈ 500–750 tokens

**Tokens per second (t/s)** = inference speed
- < 5 t/s: painful, unusable for chat
- 5–15 t/s: usable but slow
- 15–30 t/s: good for chat
- 30+ t/s: fast, feels instant

**Context window** = how many tokens the model can "see" at once (prompt + history + output). A 4K context window = ~3000 words total. Larger context = more VRAM needed.

---

## 12. Decision Framework — How to Pick a Model

```
Step 1: How much VRAM do I have?
    │
    ├─ 4 GB  → Max ~3.5B at Q4 on GPU cleanly
    ├─ 8 GB  → Up to 7–8B on GPU cleanly
    ├─ 16 GB → Up to 13–14B on GPU cleanly
    └─ 24 GB → Up to 30B on GPU cleanly

Step 2: What's the task?
    │
    ├─ Coding/DevOps    → Qwen2.5-Coder or DeepSeek-Coder
    ├─ General chat     → Llama 3.x or Gemma
    ├─ Fast/lightweight → Phi or Mistral
    └─ Reasoning        → DeepSeek-R1 distills (need bigger GPU)

Step 3: Check quantization fits
    │
    └─ (Parameters × 4) / 8 + 1 GB overhead ≤ your VRAM?
       Yes → pull it. No → go smaller or use Q3.

Step 4: Verify GPU is being used
    └─ watch -n1 nvidia-smi while model loads
       VRAM should jump. If flat → CPU fallback, debug driver.
```

---

## 13. Your Server Quick Reference

```
GPU:        GTX 1050 Ti
VRAM:       4096 MiB (~4 GB, ~10 MiB used by display)
Compute:    6.1
Driver:     570.133.07 ✅ (meets Ollama requirement)
CUDA:       12.8
RAM:        16 GB (14 GB free)
CPU:        4 cores
Disk:       23 GB free ⚠️ (models eat 2–5 GB each, watch this)

Recommended models for this setup:
  - qwen2.5-coder:3b    (coding, fits cleanly, ~2 GB VRAM)
  - phi3.5              (general, best quality that fits, ~2.5 GB VRAM)
  - gemma3:4b           (general, near the limit, ~3 GB VRAM)
  - llama3.2:1b         (fastest, trivial VRAM, good for scripting)

What won't work well:
  - 7B models: spills into RAM, slow hybrid mode
  - 13B+: CPU only, very slow
  - Multiple models loaded at once: VRAM conflict
```

---

## 14. Useful Commands Cheatsheet

```bash
# Driver and GPU info
nvidia-smi
nvidia-smi --query-gpu=name,vram_total,compute_cap --format=csv

# Watch GPU live while model runs
watch -n1 nvidia-smi

# Ollama basics
ollama list                    # installed models
ollama pull phi3.5             # download a model
ollama run phi3.5              # run interactively
ollama run phi3.5 --verbose    # shows GPU layer count
ollama stop phi3.5             # unload from VRAM
ollama rm phi3.5               # delete model file
ollama ps                      # what's currently loaded

# Check how much disk Ollama models are using
du -sh ~/.ollama/models

# Point Ollama to a different disk (before starting service)
export OLLAMA_MODELS=/path/to/bigger/disk

# Use Ollama as an API (OpenAI-compatible)
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"phi3.5","messages":[{"role":"user","content":"hello"}]}'
```

---

## 15. Upgrade Path (When You Outgrow This)

```
Current: GTX 1050 Ti (4 GB) → 3–4B models
    │
    ▼
RTX 3060 (12 GB) ~₹18–22K used → 7–13B models cleanly
    │
    ▼
RTX 3090 (24 GB) ~₹50–60K used → up to 30B models
    │
    ▼
Dual 3090 (48 GB) → 70B models
```

The jump from 4 GB → 8 GB is the most impactful upgrade you can make for local LLMs. An RTX 3060 12 GB second-hand is the best value in the Indian market for this use case.

---

*Built for Slate | June 2026 | Based on GTX 1050 Ti + Ubuntu 20.04 setup*
