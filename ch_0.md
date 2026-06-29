# LLM Foundations — Complete Reference
### From first principles to production decisions

---

## Part 0 — The One Mental Model

An LLM is a **mathematical function** that takes text in and predicts the most likely next token, repeatedly, until it decides to stop.

Everything — transformers, attention, VRAM, quantization, fine-tuning, RAG, agents — is just machinery built around this one loop:

```
Input tokens → giant matrix math → probability distribution → pick next token → repeat
```

If you understand what makes that loop fast, cheap, accurate, or broken, you understand everything.

---

## Part 1 — How LLMs Actually Work (No Fluff)

### 1.1 Tokens

LLMs don't read words. They read **tokens** — chunks of characters from a fixed vocabulary.

```
"kubectl apply -f deployment.yaml"
→ ["kube", "ctl", " apply", " -f", " deployment", ".", "yaml"]
→ [  k,      u,      b,       e,      c,       t,    l  ] (not exactly, but the idea)
```

- ~1 token ≈ 0.75 words (English)
- 1 page of text ≈ 500–750 tokens
- Tokenization varies by model — each model has its own tokenizer

**Why it matters:** Everything is measured in tokens. Speed (tok/s), context length, cost ($/1M tokens), memory usage. It's the fundamental unit.

### 1.2 The Transformer Architecture

Every modern LLM is a **Transformer**. The architecture has two key components:

```
Input tokens
    │
    ▼
┌─────────────────────────────┐
│   Embedding Layer           │  Converts token IDs → vectors (numbers)
└──────────────┬──────────────┘
               │
    ┌──────────▼──────────┐
    │   Transformer Block │  × N layers (e.g. 32 layers for 7B model)
    │  ┌───────────────┐  │
    │  │Self-Attention │  │  "Which other tokens should I pay attention to?"
    │  └───────┬───────┘  │
    │  ┌───────▼───────┐  │
    │  │  Feed Forward │  │  "What do I actually compute from that?"
    │  └───────────────┘  │
    └──────────┬──────────┘
               │  (repeated N times)
    ┌──────────▼──────────┐
    │   Output Layer      │  Converts vectors → probability over vocabulary
    └─────────────────────┘
               │
               ▼
         Next token
```

**Self-attention** is the key innovation. It lets every token look at every other token in context and decide what's relevant. This is why transformers handle long-range dependencies better than older RNNs.

### 1.3 Parameters (Weights)

Every connection in that network has a number — a **weight** or **parameter**. "7B model" = 7 billion such numbers.

During **training**, these weights get adjusted to minimize prediction error over trillions of tokens.

During **inference** (when you use the model), they're frozen. You're just loading them and doing matrix multiplications.

This is why inference is a **memory bandwidth problem**, not a compute problem. The GPU isn't doing creative math — it's repeatedly reading billions of numbers from memory and multiplying them. Whoever moves memory fastest, wins.

### 1.4 Context Window

The model can only "see" a fixed number of tokens at once — this is the **context window**.

```
[System prompt] [Conversation history] [Your new message] [Model's response]
└────────────────────────── context window ───────────────────────────────┘
```

- Old models: 2K–4K tokens
- Current models: 8K–128K tokens
- Some claim 1M+ tokens (with tradeoffs)

**What consumes the context window:**
- System prompt (instructions you give the model)
- All prior messages in the conversation
- Documents you paste in (RAG results, code, logs)
- The model's own output

When context fills up, either the model truncates early history or errors out.

### 1.5 The KV Cache

During generation, the model computes **Key** and **Value** matrices for every token in context. These are reused every time a new token is generated — so they're cached in VRAM.

```
KV cache size ≈ 2 × layers × heads × head_dim × context_length × bytes_per_element
```

For a 7B model at 4K context: ~0.5 GB
For a 7B model at 32K context: ~4 GB

This is why long conversations eat VRAM progressively. The model weights are fixed in size, but the KV cache grows with every token generated.

---

## Part 2 — The Hardware Stack (Complete)

### 2.1 Every Component and Its Role

```
┌─────────────────────────────────────────────────────────┐
│  STORAGE (SSD/HDD)                                      │
│  Model files live here (.gguf, .safetensors)            │
│  NVMe SSD: fast load times (~10s for 4B model)          │
│  HDD: slow, painful (60s+)                              │
│  Size: 4B model ~2–3 GB, 7B ~4–5 GB, 70B ~40 GB        │
└──────────────────────────┬──────────────────────────────┘
                           │ (model loaded into RAM at startup)
┌──────────────────────────▼──────────────────────────────┐
│  SYSTEM RAM                                             │
│  - Staging area: model weights sit here if no GPU fit   │
│  - KV cache overflows here in CPU inference             │
│  - OS + other processes consume 2–4 GB baseline         │
│  - Minimum for LLM work: 16 GB                          │
│  - Comfortable: 32 GB                                   │
└──────────────────────────┬──────────────────────────────┘
                           │
        ┌──────────────────┼──────────────────┐
        │                                     │
┌───────▼────────┐                  ┌─────────▼──────────┐
│  CPU           │                  │  GPU               │
│  - Orchestrates│                  │  - Parallel math   │
│  - CPU infer.  │                  │  - Fast for LLMs   │
│    if no GPU   │                  │  - CUDA (NVIDIA)   │
│  - 2–15 tok/s  │                  │  - 20–100+ tok/s   │
└───────┬────────┘                  └─────────┬──────────┘
        │                                     │
        │                           ┌─────────▼──────────┐
        │                           │  VRAM              │
        │                           │  - GPU's own RAM   │
        │                           │  - THE bottleneck  │
        │                           │  - Fast (900 GB/s+)│
        │                           │  - Model must fit  │
        │                           │  - 4–80 GB range   │
        └───────────────────────────┘
```

### 2.2 Why VRAM is the Constraint

VRAM bandwidth vs system RAM bandwidth:

| Memory | Bandwidth | Latency |
|--------|-----------|---------|
| NVMe SSD | ~7 GB/s | ms |
| DDR5 System RAM | ~50–100 GB/s | ns |
| GDDR6 VRAM (3090) | ~936 GB/s | ns |
| HBM (A100) | ~2 TB/s | ns |

LLM inference is bandwidth-bound. The GPU needs to read all model weights every single forward pass. Faster memory = faster inference. This is why VRAM bandwidth matters more than GPU compute (FLOPS) for inference.

### 2.3 CPU Inference — When and Why

CPU inference via llama.cpp works because modern CPUs have:
- AVX-512 instructions → vectorized math
- Large L3 cache
- Fast DDR5 bandwidth

Speeds:
- 4-core CPU, DDR4: 2–6 tok/s (your server, CPU-only)
- 16-core CPU, DDR5: 10–18 tok/s
- Still 3–10x slower than even a mid-range GPU

Use CPU inference when: no GPU available, or model is too large for VRAM but you need quality over speed.

### 2.4 Apple Silicon — Why It's Special

Apple M-series chips use **unified memory** — CPU and GPU share the same physical memory pool.

```
Traditional PC:                   Apple Silicon:
┌──────────┐  ┌──────────┐       ┌──────────────────────┐
│ 32GB RAM │  │ 24GB     │       │  64GB Unified Memory │
│ (CPU)    │  │ VRAM(GPU)│       │  (CPU + GPU share)   │
└──────────┘  └──────────┘       └──────────────────────┘
Total accessible for model: 24GB  Total accessible: 64GB
```

An M3 Max with 64 GB can run 70B models. A 64 GB DDR5 PC with 24 GB VRAM GPU cannot — the GPU can only see its 24 GB VRAM.

The tradeoff: Apple Silicon bandwidth (~400 GB/s) is slower than high-end NVIDIA VRAM (~900 GB/s). But the ability to use all memory as VRAM is a massive advantage for large models.

---

## Part 3 — Quantization (Deep)

### 3.1 Why It Exists

7B model at FP16 = 14 GB. Doesn't fit on most consumer GPUs.
7B model at Q4 = ~4 GB. Fits on an 8 GB GPU.

Quantization maps high-precision weights to lower precision. It's lossy compression for model weights.

### 3.2 The Precision Ladder

```
FP32  → 32 bits → 4 bytes/weight → Full precision, training
FP16  → 16 bits → 2 bytes/weight → Standard inference reference
BF16  → 16 bits → 2 bytes/weight → Better range than FP16, same size
Q8    →  8 bits → 1 byte/weight  → Near-lossless, ~2x smaller
Q6    →  6 bits → 0.75 bytes     → Good quality, smaller
Q5    →  5 bits → 0.625 bytes    → Good tradeoff
Q4    →  4 bits → 0.5 bytes      → Standard default, minor quality loss
Q3    →  3 bits → 0.375 bytes    → Noticeable degradation
Q2    →  2 bits → 0.25 bytes     → Poor quality, use only if desperate
```

### 3.3 The K-Quant Suffixes (What _K_M Means)

GGUF k-quants are smarter than naive quantization — they quantize different parts of the model differently based on sensitivity.

```
Q4_K_S  → Q4 k-quant, Small   → smallest, most aggressive
Q4_K_M  → Q4 k-quant, Medium  → standard, best balance ← USE THIS
Q4_K_L  → Q4 k-quant, Large   → higher quality, bigger file
Q5_K_M  → Q5 k-quant, Medium  → one step up in quality
```

**Default recommendation:** Always start with `Q4_K_M`. Only go lower if it doesn't fit. Only go higher if quality is noticeably bad.

### 3.4 Memory Estimation Formula

```
VRAM needed (GB) = (Parameters × bits_per_weight / 8) + KV_cache_overhead

KV cache overhead:
  - 2K  context → ~0.2 GB for 7B model
  - 8K  context → ~0.5 GB for 7B model
  - 32K context → ~2.0 GB for 7B model
  - 128K context → ~8.0 GB for 7B model
```

Examples:
```
3B  model, Q4_K_M, 4K ctx  = (3  × 4 / 8) + 0.2 = ~1.7 GB
7B  model, Q4_K_M, 4K ctx  = (7  × 4 / 8) + 0.3 = ~3.8 GB
13B model, Q4_K_M, 4K ctx  = (13 × 4 / 8) + 0.5 = ~7.0 GB
70B model, Q4_K_M, 4K ctx  = (70 × 4 / 8) + 2.0 = ~37.0 GB
```

---

## Part 4 — Model Architectures & Families

### 4.1 Dense vs MoE

**Dense models** — every parameter is used for every token:
```
Input → ALL 7B parameters active → Output
```

**Mixture of Experts (MoE)** — only a subset of parameters activate per token:
```
Input → Router → select 2 of 8 "expert" networks → Output
         ↑
    Only those experts run
```

MoE examples: Mixtral 8×7B, Llama 4 Scout, DeepSeek V3

Why MoE matters:
- Mixtral 8×7B has 47B total parameters but only activates ~13B per token
- Quality of a 47B model, compute cost of a 13B model
- BUT: all 47B parameters still need to be in memory (VRAM)
- So: lower compute requirement, same memory requirement

### 4.2 Model Families Cheatsheet

| Family | By | Strengths | When to use |
|--------|----|-----------|-------------|
| **Llama 3.x** | Meta | General purpose, widest tool support | Default choice, anything general |
| **Qwen 2.5 / 3** | Alibaba | Coding, math, multilingual | Code generation, DevOps scripts |
| **Qwen2.5-Coder** | Alibaba | Specialized coding | When you need best coding small model |
| **Gemma 3/4** | Google | Efficient, good at small sizes, multimodal | RAM-constrained, image+text |
| **Mistral / Mixtral** | Mistral AI | Fast, edge-optimized, MoE | Speed-sensitive, edge devices |
| **Phi-3/4** | Microsoft | Punches above weight at small sizes | When 3–4B needs to feel like 7B |
| **DeepSeek-R1** | DeepSeek | Reasoning, math, coding | Complex reasoning tasks, need big GPU |
| **DeepSeek-Coder** | DeepSeek | Coding | Coding, need big GPU for best version |
| **Gemma 4 E4B** | Google | Best multimodal under 16 GB | Image + text, tight memory |

### 4.3 Instruct vs Base Models

**Base model** — trained on raw text, predicts next token. Not chat-tuned.
```
Prompt: "The capital of France"
Base:   "is Paris, located in..."  ← just continues text
```

**Instruct model** — fine-tuned on instruction-following datasets (RLHF, DPO):
```
Prompt: "What is the capital of France?"
Instruct: "The capital of France is Paris."  ← follows instructions
```

**Always use instruct variants** for chat, coding assistance, and Q&A. Base models are for researchers building on top.

Common suffixes in model names:
- `-instruct` → instruction-tuned
- `-chat` → chat-tuned (similar)
- `-it` → instruction-tuned (Google's naming)
- no suffix → base model

---

## Part 5 — File Formats

### 5.1 GGUF (What Ollama Uses)

**GGUF** = GPT-Generated Unified Format. Single file containing:
- Model weights (quantized)
- Tokenizer
- Model config
- Metadata

Created by llama.cpp project. The standard for local CPU/GPU inference.

```bash
# GGUF file naming convention:
model-name-Q4_K_M.gguf
│           └── quantization
└── model name
```

### 5.2 Safetensors (What HuggingFace Uses)

Used by the HuggingFace ecosystem (transformers, vLLM, etc.). Multiple files per model. FP16 or BF16 — no quantization built in. Converted to GGUF for llama.cpp/Ollama use.

### 5.3 Where Models Come From

```
HuggingFace (huggingface.co)
  └── Original source. Safetensors format. Researchers publish here.

Ollama Registry (ollama.com/library)
  └── Pre-quantized GGUF. One command to pull. Curated popular models.

TheBloke / bartowski (HuggingFace users)
  └── Community members who quantize models to GGUF and upload.
      If Ollama doesn't have a model, check these.
```

---

## Part 6 — The Inference Stack

### 6.1 llama.cpp

The foundation of local LLM inference. C++ library that:
- Loads GGUF files
- Runs inference on CPU, NVIDIA GPU (CUDA), AMD GPU (ROCm), Apple (Metal)
- Handles quantization-aware matrix math
- Most other tools (Ollama, LM Studio, Jan) wrap this

### 6.2 Ollama

CLI tool + model manager + API server. The easiest way to run local LLMs.

```
Architecture:
┌─────────────────────────┐
│  Ollama CLI / API       │  ← you interact here
│  localhost:11434        │
└──────────┬──────────────┘
           │
┌──────────▼──────────────┐
│  Ollama daemon          │  ← manages model loading/unloading
└──────────┬──────────────┘
           │
┌──────────▼──────────────┐
│  llama.cpp backend      │  ← actually runs the model
└─────────────────────────┘
```

OpenAI-compatible API — drop-in replacement for GPT calls:
```bash
curl http://localhost:11434/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"phi3.5","messages":[{"role":"user","content":"hello"}]}'
```

### 6.3 vLLM

Production-grade inference server. Used when you need:
- High throughput (many users hitting same model)
- PagedAttention (efficient KV cache for concurrent requests)
- Tensor parallelism (split model across multiple GPUs)

Requires more VRAM than Ollama (keeps more context loaded). Not for local/single-user use. For when you're deploying a model as a service.

### 6.4 Other Tools

| Tool | Use case |
|------|----------|
| LM Studio | GUI for local LLMs, good for non-terminal users |
| Jan | Open source LM Studio alternative |
| Open WebUI | ChatGPT-like UI that wraps Ollama |
| text-generation-webui | Advanced UI, more model format support |
| llama-server | llama.cpp's built-in HTTP server, minimal |

---

## Part 7 — Training vs Inference vs Fine-tuning

### 7.1 Pre-training

Training from scratch on trillions of tokens. Done by Meta, Google, Alibaba etc.
- Costs: $1M–$100M+
- Hardware: thousands of H100s
- Duration: weeks to months
- Result: base model

You will never do this. Just know it exists.

### 7.2 Fine-tuning

Taking a pre-trained model and training further on a smaller, specific dataset.

**Full fine-tuning** — update all weights. Needs same hardware as pre-training at scale.

**LoRA (Low-Rank Adaptation)** — freeze most weights, train small "adapter" matrices:
```
Original weight matrix W  +  small trainable matrices A × B
                              └── this is what LoRA trains
```
- 10–100x less memory than full fine-tuning
- Can be done on a single 24 GB GPU for 7B models
- The adapter is a small separate file, can be merged or used alongside base model

**QLoRA** — LoRA on a quantized base model. Can fine-tune 7B models on an 8 GB GPU.

### 7.3 Inference

Running a trained (or fine-tuned) model to generate outputs. What you're doing with Ollama. No weight updates. Read-only.

### 7.4 RLHF / DPO / Alignment

After pre-training, models are aligned to be helpful and safe:
- **RLHF** (Reinforcement Learning from Human Feedback): humans rate outputs, model learns to produce preferred outputs
- **DPO** (Direct Preference Optimization): more stable alternative to RLHF
- Result: instruct/chat models

---

## Part 8 — RAG (Retrieval Augmented Generation)

The standard pattern for giving a model access to your own data without fine-tuning.

```
Your documents
      │
      ▼
┌─────────────┐
│  Embedding  │  Convert text chunks → vectors (numbers representing meaning)
│  Model      │
└──────┬──────┘
       │
       ▼
┌─────────────┐
│  Vector DB  │  Store vectors (Chroma, Pinecone, pgvector, Weaviate)
│  (index)    │
└──────┬──────┘
       │
       │  At query time:
       │
User query → embed query → find similar vectors → retrieve text chunks
                                                          │
                                                          ▼
                                              Stuff into LLM context
                                              + "Answer based on this:"
                                                          │
                                                          ▼
                                                    LLM answers
```

**When to use RAG vs fine-tuning:**
- RAG: your data changes frequently, need citations, want to add knowledge
- Fine-tuning: you want to change the model's behavior/style/format, data is stable

### 8.1 Embedding Models

Separate small models that convert text → vectors. Not generation models.

```
"kubectl apply deploys manifests" → [0.23, -0.87, 0.45, ... 768 numbers]
"apply kubernetes configuration"  → [0.24, -0.85, 0.44, ... similar!]
"how to bake bread"               → [0.91, 0.12, -0.33, ... very different]
```

Popular embedding models: `nomic-embed-text`, `mxbai-embed-large`, `text-embedding-3-small` (OpenAI API)

Run locally via Ollama:
```bash
ollama pull nomic-embed-text
```

---

## Part 9 — Agents & Tool Use

### 9.1 What an Agent Is

A loop where the LLM decides what to do, does it, observes the result, and decides again:

```
User goal
    │
    ▼
LLM thinks → decides to call a tool (search, run code, read file)
    │
    ▼
Tool executes → result returned to LLM context
    │
    ▼
LLM thinks again → calls another tool OR produces final answer
    │
    ▼
Answer to user
```

### 9.2 Tool / Function Calling

Models trained to output structured JSON specifying which tool to call and with what arguments:

```json
{
  "tool": "bash",
  "arguments": {
    "command": "kubectl get pods -n production"
  }
}
```

The calling application parses this, runs the command, returns output to the model. The model reads output and continues.

### 9.3 Context Window is the Limiting Factor for Agents

Long agentic tasks accumulate many tool calls + results in context. Eventually:
- Context fills up → model truncates or errors
- Performance degrades with very long contexts (attention over very long sequences is harder)

This is why 128K context models matter for agents.

---

## Part 10 — Cloud vs Local Decision Framework

```
Use cloud API (OpenAI / Anthropic / Google) when:
  ├── Need frontier model quality (GPT-4o, Claude 3.5 Sonnet)
  ├── Occasional use (API cost < hardware cost)
  ├── Need largest context windows (200K+)
  ├── Building a product serving many users
  └── Don't want to manage infrastructure

Use local (Ollama + GPU) when:
  ├── Sensitive data (code, customer data, credentials)
  ├── High volume (API costs become significant)
  ├── Offline requirement
  ├── Need to customize model behavior (fine-tuning)
  ├── Low latency requirement (no network hop)
  └── Lab / learning / experimentation
```

---

## Part 11 — GPU Ecosystem

### 11.1 NVIDIA (Best for LLMs)

- CUDA: the compute platform everything is built for first
- cuDNN, cuBLAS: optimized math libraries
- Tensor Cores: specialized hardware for matrix math (Ampere/Ada/Hopper generations)
- NVLink: connects multiple GPUs with high bandwidth

Consumer line (GeForce RTX) for local inference:
```
RTX 4060      8GB   → 7B models
RTX 4060 Ti  16GB   → 13B models  
RTX 4070     12GB   → 7–13B models
RTX 4090     24GB   → 30B models
RTX 3090     24GB   → 30B models (older, great used value)
```

Data center (for actual production):
```
A10G    24GB   → entry cloud inference
A100    40/80GB → training + large inference
H100    80GB   → frontier training + inference
H200   141GB   → latest, massive
```

### 11.2 AMD (Viable, More Friction)

- ROCm: AMD's CUDA equivalent, improving but behind CUDA ecosystem
- RX 7900 XTX: 24 GB, competitive with RTX 3090 for LLM inference
- Setup is harder, less community support, some models have issues
- Viable on Linux. Painful on Windows.

### 11.3 Intel Arc (Emerging)

- OneAPI / SYCL: compute platform
- Arc A770: 16 GB, works with llama.cpp via SYCL
- Not mainstream yet, community is small

### 11.4 Compute Capability (NVIDIA)

NVIDIA's version number for GPU features. Determines software compatibility.

```
Pascal    (10xx series): 6.0–6.2  → needs driver 570+ for Ollama
Turing    (16xx, 20xx):  7.5      → driver 550+
Ampere    (30xx):        8.6      → driver 550+
Ada       (40xx):        8.9      → driver 550+
Hopper    (H100):        9.0      → driver 550+
```

Check yours: `nvidia-smi --query-gpu=compute_cap --format=csv,noheader`

---

## Part 12 — Memory Across the Stack (Hierarchy)

```
Fastest ←──────────────────────────────────────────────────────────────→ Slowest

L1/L2 Cache   L3 Cache    VRAM         System RAM    NVMe SSD    HDD
(MB, on chip) (MB, CPU)   (4–80 GB)    (16–512 GB)   (TB)        (TB)
~1–5 ns       ~10 ns      ~100 ns      ~100–300 ns   ~100 µs     ~10 ms
~5+ TB/s      ~1 TB/s     ~300–900 GB/s ~50–100 GB/s  ~7 GB/s    ~0.2 GB/s
```

For LLM inference, the relevant tiers are VRAM and System RAM. If the model fits in VRAM, you're reading at 300–900 GB/s. If it spills to RAM, you drop to 50–100 GB/s. That's the 5–20x slowdown.

---

## Part 13 — Benchmarks — What They Mean

### Common benchmarks you'll see cited:

| Benchmark | Tests |
|-----------|-------|
| MMLU | Academic knowledge across 57 subjects |
| HumanEval | Python code generation |
| GSM8K | Grade school math word problems |
| MATH | Competition-level math |
| HellaSwag | Commonsense reasoning |
| ARC | Science questions |
| TruthfulQA | Tendency to hallucinate |
| MT-Bench | Multi-turn conversation quality |

### What they don't tell you:
- How the model performs on YOUR specific task
- Latency and throughput on your hardware
- Whether it follows your specific instruction style
- Behavior on edge cases in your domain

**Always run your own eval.** Pick 10–20 representative prompts from your actual use case. Run them on candidate models. That beats any benchmark for your specific use case.

---

## Part 14 — The Economics

### Local hardware:
```
RTX 4060 (8 GB):  ~₹30K new, ~₹18K used
RTX 3090 (24 GB): ~₹55K used
Electricity:      ~₹5–15/month for light use
API equivalent:   Replaces ₹2000–8000/month in API costs depending on volume
Breakeven:        3–12 months at moderate use
```

### Cloud API pricing (approximate, June 2026):
```
GPT-4o:              ~$5/M input tokens, ~$15/M output tokens
Claude 3.5 Sonnet:   ~$3/M input, ~$15/M output
Gemini 1.5 Pro:      ~$3.5/M input, ~$10.5/M output
Local (your hardware): $0/token after hardware cost
```

At 1M tokens/day, cloud costs $3–15/day = ₹90–450/day. A 3090 pays for itself in 2–4 months at that volume.

---

## Part 15 — Decision Framework: Any Situation

### What GPU do I need?

```
Model size target → VRAM needed (Q4_K_M)
3–4B  → 2–3 GB  → any modern GPU (GTX 1060 6GB+)
7–8B  → 4–5 GB  → RTX 3060 8GB, 4060, etc.
13B   → 7–9 GB  → RTX 3060 12GB, 4070
30B   → 18–20GB → RTX 3090/4090 (24GB)
70B   → 35–40GB → dual 3090, A100, or Apple M3 Max 128GB
```

### Which model should I run?

```
1. What's the task?
   ├─ Coding/DevOps → Qwen2.5-Coder or DeepSeek-Coder
   ├─ General chat  → Llama 3.1/3.2 Instruct
   ├─ Reasoning     → DeepSeek-R1-Distill (smaller distills run on consumer GPU)
   └─ Lightweight   → Phi-3.5-mini or Gemma 3 4B

2. What VRAM do I have?
   └─ Max param count = (VRAM_GB - 1) × 2 at Q4_K_M

3. Is there a quantized version in Ollama?
   └─ ollama search <model-name>

4. Pull and test with 5 real prompts from your use case.
```

### Is my GPU actually being used?

```bash
# Watch this while running a model
watch -n1 nvidia-smi

# GPU being used: VRAM jumps when model loads, GPU-Util > 0% during generation
# CPU fallback: VRAM stays flat, CPU cores spike instead
```

---

## Part 16 — Glossary

| Term | Meaning |
|------|---------|
| **Parameter / Weight** | A number in the model. 7B model = 7 billion of these |
| **Token** | Basic unit of text. ~0.75 words |
| **Context window** | Max tokens model can process at once |
| **KV cache** | Cached attention states, grows with context length |
| **Quantization** | Reducing weight precision to save memory |
| **GGUF** | File format for quantized models (Ollama uses this) |
| **Inference** | Running the model to generate output. Read-only. |
| **Fine-tuning** | Training further on specific data |
| **LoRA** | Efficient fine-tuning method. Trains small adapter layers |
| **RAG** | Retrieving relevant documents to add to context before generating |
| **Embedding** | Converting text to a vector (list of numbers) representing meaning |
| **Vector DB** | Database for storing and searching embeddings |
| **VRAM** | GPU's dedicated fast memory. Primary LLM constraint |
| **Compute capability** | NVIDIA's GPU feature version number |
| **CUDA** | NVIDIA's GPU compute platform |
| **Tensor Core** | Specialized GPU hardware for matrix math |
| **MoE** | Mixture of Experts. Only activates subset of params per token |
| **tok/s** | Tokens per second. Inference speed metric |
| **Perplexity** | Measure of how "confused" a model is. Lower = better |
| **RLHF** | Training method using human preference feedback |
| **DPO** | Simpler alternative to RLHF for alignment |
| **Instruct model** | Base model fine-tuned to follow instructions |
| **Temperature** | Controls randomness. 0 = deterministic, 1+ = creative |
| **Top-p / Top-k** | Sampling parameters that control output diversity |
| **System prompt** | Instructions given to the model before the conversation |
| **vLLM** | High-throughput inference server for production |
| **Ollama** | Local model manager + inference server |
| **llama.cpp** | The C++ inference engine most tools are built on |

---

*Complete LLM Foundations | Built for Slate | June 2026*
*Covers: hardware, architecture, quantization, model families, inference stack,*
*training, RAG, agents, GPU ecosystem, benchmarks, economics, decision frameworks*
