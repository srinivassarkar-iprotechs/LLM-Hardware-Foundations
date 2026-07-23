# Understanding LLMs: From Transformers to LoRA

*A dual-layer guide — plain English first, technical detail right after — for anyone who wants to actually get how modern language models work.*

If you've been around LLMs long enough — running Ollama on a home GPU box, tuning quantization levels, or just reading model cards — you've hit these ten terms over and over. This post walks through each one twice: once as if you're explaining it to a smart friend over coffee, and once as if you're explaining it to another engineer.

---

## 1. Transformers

**Layman:** A transformer is the architecture — the blueprint — behind almost every modern AI language model (GPT, Claude, LLaMA, Mistral, all of them). Before transformers, models read text one word at a time, left to right, like reading a book with a flashlight — you could only see one word at a time and had to remember everything before it. Transformers instead look at the *entire* sentence (or document) all at once and figure out how every word relates to every other word simultaneously. That "look at everything together" trick is what made models suddenly get dramatically better around 2017.

**Technical:** The transformer, introduced in *"Attention Is All You Need"* (Vaswani et al., 2017), replaced recurrence (RNNs/LSTMs) with a purely attention-based architecture. It consists of stacked encoder and/or decoder blocks, each containing multi-head self-attention followed by a position-wise feed-forward network, with residual connections and layer normalization around each sub-block. Decoder-only transformers (the GPT family, LLaMA, etc.) are what power most modern chat models — they process the full input in parallel during training (unlike RNNs, which are sequential), which is what makes transformers so parallelizable on GPUs and why they scale so well.

---

## 2. Attention

**Layman:** Attention is the mechanism that lets the model decide *what to focus on* when interpreting a word. Take the sentence: "The trophy didn't fit in the suitcase because **it** was too big." What does "it" refer to — the trophy or the suitcase? Attention lets the model weigh every other word in the sentence and decide, "in this context, 'it' is mostly pointing back at 'trophy.'" It's the model's way of building context and resolving ambiguity, the same way you naturally do when reading.

**Technical:** Self-attention computes, for each token, a weighted sum over all other tokens' value vectors, where the weights come from the similarity (dot product) between the token's query vector and every other token's key vector, scaled and passed through softmax:

`Attention(Q, K, V) = softmax(QKᵀ / √d_k) · V`

"Multi-head" attention runs several of these attention operations in parallel with different learned projections, letting different heads specialize (e.g., one head tracks syntax, another tracks coreference like the trophy/suitcase example). Causal (masked) self-attention, used in decoder-only models, prevents a token from attending to future tokens — this is what makes autoregressive generation possible.

---

## 3. Tokens

**Layman:** Models don't read in whole words — they break text into smaller chunks called tokens. Sometimes a token is a whole word ("cat"), sometimes it's a piece of a word ("token" → "tok" + "en"), and sometimes it's a punctuation mark. When you hear "this model has a 128k token context," tokens are the unit being counted — not words, not characters. As a rough rule of thumb, 1 token ≈ ¾ of an English word.

**Technical:** Tokenization converts raw text into a sequence of integer IDs from a fixed vocabulary, using algorithms like Byte-Pair Encoding (BPE), WordPiece, or SentencePiece/Unigram. These build the vocabulary by iteratively merging the most frequent adjacent character/byte pairs in a training corpus, balancing vocabulary size against sequence length. Every model has a fixed tokenizer baked in at pretraining time — you can't swap it later without retraining embeddings, which is why token counts (and therefore costs and context limits) vary between model families for identical text.

---

## 4. Embeddings

**Layman:** An embedding is how a model turns a word or token into numbers it can actually do math with. Each token gets converted into a long list of numbers (a vector) that captures its *meaning* — and the clever part is that words with similar meanings end up with similar number-lists. "King" and "queen" will be numerically close to each other; "king" and "banana" won't be. This is what lets the model reason about relationships between concepts mathematically instead of just matching text.

**Technical:** An embedding is a learned dense vector representation, typically hundreds to thousands of dimensions (e.g., 768, 4096), produced by an embedding lookup table (an `nn.Embedding` layer) mapping each token ID to a trainable vector. These vectors are learned jointly with the rest of the model during pretraining, such that geometric relationships in the vector space (cosine similarity, and even vector arithmetic like king − man + woman ≈ queen in classic word2vec-style embeddings) encode semantic relationships. Positional information is then added (via learned positional embeddings or rotary embeddings like RoPE) since raw self-attention has no inherent sense of word order.

---

## 5. Context Windows

**Layman:** The context window is the model's short-term memory — the maximum amount of text (measured in tokens) it can "see" at once when generating a response. If a conversation or document goes beyond that limit, the oldest parts get pushed out and the model literally can't see them anymore, the same way you'd forget the start of a very long phone call. A bigger context window means the model can hold more of a codebase, document, or conversation in mind at once.

**Technical:** The context window is bounded by the sequence length the model was trained (or later extended) to handle, and it has real computational cost: vanilla self-attention scales O(n²) in sequence length n, since every token attends to every other token. Extending context windows relies on techniques like RoPE scaling/interpolation, ALiBi, sliding-window attention, or sparse/linear attention variants to keep compute and memory tractable at longer lengths. Everything within the window — system prompt, conversation history, retrieved documents, and the model's own generated output — competes for the same finite token budget.

---

## 6. Temperature

**Layman:** Temperature controls how "creative" or "predictable" the model's output is. At the end of generating each word, the model actually has a whole ranked list of candidate next-words with probabilities attached. Low temperature (like 0.1) makes it almost always pick the most likely word — safe, focused, sometimes repetitive. High temperature (like 1.2) makes it more willing to pick less-likely words — more creative and varied, but riskier and more prone to going off the rails.

**Technical:** Temperature (T) rescales the logits before the softmax that produces the next-token probability distribution: `softmax(logits / T)`. As T → 0, the distribution sharpens toward a one-hot argmax (deterministic, greedy-like decoding); as T increases, the distribution flattens, increasing the probability mass assigned to lower-probability tokens and raising output entropy/variance. Temperature is applied purely at sampling time — it doesn't change the model's underlying weights or its "understanding," just how randomly it samples from what it already computed.

---

## 7. Top-p (Nucleus Sampling)

**Layman:** Top-p is a companion dial to temperature that also controls randomness, but differently. Instead of adjusting *how* spread out the probabilities are, top-p says: "only consider the smallest group of words whose probabilities add up to p% (say, 90%), and ignore everything else, no matter how creative I'm feeling." It's a way of cutting off the really unlikely, nonsensical options entirely, while still allowing variety among the plausible ones.

**Technical:** Top-p (nucleus) sampling dynamically truncates the candidate pool to the smallest set of tokens whose cumulative probability mass exceeds threshold p, then renormalizes and samples only from that "nucleus." Unlike top-k (which fixes the candidate count regardless of the shape of the distribution), top-p adapts to the distribution's shape at each step — a peaked distribution yields a small nucleus, a flat one yields a large nucleus. In practice, temperature and top-p are combined: temperature first reshapes the distribution's sharpness, top-p then truncates its tail, giving fine control over output diversity vs. coherence.

---

## 8. Quantization

**Layman:** Quantization is how you shrink a model to make it run faster and fit on smaller hardware, by storing its internal numbers with less precision. A model's "knowledge" is stored as billions of decimal numbers (weights). Normally each of those numbers takes up a lot of memory (16 bits). Quantization rounds those numbers down to fewer bits (like 4 bits) — similar to compressing a high-res photo into a smaller file. You lose a tiny bit of quality, but the file becomes dramatically smaller and faster to run — which is exactly why you can run a multi-billion-parameter model on a GTX 1050 Ti instead of needing a data-center GPU.

**Technical:** Quantization reduces the numerical precision of model weights (and sometimes activations) from the original training precision (typically FP16/BF16, 16 bits) down to lower-bit representations — INT8, INT4, or non-uniform formats like GGUF's Q4_K_M. This is done by mapping the continuous range of weight values to a smaller discrete set, usually via scale/zero-point quantization per tensor or per block, with more sophisticated schemes (like the K-quants in GGUF) using mixed precision across different weight groups to preserve accuracy where it matters most. The tradeoff is a well-studied curve: 8-bit quantization is often near-lossless, 4-bit is usually a good sweet spot for local inference (which lines up with your own Q4_K_M setup for the 3–4B models on Ollama), and going below that starts to noticeably degrade output quality, especially reasoning-heavy tasks.

---

## 9. GGUF

**Layman:** GGUF is a file format — think of it like `.mp3` for audio, but for quantized language models. It's the standard format used by `llama.cpp` and tools built on it (including Ollama) to package a quantized model into a single file that's efficient to load and run on regular consumer hardware (CPU or modest GPU), without needing the massive frameworks used to originally train the model.

**Technical:** GGUF (GPT-Generated Unified Format) is the successor to the earlier GGML format, designed by the `llama.cpp` project. It's a binary container format that bundles model weights, tokenizer data, and metadata (architecture, hyperparameters, chat template) into a single self-describing file, enabling memory-mapped loading and fast inference across CPU/GPU backends without external config files. It supports the full range of quantization schemes (Q2 through Q8, plus K-quant variants like Q4_K_M, Q5_K_S, etc.), which is why you see so many differently-suffixed GGUF files for the same base model — each is a different quantization tradeoff of size vs. fidelity, all wrapped in the same portable format.

---

## 10. LoRA

**Layman:** LoRA (Low-Rank Adaptation) is a cheap, efficient way to fine-tune a huge model without retraining the whole thing. Instead of adjusting all of a model's billions of parameters (expensive, slow, needs huge GPUs), LoRA freezes the original model completely and trains a small set of new "add-on" parameters that sit alongside it, nudging its behavior toward your specific task or dataset. It's like giving an expert a small, focused refresher course instead of sending them back through their entire original education.

**Technical:** LoRA works by freezing the pretrained weight matrices and injecting trainable low-rank decomposition matrices (A and B) alongside them, such that the effective weight update is `ΔW = B·A`, where A and B have a much smaller rank r than the original matrix dimensions. Only A and B are trained; the original weights W stay frozen. This cuts trainable parameters by orders of magnitude (often <1% of the full model), dramatically reducing GPU memory and compute needed for fine-tuning, while the resulting LoRA adapter is a small file that can be merged into the base model or swapped in/out at inference time — which is why you'll often see multiple LoRA adapters distributed separately from a single base model, each specializing it for a different task.

---

## Why This All Fits Together

Put end to end, this is roughly the pipeline: text gets broken into **tokens**, each token becomes an **embedding**, the **transformer** architecture processes those embeddings using **attention** to build context across the whole sequence (up to the limit of the **context window**), and at generation time, **temperature** and **top-p** control how the model samples its next token from its predicted probabilities. Separately, **quantization** and formats like **GGUF** are about *deploying* that model efficiently, and **LoRA** is about *customizing* it efficiently — both are answers to the same underlying problem: full-precision, fully fine-tuned models are expensive, so the ecosystem has built layers of tricks to make them cheaper to run and adapt without sacrificing too much quality.
