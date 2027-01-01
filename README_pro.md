# DL PR 6: Opening the Transformer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pretrained-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers%204.x-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)

An inspection-focused practical exploring **self-attention**, **encoder/decoder architectures**, **masking**, and **autoregressive inference** using pretrained Transformer models. No training or fine-tuning is performed—key equations are implemented from scratch in NumPy and validated directly against real Hugging Face model activations.

---

## Table of Contents

1. [Project Overview](#project-overview)
2. [Notebook Roadmap](#notebook-roadmap)
3. [Why This Matters](#why-this-matters)
4. [Models Used](#models-used)
5. [Core Concepts](#core-concepts)
6. [Quick Start](#quick-start)

---

## Project Overview

Three compact pretrained models represent the three primary Transformer architecture families:

| Family | Role | Model Used |
|---|---|---|
| **Encoder-only** | Reads & understands bidirectional context | `distilbert-base-uncased-finetuned-sst-2-english`, `distilbert-base-uncased` |
| **Decoder-only** | Generates text autoregressively (left-to-right) | `gpt2` |
| **Encoder-decoder** | Maps a source sequence to a target sequence | `t5-small` |

---

## Notebook Roadmap

| Section | Focus Area | Key Deliverable |
|---|---|---|
| **1. Basics & Tokenizer** | Sentiment pipeline, Transformer history, WordPiece sub-words, padding, model config | 5 sentiment predictions, tokenizer breakdown, anatomy table |
| **2. Self-Attention** | Scaled dot-product & Luong attention in NumPy, √dₖ scaling, order-blindness proof | Verified DistilBERT Layer 0 / Head 0 attention matrix |
| **3. Heads, Position & Norm** | Multi-head attention patterns, entropy, sinusoidal & learned positions, LayerNorm vs. BatchNorm | Head heatmaps, entropy bar charts, positional heatmaps |
| **4. Encoder & Masking** | Layer-by-layer DistilBERT anatomy, parameter breakdown, fill-mask, causal vs. padding masks | Parameter distribution chart, bidirectional vs. causal heatmaps |
| **5. Decoder & Inference** | T5 translation & summarisation, cross-attention, manual greedy loop, decoding strategies, KV-cache | Cross-attention alignment plot, decoding comparison, KV-cache speedup |
| **6. Evaluation & Toolkit** | 200 IMDB reviews, truncation study, sequence-length scaling, hallucination audit, `text_toolkit()` | Confusion matrix, truncation/latency plots, working mini-app |

---

## Why This Matters

Attention powers modern translation, semantic search, and conversational AI. Implementing it step by step clarifies both its **strengths** (parallel computation and rich contextual modeling) and its **practical limits** (quadratic memory/compute scaling, fixed context windows, and confident factual hallucinations).

---

## Models Used

| Hugging Face Model ID | Architecture Family | Experiments |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment, tokenizer, attention verification, positional embeddings, LayerNorm, IMDB evaluation |
| `distilbert-base-uncased` | Encoder-only | Bidirectional fill-mask prediction |
| `gpt2` | Decoder-only | Causal attention, greedy loop, decoding strategies, KV-cache, hallucination check |
| `t5-small` | Encoder-decoder | EN→FR translation, summarisation, cross-attention |

---

## Core Concepts

- **Self-Attention:** Each token projects into Query ($Q$), Key ($K$), and Value ($V$) vectors. Its new representation is a weighted average of Values using $\text{softmax}(QK^T / \sqrt{d_k})$, preventing softmax saturation at larger dimensions.
- **Multi-Head Attention:** DistilBERT splits its 768 hidden dimensions into 12 parallel heads of 64 dimensions so each head can specialize in distinct relationships before concatenation and projection.
- **Positional Encoding:** Self-attention is permutation-equivariant (order-blind). Order is injected via sinusoids (original Transformer), learned vectors (DistilBERT, GPT-2), or relative position biases (T5).
- **Layer Normalization:** Normalizes each token independently across its own feature vector, ensuring invariance to batch size and padding—unlike BatchNorm.
- **Masked (Causal) Attention:** Adds $-\infty$ to upper-triangular future positions before softmax so decoders cannot peek ahead.
- **Cross-Attention:** Queries originate from the decoder while Keys and Values come from the encoder, allowing the decoder to attend back to the source sentence during generation.
- **Inference & KV-Cache:** Decoders generate one token at a time and feed it back. Caching prior Keys and Values avoids redundant recomputation at every step.

---

## Quick Start

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run the notebook interactively
jupyter notebook DL_PR6.ipynb

# 3. Or execute, export HTML, update README metrics, and initialize Git automatically
python build.py --name "Your Name" --email "you@example.com" --video "https://your-video-url"
```
