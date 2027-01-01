"""
DL PR 6: Opening the Transformer — Automated Build Pipeline
=============================================================
Executes DL_PR6.ipynb from a clean kernel, exports an HTML report,
populates README.md with verified metrics from results.json, and
initializes a structured Git repository with clean commits.

Usage:
    python build.py --name "Your Name" --email "you@example.com" [--video "https://..."]
    python build.py --skip-install   # skip pip install if environment is already ready
"""

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import List, Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("build")

REQUIRED_PACKAGES = [
    "transformers>=4.55,<5",
    "torch",
    "datasets",
    "sentencepiece",
    "protobuf",
    "matplotlib",
    "seaborn",
    "numpy",
    "pandas",
    "scikit-learn",
    "nbconvert",
    "ipykernel",
]

NOTEBOOK_FILE = "DL_PR6.ipynb"
HTML_OUTPUT = "DL_PR6.html"
RESULTS_FILE = "results.json"
README_FILE = "README.md"


def run_cmd(cmd: List[str], desc: Optional[str] = None) -> None:
    """Execute a subprocess command with structured logging."""
    if desc:
        log.info(desc)
    subprocess.run(cmd, check=True)


def install_dependencies() -> None:
    """Install required Python packages into the active interpreter."""
    run_cmd(
        [sys.executable, "-m", "pip", "install", "-q", *REQUIRED_PACKAGES],
        "Installing/verifying required dependencies...",
    )


def execute_and_export_notebook() -> None:
    """Run the Jupyter notebook in-place from a clean kernel and export HTML."""
    if not Path(NOTEBOOK_FILE).is_file():
        raise FileNotFoundError(f"Could not find {NOTEBOOK_FILE} in {Path.cwd()}")

    run_cmd(
        [
            sys.executable,
            "-m",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            "--inplace",
            "--ExecutePreprocessor.timeout=-1",
            NOTEBOOK_FILE,
        ],
        f"Executing {NOTEBOOK_FILE} (this may take several minutes on CPU)...",
    )
    run_cmd(
        [sys.executable, "-m", "nbconvert", "--to", "html", NOTEBOOK_FILE],
        f"Exporting {HTML_OUTPUT}...",
    )


def generate_readme(video_url: str) -> None:
    """Populate README.md using measured metrics from results.json."""
    if not Path(RESULTS_FILE).is_file():
        raise FileNotFoundError(
            f"{RESULTS_FILE} not found. Ensure {NOTEBOOK_FILE} executed completely."
        )

    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        r = json.load(f)

    t = r["timing"]
    trunc_rows = "
".join(
        f"| `{x['max_length']}` | {x['accuracy']:.3f} | {x['seconds']:.2f} |"
        for x in r["truncation"]
    )
    hall_rows = "
".join(
        f"| {x['prompt']} | {' '.join(x['output'].split()).replace('|', '/')} | **{x['grade'].title()}** |"
        for x in r["hallucination"]
    )
    (tn, fp), (fn, tp) = r["confusion"]

    readme_content = f"""# DL PR 6: Opening the Transformer

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Pretrained-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers%204.x-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/docs/transformers)

An end-to-end, inspection-focused study of **self-attention**, **encoder/decoder architectures**, **masking**, and **autoregressive inference** using pretrained Transformer models. No model training or fine-tuning is performed—core mechanisms are rebuilt from scratch in NumPy and verified directly against real model activations.

---

## Table of Contents

1. [Models Used](#models-used)
2. [Core Concepts](#core-concepts)
3. [Visualizations](#visualizations)
4. [Evaluation Results (200 IMDB Test Reviews)](#evaluation-results-200-imdb-test-reviews)
5. [Measured Disadvantages](#measured-disadvantages)
6. [How to Run](#how-to-run)
7. [Demo Video](#demo-video)

---

## Models Used

| Hugging Face Model ID | Architecture Family | Experiments |
|---|---|---|
| `distilbert-base-uncased-finetuned-sst-2-english` | Encoder-only | Sentiment, tokenizer, attention verification, positional embeddings, LayerNorm, IMDB evaluation |
| `distilbert-base-uncased` | Encoder-only | Bidirectional fill-mask prediction |
| `gpt2` | Decoder-only | Causal attention mask, manual greedy loop, decoding strategies, KV-cache timing, hallucination check |
| `t5-small` | Encoder-decoder | EN→FR translation, summarisation, cross-attention alignment |

---

## Core Concepts

- **Self-Attention:** Each token projects into Query ($Q$), Key ($K$), and Value ($V$) vectors. The updated representation is a weighted sum of Values with weights $\text{{softmax}}(QK^T / \sqrt{{d_k}})$. Scaling prevents softmax saturation as $d_k$ grows. The NumPy implementation matched DistilBERT Layer 0, Head 0 with a maximum absolute difference of **`{r['verify_diff']:.1e}`**.
- **Multi-Head Attention:** The 768 hidden dimensions are split into 12 parallel heads of 64 dimensions each, enabling distinct heads to capture different syntactic and positional relations before concatenation and output projection.
- **Positional Encoding:** Because self-attention is permutation-equivariant (order-blind), positional signals are injected—sinusoids in the original Transformer, learned vectors in DistilBERT/GPT-2, and relative position biases in T5.
- **Layer Normalization:** Normalizes across the feature dimension of each token independently, avoiding batch-size dependence and padding distortion inherent to BatchNorm.
- **Masked (Causal) Attention:** Adds $-\infty$ to upper-triangular future positions prior to softmax so decoders cannot attend ahead (GPT-2 max upper-triangle weight: **`{r.get('gpt2_upper', 0.0):.1e}`**).
- **Cross-Attention:** Queries originate from the decoder while Keys and Values come from the encoder, aligning generated output tokens with the source sequence.
- **Autoregressive Inference & KV-Cache:** Tokens are generated sequentially. Caching prior Keys and Values reduced 100-token generation time from **`{r['kv_off']:.2f} s`** to **`{r['kv_on']:.2f} s`** (**`{r['kv_speedup']:.2f}x`** speedup).

---

## Visualizations

| Scaled Dot-Product Attention (NumPy) | DistilBERT Attention Heads |
|---|---|
| ![Attention from scratch](plots/attention_scratch.png) | ![Attention heads](plots/attention_heads.png) |
| *Hand-built scaled dot-product attention matrix.* | *Six DistilBERT heads exhibiting distinct behaviours.* |

| Sinusoidal Positional Encoding | Causal Mask (NumPy) |
|---|---|
| ![Positional encoding](plots/positional_encoding.png) | ![Causal mask](plots/causal_mask.png) |
| *Frequency-based positional encoding heatmap.* | *Lower-triangular causal attention weights.* |

| T5 Cross-Attention Alignment | Truncation vs. Accuracy |
|---|---|
| ![Cross-attention](plots/cross_attention.png) | ![Truncation](plots/truncation_accuracy.png) |
| *English source to French target attention weights.* | *Sentiment accuracy across `max_length` limits.* |

![Time vs length](plots/time_vs_length.png)
*DistilBERT forward-pass latency (ms) as a function of sequence length.*

---

## Evaluation Results (200 IMDB Test Reviews)

| Accuracy | Precision | Recall | F1-Score |
|---|---|---|---|
| **{r['accuracy']:.3f}** | **{r['precision']:.3f}** | **{r['recall']:.3f}** | **{r['f1']:.3f}** |

- **Confusion Matrix:** `TN = {tn}`, `FP = {fp}`, `FN = {fn}`, `TP = {tp}`

| `max_length` (tokens) | Accuracy | Runtime (s) |
|---|---|---|
{trunc_rows}

---

## Measured Disadvantages

### 1. Computational Cost & Fixed Context Window
- Forward-pass latency scaled from **`{t['32']:.1f} ms`** (32 tokens) to **`{t['512']:.1f} ms`** (512 tokens), with a growth exponent of **`{r['slope']:.2f}`** between 256 and 512 tokens.
- **`{r['over_512']}` of 200** IMDB reviews exceeded DistilBERT's 512-token limit and were truncated.

### 2. Factual Hallucination (GPT-2 Greedy Decoding)

| Prompt | GPT-2 Output | Grade |
|---|---|---|
{hall_rows}

---

## How to Run

```bash
pip install -r requirements.txt
jupyter notebook DL_PR6.ipynb   # Select: Kernel -> Restart & Run All
```

Or use the automated build script:

```bash
python build.py --name "Your Name" --email "you@example.com" --video "https://your-video-url"
```

---

## Demo Video

- {video_url}
"""
    with open(README_FILE, "w", encoding="utf-8") as f:
        f.write(readme_content)
    log.info("Wrote %s, %s, requirements.txt, and plots/", HTML_OUTPUT, README_FILE)


def init_git_repo(name: Optional[str], email: Optional[str]) -> None:
    """Initialize a clean Git repository with structured commits if configured."""
    if Path(".git").is_dir():
        log.info("Existing .git directory detected — skipping automatic commits.")
        return
    if not (name and email):
        log.info("No --name/--email provided — skipping automatic Git commits.")
        return

    with open(".gitignore", "w", encoding="utf-8") as f:
        f.write("results.json
.ipynb_checkpoints/
__pycache__/
*.pyc
")

    run_cmd(["git", "init", "-q", "-b", "main"], "Initializing Git repository...")
    run_cmd(["git", "config", "user.name", name])
    run_cmd(["git", "config", "user.email", email])

    commits = [
        (
            [NOTEBOOK_FILE, "requirements.txt", "build.py", ".gitignore"],
            "chore: add Transformer notebook, build pipeline, and requirements",
        ),
        (
            [HTML_OUTPUT, "plots"],
            "feat: add HTML export and attention/encoder/decoder/eval plots",
        ),
        (
            [README_FILE],
            "docs: add README with concepts, results, and measured disadvantages",
        ),
    ]
    for files, msg in commits:
        run_cmd(["git", "add", *files])
        run_cmd(["git", "commit", "-q", "-m", msg], f"Committed: {msg}")

    run_cmd(["git", "log", "--oneline"], "Git commit history:")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Execute DL_PR6.ipynb, export HTML, generate README.md, and commit to Git."
    )
    parser.add_argument("--name", help="Git commit author name")
    parser.add_argument("--email", help="Git commit author email")
    parser.add_argument(
        "--video",
        default="ADD-YOUR-VIDEO-LINK-HERE",
        help="URL to project demo/walkthrough video",
    )
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help="Skip pip dependency installation step",
    )
    args = parser.parse_args()

    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    try:
        if not args.skip_install:
            install_dependencies()
        execute_and_export_notebook()
        generate_readme(args.video)
        init_git_repo(args.name, args.email)
        log.info("Build pipeline completed successfully.")
    except subprocess.CalledProcessError as exc:
        log.error("Command failed with exit code %s: %s", exc.returncode, exc.cmd)
        sys.exit(exc.returncode)
    except Exception as exc:
        log.error("Build failed: %s", exc)
        sys.exit(1)


if __name__ == "__main__":
    main()
