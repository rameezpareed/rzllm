# Separating reasoning from knowledge in small language models

Code for the paper **"Towards separating reasoning from knowledge: removable, tiered and swappable memory in small language models"** (Rameez Ahmed Pareed, 2026). Preprint: [doi.org/10.5281/zenodo.25540070](https://doi.org/10.5281/zenodo.25540070) · arXiv: *to be added*.

Each transformer layer has an always-on **reasoning core MLP** and removable knowledge MLPs: a **full MLP** for exact facts and a small **gist MLP** for summary facts. Company data can also be added as small swappable **data modules**. One set of weights runs in three modes:

| Mode | MLPs used | Use |
|---|---|---|
| `y` | core + full | everything the model knows |
| `s` | core + gist | the gist only; smaller and faster |
| `n` | core only | reading and reasoning over given text; fastest |

Everything is in one file, `rzllm.py` (rzllm is the code's working name). The models are trained from scratch on one consumer GPU.

## Requirements

- An NVIDIA GPU with CUDA and bf16. The paper used an RTX 5070 Ti (16 GB) under WSL2 Ubuntu.
- Python 3.10 or newer: `pip install -r requirements.txt`. For RTX 50-series GPUs, install a PyTorch build for CUDA 12.8 or newer.
- A teacher model, used only to write training text: Qwen3-8B through [Ollama](https://ollama.com) (`ollama pull qwen3:8b`), or any OpenAI-compatible server.
- Datasets download from the Hugging Face Hub on first use: FineWeb-Edu, GSM8K, SQuAD, UltraChat, TriviaQA and NQ-open.

All outputs (data, checkpoints, modules, result JSONs) go to `work_rzllm/`. Change this with `--work DIR` (the paper's runs used `--work work_base` for the 0.45B model). `demo/` holds the fictional product catalogue used for the data-module tests: `products.csv` and `products_v2.csv`, the same catalogue with 120 prices and warehouses changed.

## Reproducing the paper

The commands below are for the `base` model (0.45B). For the 0.19B model, use `--preset small` and drop the memory-saving flags.

### 1. Teacher text and data

```bash
python rzllm.py teacher --endpoint http://localhost:11434/v1 --model qwen3:8b --workers 4
python rzllm.py teacher --endpoint http://localhost:11434/v1 --model qwen3:8b --workers 4 --lessons-only 100000
python rzllm.py data --preset base
```

### 2. Pretraining, finetuning and memorisation

Pretraining takes about 125–130 hours on an RTX 5070 Ti. It can be resumed: run the same command again.

```bash
python rzllm.py pretrain --preset base --micro 2
python rzllm.py finetune --preset base --web-n 2
python rzllm.py memorize --preset base --bsz 4 --accum 8 --web-n 2
```

Dense control (Table 7; the full MLP is always on):

```bash
python rzllm.py pretrain --preset small --dense
python rzllm.py eval --preset small --ckpt work_rzllm/pretrained_small_dense.pt --bench
```

### 3. Tests: command behind each table

| Paper | Command |
|---|---|
| Tables 8–10 (tiers, speed, benchmarks) | `python rzllm.py eval --preset base --bench --gist-int8` |
| Table 11 (real-world facts) | `python rzllm.py fact-probe --preset base --limit 500` |
| Plain-English logic, conflict, abstention | `python rzllm.py extra-tests --preset base` |
| Table 12 (gist width sweep) | `python rzllm.py gist-sweep --preset base --widths 48,96,192 --steps 8000` |
| Table 13 (swapping modules) | `python rzllm.py make-module --preset base --name B --bsz 4 --accum 8 --web-n 2` then `python rzllm.py module-test --preset base` |
| Table 14 (data modules vs RAG): products | `python rzllm.py build-module --preset base --name products --csv demo/products.csv` then `python rzllm.py test-module --preset base --name products` (add `--rag-lines` for the one-field-per-line RAG row) |
| Table 14: shard update | `python rzllm.py build-module --preset base --name products --csv demo/products_v2.csv --only-shard 0` then `python rzllm.py test-module --preset base --name products --check-changes demo/products_v2.csv` |
| Table 14: SQuAD | `python rzllm.py build-module --preset base --name squad --squad 1000` then `python rzllm.py test-module --preset base --name squad` |
| Table 15 (MLP shard vs LoRA) | the same, with `--name products_lora --lora 64` (and `--replay 0` for the no-replay rows) |
| Table 17 (public models) | `python rzllm.py bench-ref --model EleutherAI/pythia-410m` (likewise `gpt2-medium`, `Qwen/Qwen2.5-0.5B`, `HuggingFaceTB/SmolLM2-360M`) |
| Summary table | `python rzllm.py compare --preset base` |

### 4. Try it

```bash
python rzllm.py chat --preset base          # /y /s /n /all switch mode, /ctx gives a text to answer from
python rzllm.py ask --preset base --q "What is the capital of France?" -m all
python rzllm.py export --preset base        # core only (mode n) as a standard Llama checkpoint
```

## Results

`results/` holds the JSON outputs behind the paper's tables, as written by the commands above. Checkpoints are not included.

## Citation

```bibtex
@misc{pareed2026separating,
  title  = {Towards separating reasoning from knowledge: removable, tiered and swappable memory in small language models},
  author = {Pareed, Rameez Ahmed},
  year   = {2026},
  doi    = {10.5281/zenodo.25540070}
}
```

## License

MIT. See `LICENSE`.
