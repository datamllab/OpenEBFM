<p align="center">
  <img src="figs/OpenEBFM_logo.png" alt="OpenEBFM" width=800>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2610.33005"><img src="https://img.shields.io/badge/arXiv-2610.33005-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"/></a>
  <a href="https://github.com/datamllab/openebfm"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://huggingface.co/collections/guan-wang/openebfm"><img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="HuggingFace"/></a>
</p>

<p align="center">
  <strong>Open-source code for training and scaling Energy-based Foundation Models</strong>
</p>

<p align="center">
  <strong>Keywords: </strong> Energy-based Foundation Models, language models, pretraining, scaling laws
</p>


<p align="center">
  <a href="#-updates">🎉 Updates</a> •
  <a href="#-quick-start">🚀 Quick Start</a> •
  <a href="#-scaling-law">📈 Scaling Law</a> •
  <a href="#-pretrained-checkpoints">⚙️ Pretrained Checkpoints</a> •
  <a href="#-chat-demo">💬 Chat Demo</a>
</p>



<p align="center">
  English · <a href="README_zh.md">简体中文</a>
</p>

---

## 🎉 Updates

- **2026-12-29** — ✨✨ Removed unused `vocab_to_embed` layer and updated parameter-scaling figures.
- **2026-10-23** — ✨✨ Technical report released. See the [technical report](https://arxiv.org/pdf/2610.33005).
- **2026-10-07** — ✨✨ Full codebase released.


## 🚀 Quick Start

Install the GPU, Hugging Face, and web-chat dependencies once:

```bash
uv sync --extra gpu --extra hf --extra web
source .venv/bin/activate
```

Download and tokenize the training data. Prepares `climbmix`, `dclm`, and `fineweb` by default; use `--datasets` to prepare only a subset:

```bash
bash runs/prepare_data.sh                  # default: climbmix + dclm + fineweb
bash runs/prepare_data.sh --datasets dclm  # only the named datasets
```

Run a complete training job by setting the token budget:

```bash
TARGET_TOTAL_TOKENS=100000000 bash runs/train.sh
```


## 📈 Scaling Law

On DCLM, validation BPB falls as training tokens and model size increase.
Zero-shot accuracy scales with model size across ClimbMix, DCLM, and FineWeb,
and improves with training tokens.

<table>
  <tr>
    <td align="center" width="50%"><img src="figs/dclm_pretrain.png" width="100%" alt="DCLM validation BPB versus training tokens"><br>DCLM pretraining</td>
    <td align="center" width="50%"><img src="figs/pretrain_size.png" width="100%" alt="DCLM validation BPB versus model size"><br>Parameter scaling</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figs/acc_size.png" width="100%" alt="Average zero-shot accuracy versus model size across training datasets"><br>Zero-shot model-size scaling</td>
    <td align="center" width="50%"><img src="figs/acc_tokens.png" width="100%" alt="Zero-shot accuracy versus training tokens"><br>Zero-shot token scaling</td>
  </tr>
</table>

Use `configs/train.yaml` as the default configuration and set
`TARGET_TOTAL_TOKENS` to choose the training budget.

## ⚙️ Pretrained Checkpoints

Pretrained models are published in the
[EBFM Hugging Face collection](https://huggingface.co/collections/guan-wang/openebfm).
The collection includes 135M, 477M, and 974M models trained on DCLM, FineWeb, and
ClimbMix; one 135M OWT model; and a FineWeb SFT model named
`EBFM-Fineweb-974M-CHAT`.

Load a published model directly by its Hugging Face ID. The first call downloads
and caches the weights and tokenizer:

```python
import torch
from ebfm.modeling_ebfm import load_checkpoint

model_id = "guan-wang/EBFM-Fineweb-974M-CHAT"
model, tokenizer, hparams, device = load_checkpoint(model_id, device="cuda")
tokens = tokenizer.encode("Hello, EBFM.", append=tokenizer.get_bos_token_id())
input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
with torch.no_grad():
    logits = model(input_ids)
print(logits.shape)
```

Replace the model ID with any repository listed in the collection.

## 💬 Chat Demo

<p align="center">
  <img src="figs/chat.jpg" alt="EBFL Chat web interface" width="850">
</p>

Run the browser chat with the published SFT model:

```bash
bash runs/chat.sh --web \
  --checkpoint guan-wang/EBFM-Fineweb-974M-CHAT \
  --host 0.0.0.0 \
  --port 8000
```

Open [http://localhost:8000](http://localhost:8000) in a browser on the server
machine. If the server runs on a remote GPU node, use your cluster's port
forwarding to expose port 8000 on your local machine.

The PyTorch CPU and CUDA indexes are configured in `pyproject.toml`. Choose
one extra per environment.

## Run

The shell launchers are deliberately thin. They always run from the project
root, so relative paths are stable in local shells and distributed jobs.

```bash
# Pretraining: training length comes from TARGET_TOTAL_TOKENS.
TARGET_TOTAL_TOKENS=100000000 bash runs/train.sh

# Fine-tuning: initialize from a published Hugging Face model.
TARGET_TOTAL_TOKENS=100000000 bash runs/sft.sh \
  --training_task sft \
  --finetuning_model_ckpt guan-wang/EBFM-DCLM-974M

# Position-wise BPB evaluation.
MODEL_DIR="$(python -c 'from huggingface_hub import snapshot_download; print(snapshot_download(repo_id="guan-wang/EBFM-DCLM-974M"))')"
bash runs/eval.sh \
  --checkpoint guan-wang/EBFM-DCLM-974M \
  --dataset dclm \
  --data-dir data/dclm \
  --tokenizer-path "${MODEL_DIR}" \
  --output_root . \
  --run_name eval-dclm

# QA evaluation.
bash runs/qa.sh \
  --checkpoint guan-wang/EBFM-DCLM-974M \
  --tokenizer-path "${MODEL_DIR}" \
  --eval-bundle data/eval_bundle \
  --output_root . \
  --run_name qa-dclm

# Interactive generation.
bash runs/chat.sh --checkpoint guan-wang/EBFM-Fineweb-974M-CHAT
```

Chat, validation evaluation, QA evaluation, and SFT initialization accept
published Hugging Face model IDs. BPB evaluation also needs the local snapshot
directory for `token_bytes.pt`.

Training reads `configs/train.yaml`; evaluation reads `configs/eval.yaml`.
Explicit command-line arguments take precedence over YAML values. Training
length is controlled by `TARGET_TOTAL_TOKENS`. The effective gradient
accumulation is derived from `global_batch_size`, `device_batch_size`, and the
distributed world size. Set `training_task` to `pretrain` or `sft`, and
select a pretraining corpus with `dataset` (`dclm`, `climbmix`, `fineweb`, or
`owt`). Input embeddings train by default; set `train_embedding: false` to
freeze them.

Every run uses the same output layout:

```text
outputs/<run-name>/
├── checkpoints/
├── checkpoints_hf/
├── logs/
│   └── wandb/
└── results/
```

Pretraining and SFT export the weights with the lowest finite validation bits per byte (`valid_bpb`) to `checkpoints_hf/`. The final optimizer step is always considered when validation is enabled. If the regular schedule missed that step, the trainer validates the saved final checkpoint with the same validation settings. A tie favors the final checkpoint. `export_provenance.json` records the source checkpoint, optimizer step, and BPB.

The full final checkpoint remains available for resuming. Keep `checkpoints/hf_candidates/` and any adjacent `final-*.valid_bpb.json` with the run to preserve the best score across resumes. Training checkpoint retention still uses the configured monitor. If validation is disabled or yields no finite BPB, the HF export is skipped.

## Load from Hugging Face

`load_checkpoint()` accepts a Hugging Face model ID and downloads the
Transformers weights and tokenizer automatically. For example:

```python
import torch
from ebfm.modeling_ebfm import load_checkpoint

model, tokenizer, hparams, device = load_checkpoint(
    "guan-wang/EBFM-FineWeb-974M", device="cuda"
)
tokens = tokenizer.encode("hello", append=tokenizer.get_bos_token_id())
input_ids = torch.tensor([tokens], dtype=torch.long, device=device)
with torch.no_grad():
    logits = model(input_ids)
print(logits.shape)
```

For BPB evaluation, download the same model repository locally and pass that
directory as `--tokenizer-path`; it contains the tokenizer byte table used by
the metric. The loader also supports local Transformers directories and
Lightning checkpoints produced by this training code.

## Repository layout

```text
ebfm/
├── configs/                                 # Default run configurations
│   ├── eval.yaml                 # Evaluation defaults
│   └── train.yaml                # Pretraining defaults
├── docs/                                    # Project documents
│   └── EBFM-technical-report.pdf             # Technical report
├── ebfm/                                    # Model, data, and training library
│   ├── __init__.py                           # Package initialization
│   ├── common.py                             # Shared constants and utilities
│   ├── config.py                             # Training and evaluation config parsing
│   ├── configuration_ebfm.py                  # Transformers model configuration
│   ├── core_eval.py                          # Core benchmark evaluation
│   ├── dataloader.py                         # Streaming data loaders
│   ├── dataset.py                             # Shared dataset utilities
│   ├── dataset_sft.py                        # Supervised fine-tuning datasets
│   ├── disk_aware_checkpoint.py              # Checkpoint save/load utilities
│   ├── logger.py                              # Training metric and artifact logging
│   ├── metrics.py                             # Loss and BPB metrics
│   ├── modeling_ebfm.py                        # EBFM architecture, loading, and inference
│   ├── optim.py                               # Muon and AdamW optimizers and schedules
│   ├── pretrain_dataset.py                    # Pretraining data pipeline
│   ├── tokenizer.py                           # EBFM tokenizer and tokenizer loading
│   └── trainer.py                             # Lightning training and evaluation module
├── figs/                                    # README figures and demo images
│   ├── OpenEBFM_logo.png                        # Project logo / title banner
│   ├── acc_size.png                             # Zero-shot accuracy by model size
│   ├── acc_tokens.png                           # Zero-shot accuracy by tokens
│   ├── chat.jpg                                 # Web chat interface screenshot
│   ├── dclm_pretrain.png                        # DCLM validation BPB by tokens
│   └── pretrain_size.png                        # DCLM parameter scaling plot
├── runs/                                    # Shell entry points for common workflows
│   ├── chat.sh                   # Launch interactive chat
│   ├── eval.sh                   # Run validation evaluation
│   ├── prepare_data.sh           # Prepare and tokenize datasets
│   ├── qa.sh                     # Run task-based QA evaluation
│   ├── sft.sh                    # Fine-tune from a checkpoint
│   └── train.sh                  # Pretrain an EBFM model
├── scripts/                                 # Python command-line entry points
│   ├── chat.py                   # Serve terminal or web chat
│   ├── eval.py                   # Evaluate validation loss and BPB
│   ├── export_hf.py              # Export a checkpoint to Transformers format
│   ├── prepare_data.py           # Build training and evaluation data
│   ├── prepare_qa_data.py        # Prepare QA evaluation data
│   ├── qa.py                     # Evaluate QA task suites
│   ├── sft.py                    # Run supervised fine-tuning
│   └── train.py                  # Train EBFM models
├── tasks/                                   # Dataset/task adapters for evaluation
│   ├── common.py                             # Shared task interfaces and helpers
│   ├── customjson.py                         # Load custom JSON evaluation tasks
│   ├── gsm8k.py                              # GSM8K math reasoning task
│   ├── mmlu.py                               # MMLU multiple-choice task
│   ├── smoltalk.py                           # SmolTalk conversation task
│   └── spellingbee.py                        # SpellingBee word-generation task
├── tests/                                   # Lightweight unit and compatibility tests
│   ├── test_dataloader_lightweight_state.py # Check lightweight loader state
│   ├── test_dataset_sft_mask.py            # Check SFT loss masking
│   ├── test_hf_configuration.py            # Check Transformers configuration
│   └── test_modeling_ebfm_rope.py           # Check rotary embeddings
├── .gitignore                                # Excludes local data, outputs, and caches
├── LICENSE                                   # MIT license
├── pyproject.toml                            # Package metadata and dependency groups
├── README.md                                 # English project guide
└── README_zh.md                              # Simplified Chinese project guide
```

## Development

```bash
uv sync --extra cpu --group dev
pytest -q
python -m scripts.train --help
python -m scripts.eval --help
python -m scripts.qa --help
python -m scripts.chat --help
```

## Citation

If you found this work helpful, please star and cite this work:

```bibtex
@misc{pu2026openesmenergysteeredmodelsscalable,
  title = {OpenESM: Energy-Steered Models Are Scalable Foundation Learners},
  author = {Yuan Pu and Yudong Lu and Ting Wang and Zhicong Hong and Qinuo Li and Xuansheng Wu and Na Zou and Xia Hu and Guanchu Wang},
  year = {2026},
  eprint = {2610.33005},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL},
  url = {https://arxiv.org/abs/2610.33005},
}
```

## Acknowledgement

Acknowledgement to [Nanochat](https://github.com/karpathy/nanochat) and
[EBT](https://github.com/alexiglad/EBT) for their open-source contributions to
GPT and energy-based Transformers.
