<p align="center">
  <img src="figs/OpenEBFM_logo.png" alt="OpenEBFM" width=800>
</p>

<p align="center">
  <a href="https://arxiv.org/pdf/2610.33005"><img src="https://img.shields.io/badge/arXiv-2610.33005-B31B1B?style=for-the-badge&logo=arxiv&logoColor=white" alt="arXiv"/></a>
  <a href="https://github.com/datamllab/openebfm"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
  <a href="https://huggingface.co/collections/guan-wang/openebfm"><img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black" alt="Hugging Face"/></a>
</p>

<p align="center">
  <strong>用于训练和扩展 Energy-based Foundation Models 的开源代码</strong>
</p>

<p align="center">
  <a href="README.md">English</a> · 简体中文
</p>

---

## 🎉 更新

- **2026-12-29** — ✨✨ 移除未使用的 `vocab_to_embed` 层，并更新参数规模扩展图。
- **2026-10-23** — ✨✨ 技术报告发布，见[技术报告](https://arxiv.org/pdf/2610.33005)。
- **2026-10-07** — ✨✨ 完整代码库发布。

## 🚀 快速开始

一次性安装 GPU、Hugging Face 和网页聊天所需依赖：

```bash
uv sync --extra gpu --extra hf --extra web
source .venv/bin/activate
```

下载并分词训练数据。默认准备 `climbmix`、`dclm`、
`fineweb` 全部三个，用 `--datasets` 只准备其中一部分：

```bash
bash runs/prepare_data.sh                  # default: climbmix + dclm + fineweb
bash runs/prepare_data.sh --datasets dclm  # only the named datasets
```

设置训练 token 预算后启动完整训练：

```bash
TARGET_TOTAL_TOKENS=100000000 bash runs/train.sh
```

## 📈 Scaling Law

在 DCLM 上，增加训练 token 数和模型规模可降低验证 BPB。在 ClimbMix、
DCLM 和 FineWeb 上，零样本准确率随模型规模提升，也会随训练 token 数增加。

<table>
  <tr>
    <td align="center" width="50%"><img src="figs/dclm_pretrain.png" width="100%" alt="DCLM 验证 BPB 与训练 token 数的关系"><br>DCLM 预训练</td>
    <td align="center" width="50%"><img src="figs/pretrain_size.png" width="100%" alt="DCLM 验证 BPB 与模型规模的关系"><br>参数规模扩展</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figs/acc_size.png" width="100%" alt="不同训练数据集上的平均零样本准确率与模型规模"><br>零样本参数规模扩展</td>
    <td align="center" width="50%"><img src="figs/acc_tokens.png" width="100%" alt="零样本准确率与训练 token 数的关系"><br>零样本 token 扩展</td>
  </tr>
</table>

可使用 `configs/train.yaml` 作为默认配置，并通过 `TARGET_TOTAL_TOKENS`
设置训练预算。

## ⚙️ 预训练 Checkpoint

预训练模型发布在
[EBFM Hugging Face collection](https://huggingface.co/collections/guan-wang/openebfm)
中。Collection 包含基于 DCLM、FineWeb 和 ClimbMix 训练的 135M、477M 和 974M
参数规模模型；一个 135M OWT 模型；以及一个名为 `EBFM-Fineweb-974M-CHAT` 的
FineWeb SFT 模型。

可以直接通过 Hugging Face 模型 ID 加载已发布模型。首次加载会自动下载
并缓存权重和 tokenizer：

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

也可以将模型 ID 替换为 collection 中的其他模型仓库。

## 💬 Chat Demo

<p align="center">
  <img src="figs/chat.jpg" alt="EBFL Chat 网页界面" width="850">
</p>

使用 Hugging Face 上发布的 SFT 模型启动网页聊天：

```bash
bash runs/chat.sh --web \
  --checkpoint guan-wang/EBFM-Fineweb-974M-CHAT \
  --host 0.0.0.0 \
  --port 8000
```

在运行服务器的机器上用浏览器打开
[http://localhost:8000](http://localhost:8000)。如果服务运行在远程 GPU 节点，
请使用集群端口转发将 8000 端口映射到本机。

CPU 和 CUDA 的 PyTorch 软件源配置在 `pyproject.toml` 中。每个环境选择
一个 extra 即可。

## 运行

`runs/` 中的 shell 启动脚本保持轻量，并且始终从项目根目录运行，因此在
本地 shell 和分布式任务中都能稳定解析相对路径。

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

Chat、验证集评估、QA 评估和 SFT 初始化均可直接使用 Hugging Face 模型 ID。BPB
评估还需传入本地下载目录以读取 `token_bytes.pt`。

训练读取 `configs/train.yaml`，评估读取 `configs/eval.yaml`。显式命令行参数
优先于 YAML 配置。训练长度由 `TARGET_TOTAL_TOKENS` 控制。有效的梯度累积
会根据 `global_batch_size`、`device_batch_size` 和分布式 world size 自动计算。
`training_task` 可设为 `pretrain` 或 `sft`；`dataset` 用于选择预训练语料
（`dclm`、`climbmix`、`fineweb` 或 `owt`）。输入 embedding 默认参与训练；
设置 `train_embedding: false` 可将其冻结。

每次运行使用相同的输出目录结构：

```text
outputs/<run-name>/
├── checkpoints/
├── checkpoints_hf/
├── logs/
│   └── wandb/
└── results/
```

预训练和 SFT 都会把验证集上每字节比特数（`valid_bpb`）最低的有效权重导出到 `checkpoints_hf/`。开启验证时，最后一次优化器更新也参与比较。如果例行验证没有覆盖最后一步，训练器会用相同的验证设置评估已保存的最终 checkpoint。BPB 相同时优先选最终 checkpoint。`export_provenance.json` 记录导出来源、优化器步数及 BPB。

完整的最终 checkpoint 可用于续训。请随实验保留 `checkpoints/hf_candidates/` 和最终 checkpoint 旁的 `final-*.valid_bpb.json`（如有），以便续训时继承最佳分数。常规训练 checkpoint 仍按配置的指标保留。关闭验证或没有有限的 BPB 时，会跳过 HF 导出。

## 从 Hugging Face 加载

`load_checkpoint()` 接受 Hugging Face 模型 ID，并自动下载 Transformers 权重
和 tokenizer。例如：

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

进行 BPB 评估时，需将同一模型仓库下载到本地，并把该目录传给
`--tokenizer-path`；仓库中包含指标计算所需的 tokenizer byte table。加载器也
支持本地 Transformers 目录和本项目训练产生的 Lightning checkpoint。

## 仓库结构

```text
ebfm/
├── configs/                                 # 默认运行配置
│   ├── eval.yaml                 # 评估默认配置
│   └── train.yaml                # 预训练默认配置
├── docs/                                    # 项目文档
│   └── EBFM-technical-report.pdf             # 技术报告
├── ebfm/                                     # 模型、数据和训练库
│   ├── __init__.py                           # 包初始化
│   ├── common.py                             # 共享常量和工具函数
│   ├── config.py                             # 训练与评估配置解析
│   ├── configuration_ebfm.py                  # Transformers 模型配置
│   ├── core_eval.py                          # Core 基准评估
│   ├── dataloader.py                         # 流式数据加载器
│   ├── dataset.py                             # 通用数据集工具
│   ├── dataset_sft.py                        # 监督微调数据集
│   ├── disk_aware_checkpoint.py              # checkpoint 保存与加载工具
│   ├── logger.py                              # 训练指标和产物日志
│   ├── metrics.py                             # 损失与 BPB 指标
│   ├── modeling_ebfm.py                        # EBFM 架构、加载和推理
│   ├── optim.py                               # Muon、AdamW 优化器和学习率调度
│   ├── pretrain_dataset.py                    # 预训练数据管线
│   ├── tokenizer.py                           # EBFM 分词器及加载逻辑
│   └── trainer.py                             # Lightning 训练与评估模块
├── figs/                                    # README 图片和演示截图
│   ├── OpenEBFM_logo.png                        # 项目 logo / 标题横幅
│   ├── acc_size.png                             # 不同模型规模的零样本准确率
│   ├── acc_tokens.png                           # 零样本准确率与 token 数关系图
│   ├── chat.jpg                                 # 网页聊天界面截图
│   ├── dclm_pretrain.png                        # DCLM 验证 BPB 与 token 数关系图
│   └── pretrain_size.png                        # DCLM 参数规模扩展图
├── runs/                                    # 常用工作流的 Shell 入口
│   ├── chat.sh                   # 启动交互式聊天
│   ├── eval.sh                   # 执行验证集评估
│   ├── prepare_data.sh           # 准备并分词数据集
│   ├── qa.sh                     # 执行问答任务评估
│   ├── sft.sh                    # 从 checkpoint 进行微调
│   └── train.sh                  # 预训练 EBFM 模型
├── scripts/                                 # Python 命令行入口
│   ├── chat.py                   # 提供终端或网页聊天服务
│   ├── eval.py                   # 评估验证损失和 BPB
│   ├── export_hf.py              # 将 checkpoint 导出为 Transformers 格式
│   ├── prepare_data.py           # 构建训练和评估数据
│   ├── prepare_qa_data.py        # 准备 QA 评估数据
│   ├── qa.py                     # 评估问答任务集合
│   ├── sft.py                    # 执行监督微调
│   └── train.py                  # 执行 EBFM 训练
├── tasks/                                   # 评估用数据集和任务适配器
│   ├── common.py                             # 共享任务接口和工具
│   ├── customjson.py                         # 加载自定义 JSON 评估任务
│   ├── gsm8k.py                              # GSM8K 数学推理任务
│   ├── mmlu.py                               # MMLU 选择题任务
│   ├── smoltalk.py                           # SmolTalk 对话任务
│   └── spellingbee.py                        # SpellingBee 拼写生成任务
├── tests/                                   # 轻量单元与兼容性测试
│   ├── test_dataloader_lightweight_state.py # 检查轻量级数据加载状态
│   ├── test_dataset_sft_mask.py             # 检查 SFT 损失掩码
│   ├── test_hf_configuration.py             # 检查 Transformers 配置
│   └── test_modeling_ebfm_rope.py            # 检查旋转位置嵌入
├── .gitignore                                # 忽略本地数据、输出和缓存
├── LICENSE                                   # MIT 许可证
├── pyproject.toml                            # 包元数据和依赖分组
├── README.md                                 # 英文项目说明
└── README_zh.md                              # 简体中文项目说明
```

## 开发

```bash
uv sync --extra cpu --group dev
pytest -q
python -m scripts.train --help
python -m scripts.eval --help
python -m scripts.qa --help
python -m scripts.chat --help
```

## Citation

如果本项目对你的工作有帮助，欢迎 star 并引用：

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
