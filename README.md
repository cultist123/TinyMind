# TinyMind

基于 [MiniMind](https://github.com/jingyaogong/minimind) 从零实现的中文小语言模型：**106.5M 参数的 MoE 模型，每个 token 激活 67.6M**。代码覆盖完整训练流程：BPE 词表、预训练、全量 SFT、LoRA、黑盒蒸馏、DPO、PPO 和 GRPO。

## 模型结构

![TinyMind 模型结构](docs/images/architecture.svg)

9 层 Pre-Norm Decoder，隐藏维度 512。注意力是 GQA（8 个 Query 头共享 2 个 KV 头），位置编码是 RoPE（θ = 1e6，推理时可用 YaRN 外推），归一化是 RMSNorm。输入 Embedding 和输出 LM Head 共享权重。

前馈层是 MoE：每层 4 个路由专家和 1 个共享专家，每个专家都是 SwiGLU（512 → 1408 → 512）。模型总参数 106.5M，但每个 token 只经过 2 个路由专家和 1 个共享专家，实际参与计算的参数约 67.6M。

| 配置 | 总参数 | 激活参数 |
|---|---|---|
| **TinyMind（512 × 9 层 MoE，默认）** | **106.5M** | **67.6M** |
| 512 × 8 层普通模型（`--use_moe 0 --num_hidden_layers 8`） | 25.8M | 25.8M |

结构沿用 MiniMind2，MoE 的尺寸改为 512 × 9。实现在 [`model/TinyModel.py`](model/TinyModel.py)，配置在 [`model/__init__.py`](model/__init__.py)。

## MoE 层

![MoE 前馈层](docs/images/moe.svg)

1. **路由**：路由器给 4 个专家打分（softmax），每个 token 选分数最高的 2 个，并把这 2 个分数重新归一化成权重。
2. **计算**：选中的专家各算一次，按权重加权求和，再加上共享专家的输出。没选中的专家不参与计算。
3. **负载均衡**：如果不加约束，路由器容易把 token 都分给少数几个专家。所以训练时加一个辅助损失 `aux = α · Σ fᵢ · Pᵢ`（默认 α = 0.01），专家越忙、路由概率越集中，这一项就越大。

训练时把每个 token 按选中的专家复制后分别计算；推理时按专家编号排序、批量计算，避免复制。两种实现的输出一致。

## 训练流程

![训练流程](docs/images/pipeline.svg)

| 阶段 | 脚本 | 训练数据 | 起点权重 | 输出权重 |
|---|---|---|---|---|
| 词表 | `train_tokenizer.py` | `pretrain_t2t_mini.jsonl` | — | `out/tokenizer/` |
| 预训练 | `train_pretrain.py` | `pretrain_t2t_mini.jsonl` | 随机初始化 | `pretrain_512_moe.pth` |
| 全量 SFT | `train_full_sft.py` | `sft_t2t_mini.jsonl` | pretrain | `full_sft_512_moe.pth` |
| LoRA | `train_lora.py` | `lora_medical.jsonl` | full_sft | `lora/lora_medical_512.pth` |
| DPO | `train_dpo.py` | `dpo.jsonl` | full_sft | `dpo_512_moe.pth` |
| 黑盒蒸馏 | `train_distill_reason.py` | `sft_t2t_mini.jsonl` 中的思考过程 | full_sft | `reason_512_moe.pth` |
| PPO | `train_ppo.py` | `rlaif.jsonl` + 奖励模型 | reason | `ppo_actor_512_moe.pth` |
| GRPO | `train_grpo.py` | `rlaif.jsonl` + 奖励模型 | reason | `grpo_512_moe.pth` |

几个阶段的要点：

- **SFT**：只对 assistant 的回答计算 loss，用户问题和 system 提示都不参与。
- **黑盒蒸馏**：只能拿到大模型输出的文本，拿不到它的 logits。SFT 数据里的 `reasoning_content` 就是大模型写的思考过程，改写成 `<think>…</think><answer>…</answer>` 后训练小模型模仿。这四个标签的 loss 权重是 10 倍，让模型尽快学会格式。
- **DPO**：同一个问题有好、坏两个回答，训练模型提高好回答的概率、降低坏回答的概率，不需要奖励模型。
- **PPO**：Actor 生成回答，奖励模型打分，Critic 估计价值，用 advantage 和裁剪后的概率比更新 Actor。
- **GRPO**：每个问题采样 8 个回答，用组内平均分代替 Critic 当基线，省掉一个模型。
- **奖励**：推理格式规则奖励 + 奖励模型（[InternLM2-1.8B-Reward](https://huggingface.co/internlm/internlm2-1_8b-reward)）打分。`--reward_model_path none` 时只用格式规则，适合在没有大显存时调试。

## 实验（进行中）

完整训练还在进行，下面是计划的实验，结果跑出后补充：

- **算术任务上的 RL 效果**：用答案正确性作为奖励，比较 SFT 与 GRPO 的准确率。
- **蒸馏对 RL 的帮助**：GRPO 分别从 SFT 权重和蒸馏权重起步，比较达到相同奖励所需的步数。
- **辅助损失系数消融**：α = 0 / 0.01 / 0.1，统计各专家负载和预训练 loss。
- **路由分布的变化**：比较预训练、SFT、RL 之后各专家的负载。

## 快速开始

需要 Python 3.13+，依赖见 [`pyproject.toml`](pyproject.toml)。使用 uv：

```bash
git clone https://github.com/cultist123/TinyMind.git
cd TinyMind
uv sync
source .venv/bin/activate
```

训练数据来自 [minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)，把需要的 `.jsonl` 文件放进 `dataset/`：

| 文件 | 大小 | 用于 |
|---|---|---|
| `pretrain_t2t_mini.jsonl` | 1.2 GB | 词表、预训练 |
| `sft_t2t_mini.jsonl` | 1.7 GB | SFT、蒸馏 |
| `lora_medical.jsonl` | 34 MB | 医疗 LoRA |
| `dpo.jsonl` | 54 MB | DPO |
| `rlaif.jsonl` | 24 MB | PPO、GRPO |

所有训练命令都在 `trainer/` 目录下执行（分词器和权重路径相对于这个目录）。默认配置就是 512 × 9 层 MoE，按顺序执行：

```bash
cd trainer
python train_pretrain.py             # → out/pretrain_512_moe.pth
python train_full_sft.py             # → out/full_sft_512_moe.pth
python train_lora.py --data_path ../dataset/lora_medical.jsonl --lora_name lora_medical
python train_dpo.py                  # → out/dpo_512_moe.pth
python train_distill_reason.py       # → out/reason_512_moe.pth
python train_ppo.py                  # → out/ppo_actor_512_moe.pth
python train_grpo.py                 # → out/grpo_512_moe.pth
```

- 设备会依次选择 CUDA、MPS、CPU，也可以用 `--device` 指定。显存不够时减小 `--batch_size` 或 `--max_seq_len`。
- 训练中断后加 `--from_resume 1` 续训，状态保存在 `checkpoints/`。
- PPO 和 GRPO 默认从 `../../internlm2-1_8b-reward` 加载奖励模型，可以用 `--reward_model_path` 改路径，或者设为 `none` 只用格式规则奖励。
- 训练自己的词表：`python train_tokenizer.py`，默认输出到 `out/tokenizer/`，不会覆盖 `model/` 里正在使用的词表。换词表后 token id 会变，所有阶段都要重新训练。

训练完成后，在项目根目录生成文本：

```bash
cd ..
python eval.py --weight full_sft --max_new_tokens 256
```

`--weight` 可选 `pretrain`、`full_sft`、`dpo`、`reason`、`ppo_actor`、`grpo`。选择 `0` 使用预设问题，选择 `1` 进入交互模式，空行退出。推理遇到 MPS 时会自动改用 CPU；`eval.py` 暂不支持加载 LoRA 权重。

## 代码结构

```text
TinyMind/
├── model/
│   ├── __init__.py              # 模型配置（默认 512 × 9 层 MoE）
│   ├── TinyModel.py             # RMSNorm、RoPE、GQA、SwiGLU、MoE 与完整模型
│   ├── model_lora.py            # LoRA 适配器
│   ├── tokenizer.json
│   ├── tokenizer_config.json
│   └── merhod/                  # 注意力与归一化模块练习
├── dataset/
│   └── lm_dataset.py            # 预训练、SFT、DPO、蒸馏、RLAIF 数据集
├── trainer/
│   ├── train_tokenizer.py       # ByteLevel BPE 词表
│   ├── train_pretrain.py        # 预训练
│   ├── train_full_sft.py        # 全量 SFT
│   ├── train_lora.py            # LoRA 微调
│   ├── train_dpo.py             # DPO
│   ├── train_distill_reason.py  # 黑盒推理蒸馏
│   ├── train_ppo.py             # PPO
│   ├── train_grpo.py            # GRPO
│   └── trainer_utils.py         # 初始化、学习率、检查点与分布式工具
├── docs/images/                 # README 配图
├── torch_methods/               # PyTorch 基础操作练习
├── eval.py                      # 权重加载与文本生成
├── pyproject.toml
└── uv.lock
```

## 技术笔记

相关原理、公式推导与实现记录整理在[个人博客](https://cultist123.github.io/)。

### 模型基础

- [序列模型：N 元语法、RNN 与困惑度](https://cultist123.github.io/posts/sequence-models/)
- [Transformer](https://cultist123.github.io/posts/transformer/)
- [GPT 与 BERT：预训练、微调与 Prompt](https://cultist123.github.io/posts/gpt-bert/)
- [GPT-3 与 GPT-4：Few-shot 与模型演进](https://cultist123.github.io/posts/gpt3-gpt4/)

### 模型实现

- [MiniMind：模型实现与张量数据流](https://cultist123.github.io/posts/minimind/)
- [LayerNorm 与 RMSNorm：原理与实现](https://cultist123.github.io/posts/rmsnorm/)
- [RoPE 与 YaRN：位置编码与长度外推](https://cultist123.github.io/posts/rope-yarn/)
- [Padding Mask：填充掩码与因果掩码](https://cultist123.github.io/posts/padding-mask/)

### 指令微调与 LoRA

- [SFT：指令格式与回答部分的 Loss](https://cultist123.github.io/posts/sft/)
- [LoRA](https://cultist123.github.io/posts/lora/)

### 强化学习与对齐

- [强化学习基础：MDP、策略与回报](https://cultist123.github.io/posts/mdp/)
- [Bellman 方程：价值迭代与策略迭代](https://cultist123.github.io/posts/bellman/)
- [Policy Gradient：推导、Baseline 与训练流程](https://cultist123.github.io/posts/policy-gradient/)
- [Actor-Critic：从策略梯度到 A2C 与 A3C](https://cultist123.github.io/posts/actor-critic/)
- [PPO：重要性采样、约束与 Clip](https://cultist123.github.io/posts/ppo/)
- [RLHF-PPO：四个模型、GAE 与训练代码](https://cultist123.github.io/posts/rlhf-ppo/)
- [GRPO：目标函数与组内优势估计](https://cultist123.github.io/posts/grpo/)

## 致谢

模型结构与训练流程参考 [jingyaogong/minimind](https://github.com/jingyaogong/minimind)，训练数据来自 [minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset)。
