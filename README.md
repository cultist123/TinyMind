# TinyMind

基于 [MiniMind](https://github.com/jingyaogong/minimind) 从零实现的中文小语言模型：**106.5M 参数的 MoE 模型，每个 token 激活 67.6M**。覆盖 BPE 词表、预训练、全量 SFT、LoRA、黑盒蒸馏、DPO、PPO、GRPO 全流程。

## 模型结构

![TinyMind 模型结构](docs/images/architecture.svg)

9 层 Pre-Norm Decoder，隐藏维度 512：GQA（8 Q / 2 KV 头）、RoPE（可用 YaRN 外推）、RMSNorm，Embedding 与 LM Head 共享权重。实现在 [`model/TinyModel.py`](model/TinyModel.py)。

![MoE 前馈层](docs/images/moe.svg)

前馈层每层 4 个路由专家 + 1 个共享专家（均为 SwiGLU）。每个 token 选 2 个路由专家加权求和，再加共享专家的输出；训练时加负载均衡辅助损失（α = 0.01），防止 token 集中到少数专家。

## 训练流程

![训练流程](docs/images/pipeline.svg)

- **黑盒蒸馏**：把 SFT 数据里大模型写的思考过程（`reasoning_content`）改写成 `<think>…</think><answer>…</answer>` 让小模型模仿，标签 token 的 loss 加权 10 倍。
- **GRPO**：每个问题采样 8 个回答，用组内平均分代替 Critic 当基线。
- **奖励**：格式规则 + [InternLM2-1.8B-Reward](https://huggingface.co/internlm/internlm2-1_8b-reward) 打分；`--reward_model_path none` 时只用格式规则。

## 快速开始

需要 Python 3.13+：

```bash
git clone https://github.com/cultist123/TinyMind.git
cd TinyMind
uv sync && source .venv/bin/activate
```

从 [minimind_dataset](https://huggingface.co/datasets/jingyaogong/minimind_dataset) 下载 `pretrain_t2t_mini`、`sft_t2t_mini`、`lora_medical`、`dpo`、`rlaif` 五个 `.jsonl` 放进 `dataset/`，然后在 `trainer/` 目录下按顺序训练：

```bash
cd trainer
python train_pretrain.py
python train_full_sft.py
python train_lora.py --data_path ../dataset/lora_medical.jsonl --lora_name lora_medical
python train_dpo.py
python train_distill_reason.py
python train_ppo.py
python train_grpo.py
```

权重保存在 `out/`，中断后加 `--from_resume 1` 续训。训练完成后在项目根目录生成文本：

```bash
python eval.py --weight full_sft   # 可选 pretrain / dpo / reason / ppo_actor / grpo
```

## 代码结构

```text
model/      模型配置、TinyModel（含 MoE）、LoRA、分词器
dataset/    预训练、SFT、DPO、蒸馏、RLAIF 数据集
trainer/    词表、预训练、SFT、LoRA、DPO、蒸馏、PPO、GRPO 训练脚本
docs/       README 配图
eval.py     权重加载与文本生成
```

## 技术笔记

相关原理、公式推导与实现记录整理在[个人博客](https://cultist123.github.io/)。

- **模型基础**：[序列模型](https://cultist123.github.io/posts/sequence-models/) · [Transformer](https://cultist123.github.io/posts/transformer/) · [GPT 与 BERT](https://cultist123.github.io/posts/gpt-bert/) · [GPT-3 与 GPT-4](https://cultist123.github.io/posts/gpt3-gpt4/)
- **模型实现**：[MiniMind](https://cultist123.github.io/posts/minimind/) · [RMSNorm](https://cultist123.github.io/posts/rmsnorm/) · [RoPE 与 YaRN](https://cultist123.github.io/posts/rope-yarn/) · [Padding Mask](https://cultist123.github.io/posts/padding-mask/)
- **微调**：[SFT](https://cultist123.github.io/posts/sft/) · [LoRA](https://cultist123.github.io/posts/lora/)
- **强化学习**：[MDP](https://cultist123.github.io/posts/mdp/) · [Bellman 方程](https://cultist123.github.io/posts/bellman/) · [Policy Gradient](https://cultist123.github.io/posts/policy-gradient/) · [Actor-Critic](https://cultist123.github.io/posts/actor-critic/) · [PPO](https://cultist123.github.io/posts/ppo/) · [RLHF-PPO](https://cultist123.github.io/posts/rlhf-ppo/) · [GRPO](https://cultist123.github.io/posts/grpo/)
