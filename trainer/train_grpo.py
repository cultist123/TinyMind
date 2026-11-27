"""
TinyMind GRPO (Group Relative Policy Optimization) 训练脚本

和 PPO 的核心区别: 不需要 Critic(价值模型)。
    PPO : advantage = reward - Critic估计的价值
    GRPO: 同一个问题采样 G 个回答, 组成一组;
          advantage = (这个回答的reward - 组内平均reward) / 组内标准差
    也就是"比同组其他回答好多少", 用组内平均代替 Critic 当基线, 省掉一个模型和它的训练。

每一步:
    1. 每个 prompt 采样 num_generations 个回答
    2. 用奖励(格式规则 + 可选的奖励模型)给每个回答打分
    3. 组内标准化得到 advantage
    4. loss = -(ratio * advantage) + beta * KL(policy || ref), 只在回答 token 上计算
       (每批数据只更新一次, 所以 ratio 恒为 1, 但它的梯度就是策略梯度)

输入: ../out/reason_512.pth(--reasoning 1) 或 ../out/full_sft_512.pth(--reasoning 0)
输出: ../out/grpo_512.pth
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import argparse
import re
import time
import warnings
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import optim
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, DistributedSampler
from transformers import AutoModel, AutoTokenizer

from model import TinyMindConfig
from dataset.lm_dataset import RLAIFDataset
from trainer.trainer_utils import (
    Logger,
    is_main_process,
    lm_checkpoint,
    init_distributed_mode,
    setup_seed,
    SkipBatchSampler,
    init_model,
)

warnings.filterwarnings("ignore")


# ==========奖励计算==========
def format_reward(responses):
    """推理格式奖励: 完整符合 <think>...</think><answer>...</answer> 得 0.5,
    四个标签每个恰好出现一次各得 0.25(最多 1.0)。和 PPO 用的规则一致。"""
    pattern = r"^<think>\n.*?\n</think>\n<answer>\n.*?\n</answer>$"
    pattern2 = r"^<think>\n.*?\n</think>\n\n<answer>\n.*?\n</answer>$"
    rewards = []
    for r in responses:
        score = 0.5 if (re.match(pattern, r, re.S) or re.match(pattern2, r, re.S)) else 0.0
        for tag in ["<think>", "</think>", "<answer>", "</answer>"]:
            if r.count(tag) == 1:
                score += 0.25
        rewards.append(score)
    return torch.tensor(rewards, dtype=torch.float)


def reward_model_score(prompts, responses, reward_model, reward_tokenizer, reasoning):
    """奖励模型打分, 截断到 [-3, 3]; 推理模式下 answer 部分单独再打一次分, 按 0.4/0.6 加权"""
    scale = 3.0
    scores = []
    with torch.no_grad():
        for prompt, response in zip(prompts, responses):
            matches = re.findall(
                r"<\|im_start\|>(system|user|assistant)\s+(.*?)<\|im_end\|>", prompt, re.DOTALL
            )
            messages = [{"role": role, "content": c.strip()} for role, c in matches]
            score = reward_model.get_score(
                reward_tokenizer, messages + [{"role": "assistant", "content": response}]
            )
            score = max(min(score, scale), -scale)
            if reasoning:
                m = re.search(r"<answer>(.*?)</answer>", response, re.DOTALL)
                if m:
                    answer_score = reward_model.get_score(
                        reward_tokenizer,
                        messages + [{"role": "assistant", "content": m.group(1).strip()}],
                    )
                    score = score * 0.4 + max(min(answer_score, scale), -scale) * 0.6
            scores.append(score)
    return torch.tensor(scores, dtype=torch.float)


def calculate_rewards(prompts, responses, reward_model, reward_tokenizer):
    rewards = torch.zeros(len(responses))
    if args.reasoning == 1:
        rewards += format_reward(responses)
    if reward_model is not None:
        rewards += reward_model_score(
            prompts, responses, reward_model, reward_tokenizer, args.reasoning == 1
        )
    return rewards.to(args.device)


# ==========计算每个回答token的log概率==========
def per_token_logps(model, input_ids, attention_mask, n_keep):
    """只算最后 n_keep 个 token(回答部分)的 log p。
    logits 第 t 个位置预测第 t+1 个 token, 所以取 n_keep+1 个位置再去掉最后一个。"""
    res = model(input_ids=input_ids, attention_mask=attention_mask, logits_to_keep=n_keep + 1)
    logits = res.logits[:, :-1, :]
    target = input_ids[:, -n_keep:]
    logps = torch.gather(
        F.log_softmax(logits.float(), dim=-1), 2, target.unsqueeze(-1)
    ).squeeze(-1)
    return logps, res.aux_loss


# ==========GRPO训练一个Epoch==========
def grpo_train_epoch(epoch, loader, iters, ref_model, reward_model, reward_tokenizer, start_step=0, wandb=None):
    model.train()
    start_time = time.time()
    G = args.num_generations
    for step, batch in enumerate(loader, start=start_step + 1):
        prompts = batch["prompt"]
        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_seq_len,
            add_special_tokens=False,
        ).to(args.device)
        prompt_len = enc.input_ids.shape[1]

        # 1. 采样: 每个prompt生成G个回答 -> [B*G, P+R]
        with torch.no_grad():
            model_for_gen = model.module if isinstance(model, DistributedDataParallel) else model
            model_for_gen.eval()
            outputs = model_for_gen.generate(
                input_ids=enc.input_ids,
                attention_mask=enc.attention_mask,
                max_new_tokens=args.max_gen_len,
                do_sample=True,
                temperature=args.temperature,
                num_return_sequences=G,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            model_for_gen.train()
        completion_ids = outputs[:, prompt_len:]  # [B*G, R]
        R = completion_ids.size(1)

        # 回答mask: 第一个EOS(含)之前为1, 之后的padding为0
        is_eos = completion_ids == tokenizer.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), R, dtype=torch.long, device=args.device)
        has_eos = is_eos.any(dim=1)
        eos_idx[has_eos] = is_eos.int().argmax(dim=1)[has_eos]
        completion_mask = (
            torch.arange(R, device=args.device).unsqueeze(0) <= eos_idx.unsqueeze(1)
        ).int()
        prompt_mask = enc.attention_mask.repeat_interleave(G, dim=0)
        full_mask = torch.cat([prompt_mask, completion_mask], dim=1)

        # 2. 打分
        responses = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)
        rewards = calculate_rewards(
            [p for p in prompts for _ in range(G)], responses, reward_model, reward_tokenizer
        )  # [B*G]

        # 3. 组内标准化: 同一个prompt的G个回答互相比较
        grouped = rewards.view(-1, G)
        mean = grouped.mean(dim=1).repeat_interleave(G)
        std = grouped.std(dim=1).repeat_interleave(G)
        advantages = (rewards - mean) / (std + 1e-4)  # [B*G]

        # 4. 计算loss
        with autocast_ctx:
            logps, aux_loss = per_token_logps(model, outputs, full_mask, R)
            with torch.no_grad():
                ref_logps, _ = per_token_logps(ref_model, outputs, full_mask, R)
            # KL(policy || ref) 的无偏低方差估计(k3): exp(ref-logp) - (ref-logp) - 1 >= 0
            diff = ref_logps - logps
            per_token_kl = torch.exp(diff) - diff - 1
            # exp(logp - logp.detach()) 数值恒为1, 但梯度 = grad(logp), 即策略梯度
            per_token_loss = -(
                torch.exp(logps - logps.detach()) * advantages.unsqueeze(1)
                - args.beta * per_token_kl
            )
            loss = (
                (per_token_loss * completion_mask).sum(dim=1)
                / completion_mask.sum(dim=1).clamp(min=1)
            ).mean() + aux_loss
            loss = loss / args.accumulation_steps
        loss.backward()

        if step % args.accumulation_steps == 0:
            if args.grad_clip > 0:
                clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        if is_main_process() and (step % args.log_interval == 0 or step == iters):
            kl_val = ((per_token_kl * completion_mask).sum() / completion_mask.sum()).item()
            avg_len = completion_mask.sum(dim=1).float().mean().item()
            lr = optimizer.param_groups[0]["lr"]
            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) "
                f"loss:{loss.item() * args.accumulation_steps:.4f} reward:{rewards.mean().item():.4f} "
                f"kl_ref:{kl_val:.4f} avg_len:{avg_len:.1f} lr:{lr:.2e} "
                f"time:{(time.time() - start_time) / 60:.1f}min"
            )
            if wandb:
                wandb.log({"loss": loss.item() * args.accumulation_steps, "reward": rewards.mean().item(),
                           "kl_ref": kl_val, "avg_response_len": avg_len, "lr": lr})

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()
            moe_suffix = "_moe" if lm_config.use_moe else ""
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"
            raw = model.module if isinstance(model, DistributedDataParallel) else model
            torch.save({k: v.half() for k, v in raw.state_dict().items()}, ckp)
            lm_checkpoint(
                lm_config, weight=args.save_weight, model=model, optimizer=optimizer,
                epoch=epoch, step=step, wandb=wandb, save_dir="../checkpoints", scheduler=scheduler,
            )
            model.train()

        del outputs, completion_ids, logps, ref_logps, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyMind GRPO (Group Relative Policy Optimization)")
    parser.add_argument("--save_dir", type=str, default="../out", help="模型保存目录")
    parser.add_argument("--save_weight", default="grpo", type=str, help="保存权重的前缀名")
    parser.add_argument("--epochs", type=int, default=1, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2, help="每步多少个prompt(实际回答数=batch_size*num_generations)")
    parser.add_argument("--learning_rate", type=float, default=8e-8, help="学习率")
    parser.add_argument(
        "--device", type=str,
        default="cuda:0" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"),
        help="训练设备",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载线程数")
    parser.add_argument("--accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=1, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=10, help="模型保存间隔")
    parser.add_argument("--hidden_size", default=512, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=9, type=int, help="隐藏层数量")
    parser.add_argument("--use_moe", default=1, type=int, choices=[0, 1], help="是否使用MoE架构")
    parser.add_argument("--max_seq_len", default=66, type=int, help="Prompt最大长度")
    parser.add_argument("--max_gen_len", type=int, default=1536, help="生成的最大长度")
    parser.add_argument("--num_generations", type=int, default=8, help="每个prompt采样几个回答(组大小G)")
    parser.add_argument("--temperature", type=float, default=0.8, help="采样温度")
    parser.add_argument("--beta", type=float, default=0.02, help="KL惩罚系数")
    parser.add_argument("--data_path", type=str, default="../dataset/rlaif.jsonl", help="RLAIF数据路径")
    parser.add_argument("--reasoning", type=int, default=1, choices=[0, 1], help="推理模型(1)从reason权重开始并加格式奖励; 普通模型(0)从full_sft开始")
    parser.add_argument("--reward_model_path", type=str, default="../../internlm2-1_8b-reward",
                        help="Reward模型路径（none=不用奖励模型，只用格式规则奖励）")
    parser.add_argument("--from_resume", default=0, type=int, choices=[0, 1], help="是否自动检测&续训")
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument("--wandb_project", type=str, default="TinyMind-GRPO", help="wandb项目名")
    args = parser.parse_args()

    # ========== 1. 环境 ==========
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))
    os.makedirs(args.save_dir, exist_ok=True)

    lm_config = TinyMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
    )
    ckp_data = (
        lm_checkpoint(lm_config, weight=args.save_weight, save_dir="../checkpoints")
        if args.from_resume == 1 else None
    )

    device_type = "cuda" if "cuda" in args.device else ("mps" if "mps" in args.device else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    autocast_ctx = nullcontext() if device_type == "cpu" else torch.autocast(device_type, dtype=dtype)

    wandb = None
    if args.use_wandb and is_main_process():
        import swanlab as wandb
        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        wandb.init(
            project=args.wandb_project,
            name=f"TinyMind-GRPO-Epoch-{args.epochs}-BS-{args.batch_size}-G-{args.num_generations}-LR-{args.learning_rate}",
            id=wandb_id, resume="must" if wandb_id else None,
        )

    # ========== 2. 模型: 策略模型 + 参考模型(冻结, 用于KL) + 奖励模型(可选) ==========
    base_weight = "reason" if args.reasoning == 1 else "full_sft"
    model, tokenizer = init_model(lm_config, base_weight, device=args.device)
    tokenizer.padding_side = "left"  # 生成时prompt要右对齐, 回答才能接在同一位置之后
    ref_model, _ = init_model(lm_config, base_weight, device=args.device)
    ref_model = ref_model.eval().requires_grad_(False)

    if args.reward_model_path.lower() == "none":
        reward_model, reward_tokenizer = None, None
    else:
        reward_model = AutoModel.from_pretrained(
            args.reward_model_path, torch_dtype=torch.float16, trust_remote_code=True
        ).to(args.device).eval().requires_grad_(False)
        reward_tokenizer = AutoTokenizer.from_pretrained(args.reward_model_path, trust_remote_code=True)

    # ========== 3. 数据、优化器、学习率 ==========
    train_ds = RLAIFDataset(args.data_path, tokenizer, max_length=args.max_seq_len + args.max_gen_len)
    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None
    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)
    iters = len(DataLoader(train_ds, batch_size=args.batch_size, sampler=train_sampler))
    total_optimizer_steps = max(1, (iters // args.accumulation_steps) * args.epochs)
    scheduler = CosineAnnealingLR(optimizer, T_max=total_optimizer_steps, eta_min=args.learning_rate / 10)

    start_epoch, start_step = 0, 0
    if ckp_data:
        model.load_state_dict(ckp_data["model"])
        optimizer.load_state_dict(ckp_data["optimizer"])
        scheduler.load_state_dict(ckp_data["scheduler"])
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    if dist.is_initialized():
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])

    pin_memory = device_type == "cuda"
    for epoch in range(start_epoch, args.epochs):
        train_sampler and train_sampler.set_epoch(epoch)
        if epoch == start_epoch and start_step > 0:
            batch_sampler = SkipBatchSampler(train_sampler or range(len(train_ds)), args.batch_size, start_step)
            loader = DataLoader(train_ds, batch_sampler=batch_sampler, num_workers=args.num_workers, pin_memory=pin_memory)
            Logger(f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始")
            grpo_train_epoch(epoch, loader, len(loader) + start_step, ref_model, reward_model, reward_tokenizer, start_step, wandb)
        else:
            loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=(train_sampler is None),
                                sampler=train_sampler, num_workers=args.num_workers, pin_memory=pin_memory)
            grpo_train_epoch(epoch, loader, len(loader), ref_model, reward_model, reward_tokenizer, 0, wandb)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
