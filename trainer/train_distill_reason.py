"""
TinyMind 黑盒蒸馏(推理)脚本

"黑盒蒸馏": 老师是大模型, 但我们只拿得到它生成的文本, 拿不到 logits。
做法就是用老师写的"思考过程 + 回答"做 SFT, 让学生(TinyMind)模仿。
数据: SFT 数据里的 reasoning_content 字段(大模型的思考过程), 由 ReasonDataset 改写成
    <think>\n思考\n</think>\n<answer>\n回答\n</answer>
和普通 SFT 的区别:
    1. 数据格式带 <think>/<answer> 标签
    2. 标签 token 的 loss 乘以 --tag_weight(默认 10), 让模型尽快学会这个格式,
       因为后面 PPO/GRPO 的格式奖励就是检查这四个标签
输入: ../out/full_sft_512.pth    输出: ../out/reason_512.pth(PPO/GRPO 在 --reasoning 1 时从它开始)
"""
import os
import sys

__package__ = "trainer"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import argparse  # 命令行参数解析
import time  # 时间统计
import warnings  # 警告控制
import torch
import torch.distributed as dist  # 分布式训练支持
from contextlib import nullcontext  # 上下文管理器
from torch import optim  # 优化器
from torch.nn.parallel import DistributedDataParallel  # 分布式数据并行
from torch.utils.data import DataLoader, DistributedSampler  # 数据加载器

from model import TinyMindConfig
from dataset.lm_dataset import ReasonDataset
import torch.nn.functional as F
from trainer.trainer_utils import (  # 训练工具函数
    get_lr,
    Logger,
    is_main_process,
    lm_checkpoint,
    init_distributed_mode,
    setup_seed,
    init_model,
    SkipBatchSampler,
)

# 忽略警告信息，保持输出清洁
warnings.filterwarnings("ignore")


def tag_weight_mask(labels, tag_ids_list, tag_weight):
    """标签 token 所在位置权重为 tag_weight, 其余为 1。
    标签会被切成多个 token(如 <think> -> [<, think, >]), 所以按整段子序列匹配。"""
    weights = torch.ones_like(labels, dtype=torch.float)
    L = labels.size(1)
    for tag in tag_ids_list:
        k = len(tag)
        if L < k:
            continue
        # windows: [B, L-k+1, k], 每个起点往后取 k 个 token
        windows = labels.unfold(1, k, 1)
        match = (windows == tag.to(labels.device)).all(dim=-1)  # [B, L-k+1]
        for o in range(k):
            weights[:, o : o + L - k + 1][match] = tag_weight
    return weights


def train_epoch(epoch, loader, iters, start_step=0, wandb=None):
    start_time = time.time()
    #遍历数据批次循环
    for step, (input_ids, labels, attention_mask) in enumerate(loader, start=start_step + 1):
        # 将数据移动到指定的设备（如GPU）
        # 和预训练的区别只在数据: labels 里只有 assistant 回答部分是真实 token, 其余是 -100, 不参与 loss
        input_ids = input_ids.to(args.device)
        attention_mask = attention_mask.to(args.device)
        labels = labels.to(args.device)

        lr = get_lr(
            epoch*iters + step,
            args.epochs*iters,
            args.learning_rate
        )

        for param_group in optimizer.param_groups:
            param_group['lr'] = lr #更新优化器学习率

        with autocast_ctx:
            #向前传播
            res = model(input_ids=input_ids, attention_mask=attention_mask)
            # 逐 token 计算交叉熵, 再按权重加权(标签 token 权重大)
            shift_logits = res.logits[:, :-1, :]
            shift_labels = labels[:, 1:]
            token_loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)).float(),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(shift_labels)
            valid = (shift_labels != -100).float()
            weights = tag_weight_mask(shift_labels, tag_ids_list, args.tag_weight) * valid
            loss = (token_loss * weights).sum() / weights.sum().clamp(min=1.0)
            loss = loss + res.aux_loss
            loss = loss / args.accumulation_steps# 梯度累积，将loss除以累积步数,平均化损失,适应梯度累计
        #反向传播
        scaler.scale(loss).backward()
        # 梯度累积，每累积一定步数后更新参数
        if (step + 1) % args.accumulation_steps == 0:
            scaler.unscale_(optimizer)#在梯度剪裁前取消缩放
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer) #更新参数
            scaler.update() #更新缩放器
            optimizer.zero_grad(set_to_none=True)#清零梯度
        if step % args.log_interval == 0 or step == iters:
            spend_time = time.time() - start_time
            current_loss = loss.item() * args.accumulation_steps  # 恢复真实损失值
            current_lr = optimizer.param_groups[-1]["lr"]  # 当前学习率

            eta_min = spend_time / (step + 1) * iters // 60 - spend_time // 60

            Logger(
                f"Epoch:[{epoch + 1}/{args.epochs}]({step}/{iters}) loss:{current_loss:.6f} lr:{current_lr:.12f} epoch_Time:{eta_min}min:"
            )

            # 记录到实验跟踪系统
            if wandb:
                wandb.log(
                    {"loss": current_loss, "lr": current_lr, "epoch_Time": eta_min}
                )

        if (step % args.save_interval == 0 or step == iters) and is_main_process():
            model.eval()  # 切换到评估模式

            # 构建保存路径
            moe_suffix = (
                "_moe" if hasattr(lm_config, "use_moe") and lm_config.use_moe else ""
            )
            ckp = f"{args.save_dir}/{args.save_weight}_{lm_config.hidden_size}{moe_suffix}.pth"

            # 📚 分布式模型保存知识点
            # DDP模型需要通过.module访问真正的模型
            if isinstance(model, torch.nn.parallel.DistributedDataParallel):
                state_dict = model.module.state_dict()
            else:
                state_dict = model.state_dict()

            # 📚 半精度保存知识点
            # 将float32参数转为float16，减少存储空间
            state_dict = {k: v.half() for k, v in state_dict.items()}
            torch.save(state_dict, ckp)

            # 保存完整训练状态
            lm_checkpoint(
                lm_config,
                weight=args.save_weight,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                epoch=epoch,
                step=step,
                wandb=wandb,
                save_dir="../checkpoints",
            )

            model.train()  # 恢复训练模式
            del state_dict

        del input_ids, labels, res, loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyMind Reasoning Distillation (black-box)")

    # ========== 基础训练参数 ==========
    parser.add_argument(
        "--save_dir", type=str, default="../out", help="模型保存目录"
    )  # ！修正：原"out"缺少../前缀
    parser.add_argument(
        "--save_weight", default="reason", type=str, help="保存权重的前缀名"
    )
    parser.add_argument(
        "--epochs", type=int, default=1, help="训练轮数"
    )
    parser.add_argument("--batch_size", type=int, default=16, help="batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-6, help="初始学习率（在SFT权重上继续微调，比SFT更小）")

    # ========== 硬件和性能参数 ==========
    parser.add_argument(
        "--device",
        type=str,
        # ！适配：优先 CUDA，其次 Mac 的 MPS，最后 CPU
        default="cuda:0"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu"),
        help="训练设备",
    )
    parser.add_argument("--dtype", type=str, default="bfloat16", help="混合精度类型")
    parser.add_argument("--num_workers", type=int, default=1, help="数据加载线程数")

    # ========== 训练策略参数 ==========
    parser.add_argument(
        "--accumulation_steps", type=int, default=1, help="梯度累积步数"
    )
    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪阈值")
    parser.add_argument("--log_interval", type=int, default=100, help="日志打印间隔")
    parser.add_argument("--save_interval", type=int, default=100, help="模型保存间隔")

    # ========== 模型架构参数 ==========
    parser.add_argument("--hidden_size", default=512, type=int, help="隐藏层维度")
    parser.add_argument("--num_hidden_layers", default=9, type=int, help="隐藏层数量")
    parser.add_argument(
        "--max_seq_len", default=1024, type=int, help="训练的最大截断长度"
    )
    parser.add_argument(
        "--tag_weight", type=float, default=10.0, help="<think>/<answer>等标签token的loss权重"
    )
    parser.add_argument(
        "--use_moe",
        default=1,
        type=int,
        choices=[0, 1],
        help="是否使用MoE架构（0=否，1=是）",
    )

    # ========== 数据和恢复参数 ==========
    parser.add_argument(
        "--data_path",
        type=str,
        default="../dataset/sft_t2t_mini.jsonl",
        help="SFT数据路径",
    )
    parser.add_argument(
        "--from_weight",
        default="full_sft",
        type=str,
        help="基于哪个权重训练，默认在SFT权重上蒸馏",
    )
    parser.add_argument(
        "--from_resume",
        default=0,
        type=int,
        choices=[0, 1],
        help="是否自动检测&续训（0=否，1=是）",
    )

    # ========== 实验跟踪参数 ==========
    parser.add_argument("--use_wandb", action="store_true", help="是否使用wandb")
    parser.add_argument(
        "--wandb_project", type=str, default="TinyMind-Distill-Reason", help="wandb项目名"
    )

    # 解析命令行参数
    args = parser.parse_args()

    # ========== 1. 初始化环境和随机种子 ==========
    """
    📚 分布式训练初始化知识点：
    - local_rank: 当前进程在本机上的GPU编号
    - 随机种子: 确保不同进程有不同但可复现的随机序列
    - 这样既保证了随机性，又保证了可复现性
    """
    local_rank = init_distributed_mode()
    if dist.is_initialized():
        args.device = f"cuda:{local_rank}"  # 分布式训练时使用对应的GPU

    # 📚 随机种子设置知识点
    # 不同进程使用不同的种子，避免数据采样完全相同
    # 42是基础种子，每个进程加上自己的rank保证不同
    setup_seed(42 + (dist.get_rank() if dist.is_initialized() else 0))

    # ========== 2. 配置目录、模型参数、检查点 ==========
    """
    📚 模型配置和检查点管理：
    - 创建保存目录
    - 构建模型配置对象
    - 尝试加载断点续训数据
    """
    os.makedirs(args.save_dir, exist_ok=True)  # 确保保存目录存在

    # 创建TinyMind模型配置
    lm_config = TinyMindConfig(
        hidden_size=args.hidden_size,
        num_hidden_layers=args.num_hidden_layers,
        use_moe=bool(args.use_moe),
    )

    # 📚 断点续训知识点
    # 如果开启了断点续训，尝试加载之前的训练状态
    ckp_data = (
        lm_checkpoint(
            lm_config, weight=args.save_weight, save_dir="../checkpoints"
        )  # ！修正：原"checkpoints"缺少../前缀
        if args.from_resume == 1
        else None
    )

    # ========== 3. 设置混合精度 ==========
    """
    📚 混合精度训练知识点：
    - bfloat16: Google开发，数值范围大，更稳定
    - float16: 标准半精度，节省内存但可能溢出
    - autocast: 自动选择精度，关键运算用float32
    """
    # ！适配：识别 mps
    device_type = (
        "cuda" if "cuda" in args.device else ("mps" if "mps" in args.device else "cpu")
    )
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16

    # 📚 上下文管理器知识点
    # CPU不支持autocast，使用nullcontext作为空操作
    # ！适配：torch.autocast 同时支持 cuda 和 mps
    autocast_ctx = (
        nullcontext() if device_type == "cpu" else torch.autocast(device_type, dtype=dtype)
    )

    # ========== 4. 配置WandB实验跟踪 ==========
    """
    📚 实验跟踪系统知识点：
    - WandB: 实验管理平台，记录训练过程
    - SwanLab: 国产替代方案
    - 支持断点续训时恢复到同一个实验
    """
    wandb = None
    if args.use_wandb and is_main_process():
        # 使用SwanLab作为WandB的替代
        import swanlab as wandb

        # 📚 实验恢复知识点
        # 如果有检查点数据，获取之前的wandb_id来恢复实验
        wandb_id = ckp_data.get("wandb_id") if ckp_data else None
        resume = "must" if wandb_id else None  # 必须恢复到指定实验

        # 构建实验名称，包含关键超参数
        wandb_run_name = f"TinyMind-Distill-Reason-Epoch-{args.epochs}-BatchSize-{args.batch_size}-LearningRate-{args.learning_rate}"
        wandb.init(
            project=args.wandb_project, name=wandb_run_name, id=wandb_id, resume=resume
        )

    # ========== 5. 定义模型、数据、优化器 ==========
    """
    📚 训练组件初始化：
    - 模型: 根据配置创建TinyMind模型
    - 数据集: 加载预训练数据
    - 采样器: 分布式训练的数据分配
    - 优化器: AdamW优化器
    - 缩放器: 混合精度训练的梯度缩放
    """
    # 初始化模型和分词器
    model, tokenizer = init_model(lm_config, args.from_weight, device=args.device)

    train_ds = ReasonDataset(args.data_path, tokenizer, max_length=args.max_seq_len)
    # 四个标签各自切成的 token 序列, 用于加权
    tag_ids_list = [
        torch.tensor(tokenizer(t, add_special_tokens=False).input_ids)
        for t in ["<think>", "</think>", "<answer>", "</answer>"]
    ]

    train_sampler = DistributedSampler(train_ds) if dist.is_initialized() else None

    # ！适配：只有 cuda + float16 才需要梯度缩放
    scaler = torch.amp.GradScaler(
        enabled=(device_type == "cuda" and args.dtype == "float16")
    )

    optimizer = optim.AdamW(model.parameters(), lr=args.learning_rate)

    start_epoch, start_step = 0, 0
    if ckp_data:
        # 恢复模型参数
        model.load_state_dict(ckp_data["model"])
        # 恢复优化器状态（动量、方差估计等）
        optimizer.load_state_dict(ckp_data["optimizer"])
        # 恢复梯度缩放器状态
        scaler.load_state_dict(ckp_data["scaler"])
        # 恢复训练进度
        start_epoch = ckp_data["epoch"]
        start_step = ckp_data.get("step", 0)

    if dist.is_initialized():
        # 📚 RoPE位置编码特殊处理
        # freqs_cos, freqs_sin是位置编码缓存，不需要梯度同步
        model._ddp_params_and_buffers_to_ignore = {"freqs_cos", "freqs_sin"}
        model = DistributedDataParallel(model, device_ids=[local_rank])

    pin_memory = device_type == "cuda"  # ！适配：pin_memory 只对 cuda 有用

    for epoch in range(start_epoch, args.epochs):
        # 📚 分布式采样器epoch设置
        # 每个epoch设置不同的随机种子，确保数据顺序随机化
        if train_sampler:
            train_sampler.set_epoch(epoch)

        # 📚 断点续训逻辑
        if epoch == start_epoch and start_step > 0:  # 第一个epoch且存在检查点
            # 使用跳批采样器，跳过已训练的数据
            batch_sampler = SkipBatchSampler(
                train_sampler or range(len(train_ds)), args.batch_size, start_step
            )
            loader = DataLoader(
                train_ds,
                batch_sampler=batch_sampler,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
            )
            Logger(
                f"Epoch [{epoch + 1}/{args.epochs}]: 跳过前{start_step}个step，从step {start_step + 1}开始"
            )
            train_epoch(epoch, loader, len(loader) + start_step, start_step, wandb)
        else:  # 默认从头开始
            loader = DataLoader(
                train_ds,
                batch_size=args.batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                num_workers=args.num_workers,
                pin_memory=pin_memory,
            )
            train_epoch(epoch, loader, len(loader), 0, wandb)

    # ========== 清理分布式进程 ==========
    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()
