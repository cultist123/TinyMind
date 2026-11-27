"""
TinyMind 词表训练脚本: ByteLevel BPE, 默认词表大小 6400

ByteLevel 的意思是先把文本拆成 UTF-8 字节(共 256 种)作为初始字母表,
再用 BPE 不断合并出现频率最高的相邻片段, 直到词表达到 vocab_size。
好处: 任何字符(中文、emoji、生僻字)都能被编码, 不会出现 <unk>。

用法(在 trainer/ 目录下运行):
    python train_tokenizer.py                                  # 用预训练语料训练, 输出到 ../out/tokenizer
    python train_tokenizer.py --max_lines 200000               # 只取前 20 万行, 快速试跑
    python train_tokenizer.py --save_dir ../model              # 覆盖 model/ 下的正式词表(会改变 token id, 旧权重将不能用)
"""

import argparse
import json
import os

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

# 特殊 token 的顺序决定了它们的 id: 0, 1, 2
# 要和 model/__init__.py 里的 bos_token_id=1, eos_token_id=2 对上
SPECIAL_TOKENS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]


def iter_texts(data_path, max_lines):
    """逐行读取 jsonl 里的 text 字段, 不把整个文件读进内存"""
    with open(data_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_lines and i >= max_lines:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)["text"]


def train(args):
    # 1. 模型: BPE
    tokenizer = Tokenizer(models.BPE())
    # 2. 预分词: ByteLevel, 先按正则切词再转成字节; add_prefix_space=False 让中文开头不多加空格
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    # 3. 训练器
    trainer = trainers.BpeTrainer(
        vocab_size=args.vocab_size,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),  # 256 个字节全部放进初始词表
        show_progress=True,
    )
    tokenizer.train_from_iterator(iter_texts(args.data_path, args.max_lines), trainer=trainer)
    # 4. 解码器: 把字节还原成文本
    tokenizer.decoder = decoders.ByteLevel()

    for i, tok in enumerate(SPECIAL_TOKENS):
        assert tokenizer.token_to_id(tok) == i, f"{tok} 的 id 应为 {i}"

    # 5. 包装成 HuggingFace 格式, 这样训练脚本可以直接 AutoTokenizer.from_pretrained 加载
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<|im_start|>",
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        model_max_length=32768,
        clean_up_tokenization_spaces=False,
    )
    # 对话模板沿用现有词表的, 保证 SFT/DPO/PPO 的数据格式不变
    with open(args.template_from, "r", encoding="utf-8") as f:
        hf_tokenizer.chat_template = json.load(f)["chat_template"]

    os.makedirs(args.save_dir, exist_ok=True)
    hf_tokenizer.save_pretrained(args.save_dir)
    print(f"词表已保存到 {args.save_dir}, 大小 {tokenizer.get_vocab_size()}")


def evaluate(save_dir):
    """简单检查: 编码再解码要还原原文, 并看看压缩率"""
    tok = AutoTokenizer.from_pretrained(save_dir)
    messages = [
        {"role": "system", "content": "你是TinyMind，一个小巧但有用的语言模型。"},
        {"role": "user", "content": "你好，请介绍一下你自己。"},
        {"role": "assistant", "content": "我是TinyMind，很高兴为你服务！Hello 🙂"},
    ]
    text = tok.apply_chat_template(messages, tokenize=False)
    ids = tok(text)["input_ids"]
    decoded = tok.decode(ids)
    print("对话模板渲染结果:\n" + text)
    print(f"字符数 {len(text)}, token 数 {len(ids)}, 平均每个 token {len(text) / len(ids):.2f} 个字符")
    print("编码-解码一致:", decoded == text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TinyMind ByteLevel BPE Tokenizer Training")
    parser.add_argument("--data_path", type=str, default="../dataset/pretrain_t2t_mini.jsonl", help="训练语料(jsonl, 每行含 text 字段)")
    parser.add_argument("--save_dir", type=str, default="../out/tokenizer", help="输出目录")
    parser.add_argument("--vocab_size", type=int, default=6400, help="词表大小")
    parser.add_argument("--max_lines", type=int, default=0, help="最多读取多少行, 0 表示全部")
    parser.add_argument("--template_from", type=str, default="../model/tokenizer_config.json", help="从哪个 tokenizer_config.json 复制对话模板")
    args = parser.parse_args()

    train(args)
    evaluate(args.save_dir)
