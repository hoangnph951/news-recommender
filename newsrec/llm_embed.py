"""Vector văn bản của mọi tin từ một mô hình embedding lớn (đóng băng), ví dụ Qwen3-Embedding-8B.

Mô hình kiểu decoder (Qwen3-Embedding) lấy hidden state của token CUỐI làm vector (last-token pooling, đệm bên
trái), rồi chuẩn hoá L2. Tính một lần (GPU lớn: khoảng 20-40 phút cho 130 nghìn tin MIND-large với 8B tham số),
lưu ra <NEWSREC_PLM_CACHE hoặc data/plm>/llm_<tên>_<max_len>.npy và dùng lại cho mọi run (model.text_encoder: emb).

Chạy:
    python -m newsrec.llm_embed --data data/processed/mind_large --model Qwen/Qwen3-Embedding-8B
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from newsrec.data import MindData
from newsrec.plm_cache import plm_path

DEFAULTS = {"name": "Qwen/Qwen3-Embedding-8B", "max_len": 96, "batch_size": 128}


def emb_path(data_dir, cfg):
    cfg = {**DEFAULTS, **cfg}
    slug = re.sub(r"[^A-Za-z0-9]+", "-", cfg["name"]).strip("-")
    override = os.environ.get("NEWSREC_PLM_CACHE")
    root = Path(override) / Path(data_dir).name if override else Path(data_dir) / "plm"
    return root / f"llm_{slug}_{cfg['max_len']}.npy"


def news_texts(data):
    titles, abstracts = data.meta["title"], data.meta["abstract"]
    return [f"{t}. {a}" if a else t for t, a in zip(titles, abstracts)]


@torch.no_grad()
def compute(data, cfg, device=None):
    from transformers import AutoModel, AutoTokenizer

    cfg = {**DEFAULTS, **cfg}
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    path = plm_path(cfg["name"])
    tokenizer = AutoTokenizer.from_pretrained(path, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if str(device).startswith("cuda") else torch.float32
    model = AutoModel.from_pretrained(path, torch_dtype=dtype, attn_implementation="sdpa").to(device).eval()

    texts = news_texts(data)
    n, L = len(texts), cfg["max_len"]
    ids = tokenizer(texts[1:], max_length=L, truncation=True)["input_ids"]  # chỉ số 0 là tin padding
    # Token cuối phải là token đặc biệt kết thúc câu để vector của nó tóm được cả câu. Tokenizer của Qwen3-Embedding
    # tự thêm <|endoftext|> (khác eos_token <|im_end|>), BERT tự thêm [SEP]: khi đó giữ nguyên. Chỉ thêm EOS khi
    # tokenizer không tự kết thúc bằng token đặc biệt.
    special = set(tokenizer.all_special_ids)
    if tokenizer.eos_token_id is not None and not all(x and x[-1] in special for x in ids[:100]):
        eos = tokenizer.eos_token_id
        ids = [x if x and x[-1] == eos else x[: L - 1] + [eos] for x in ids]
    order = np.argsort([len(x) for x in ids])[::-1]  # dài trước: lỗi hết bộ nhớ (nếu có) xảy ra ngay từ đầu
    out = np.zeros((n, model.config.hidden_size), dtype=np.float16)
    for start in tqdm(range(0, len(order), cfg["batch_size"]), desc=f"LLM embed {cfg['name']}"):
        idx = order[start : start + cfg["batch_size"]]
        enc = tokenizer.pad({"input_ids": [ids[i] for i in idx]}, return_tensors="pt").to(device)
        h = model(**enc).last_hidden_state[:, -1]  # đệm bên trái: vị trí cuối là token thật cuối cùng
        out[idx + 1] = torch.nn.functional.normalize(h.float(), dim=-1).cpu().numpy()
    return out


def llm_vectors(data, cfg, device=None):
    """Vector [số tin, D] (fp16) đã lưu; chưa có thì tính và lưu (cần GPU với mô hình lớn)."""
    path = emb_path(data.dir, cfg)
    if not path.exists():
        vecs = compute(data, cfg, device)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npy")  # hai run cùng tính thì không đè file của nhau
        np.save(tmp, vecs)
        tmp.replace(path)
        print(f"Đã lưu {vecs.shape} vào {path}")
    return np.load(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--model", default=DEFAULTS["name"])
    parser.add_argument("--max-len", type=int, default=DEFAULTS["max_len"])
    parser.add_argument("--batch-size", type=int, default=DEFAULTS["batch_size"])
    args = parser.parse_args()
    llm_vectors(MindData(args.data), {"name": args.model, "max_len": args.max_len, "batch_size": args.batch_size})


if __name__ == "__main__":
    main()
