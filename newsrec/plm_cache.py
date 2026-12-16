"""Tính trước hidden state của mô hình ngôn ngữ (PLM) cho mọi tin.

Fine-tune toàn bộ PLM trên MIND-large (khoảng 3,4 triệu click, mỗi mẫu cần encode khoảng
55 tin) quá chậm với GPU miễn phí. Vì vậy ta chạy một lần các tầng dưới của PLM (đóng băng)
rồi lưu lại output, và khi huấn luyện chỉ fine-tune `finetune_layers` tầng trên cùng.
Với finetune_layers = 0, PLM được đóng băng hoàn toàn.

Với finetune_layers = "all" không cần cache: mô hình chạy toàn bộ PLM từ token (xem tokenize_news),
lớp embedding giữ cố định.

Kích thước cache = số tin × max_len × hidden × 2 byte. Với PLM 768 chiều, max_len 48:
MIND-large (161k tin) khoảng 12 GB, MIND-small (65k tin) khoảng 5 GB. Đặt biến môi trường
NEWSREC_PLM_CACHE để lưu cache ra thư mục khác (ví dụ ổ tạm của Kaggle, không tính vào 20 GB output);
cache bị thiếu sẽ được tự tạo lại khi huấn luyện.

Chạy:
    python -m newsrec.plm_cache --data data/processed/mind_large --device cuda
"""
import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from newsrec.data import MindData

DEFAULTS = {"name": "BAAI/bge-base-en-v1.5", "fields": "title_abstract", "max_len": 48, "finetune_layers": 2}


def cache_dir(data_dir, plm_cfg):
    cfg = {**DEFAULTS, **plm_cfg}
    slug = re.sub(r"[^A-Za-z0-9]+", "-", cfg["name"]).strip("-")
    override = os.environ.get("NEWSREC_PLM_CACHE")
    root = Path(override) / Path(data_dir).name if override else Path(data_dir) / "plm"
    return root / f"{slug}_{cfg['fields']}_{cfg['max_len']}_top{cfg['finetune_layers']}"


def plm_path(name):
    """Đường dẫn để nạp PLM. Khi không có mạng (ví dụ Kaggle tắt Internet), đặt NEWSREC_PLM_DIR tới thư mục chứa
    bản tải sẵn, mỗi mô hình một thư mục con tên "<tổ chức>--<tên>" (BAAI--bge-base-en-v1.5). Tên trong config
    giữ nguyên nên tên run, cache và checkpoint không đổi."""
    root = os.environ.get("NEWSREC_PLM_DIR")
    if root and not Path(name).is_absolute() and (Path(root) / name.replace("/", "--")).is_dir():
        return str(Path(root) / name.replace("/", "--"))  # tên không có tổ chức (bert-base-uncased) cũng được
    return name


def load_plm(name, **kwargs):
    from transformers import AutoModel
    return AutoModel.from_pretrained(plm_path(name), attn_implementation="eager", **kwargs)


def num_finetune_layers(value, num_layers):
    """finetune_layers trong config: số tầng trên cùng được fine-tune, hoặc "all" = mọi tầng transformer
    (cache khi đó là đầu ra của lớp embedding, lớp embedding giữ cố định)."""
    return num_layers if value == "all" else int(value)


def transformer_layers(model):
    """Danh sách các tầng transformer của mô hình kiểu BERT/RoBERTa (MiniLM, BERT, RoBERTa...)."""
    if hasattr(model, "encoder") and hasattr(model.encoder, "layer"):
        return model.encoder.layer
    raise ValueError("Chỉ hỗ trợ PLM kiểu BERT/RoBERTa (có model.encoder.layer)")


def tokenize_news(data, plm_cfg):
    """Token của mọi tin (tiêu đề, kèm tóm tắt nếu fields = title_abstract), cắt/đệm về max_len.

    Trả về dict input_ids, token_type_ids (int32) và attention_mask (bool), hàng 0 là tin padding (toàn 0).
    Kết quả được lưu cạnh cache PLM (tokens.npz) để các lần sau không phải tokenize lại.
    """
    from transformers import AutoTokenizer

    cfg = {**DEFAULTS, **plm_cfg}
    path = cache_dir(data.dir, cfg).with_name(cache_dir(data.dir, cfg).name.rsplit("_top", 1)[0] + "_tokens.npz")
    if path.exists():
        with np.load(path) as f:
            return {k: f[k] for k in f.files}
    tokenizer = AutoTokenizer.from_pretrained(plm_path(cfg["name"]))
    titles, abstracts = data.meta["title"], data.meta["abstract"]
    n, L = len(titles), cfg["max_len"]
    out = {"input_ids": np.zeros((n, L), np.int32), "token_type_ids": np.zeros((n, L), np.int32),
           "attention_mask": np.zeros((n, L), bool)}
    for start in tqdm(range(1, n, 4096), desc="tokenize"):  # chỉ số 0 là tin padding, giữ toàn 0
        idx = range(start, min(start + 4096, n))
        pair = [abstracts[i] for i in idx] if cfg["fields"] == "title_abstract" else None
        enc = tokenizer([titles[i] for i in idx], pair, max_length=L, truncation=True, padding="max_length",
                        return_tensors="np")
        out["input_ids"][idx.start : idx.stop] = enc["input_ids"]
        if "token_type_ids" in enc:
            out["token_type_ids"][idx.start : idx.stop] = enc["token_type_ids"]
        out["attention_mask"][idx.start : idx.stop] = enc["attention_mask"].astype(bool)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp.npz")  # hai tiến trình cùng tạo thì không đè file tạm của nhau
    np.savez(tmp, **out)
    tmp.replace(path)
    return out


@torch.no_grad()
def build_cache(data, plm_cfg, device="cpu", batch_size=256):
    """Dựng cache vào thư mục tạm rồi đổi tên: nhiều run chạy song song cùng cần một cache thì không ghi đè lên
    nhau (run xong sau bỏ bản của mình nếu đã có bản hoàn chỉnh)."""
    cfg = {**DEFAULTS, **plm_cfg}
    final = cache_dir(data.dir, cfg)
    out = final.with_name(f"{final.name}.tmp{os.getpid()}")
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    model = load_plm(cfg["name"]).to(device).eval()
    num_layers = len(transformer_layers(model))
    keep = num_finetune_layers(cfg["finetune_layers"], num_layers)
    if not 0 <= keep <= num_layers:
        raise ValueError(f"finetune_layers phải trong [0, {num_layers}]")

    tokens = tokenize_news(data, cfg)
    n, L, H = len(tokens["input_ids"]), cfg["max_len"], model.config.hidden_size
    states = np.lib.format.open_memmap(out / "states.npy", mode="w+", dtype=np.float16, shape=(n, L, H))
    use_amp = device.startswith("cuda")
    for start in tqdm(range(1, n, batch_size), desc="PLM cache"):  # chỉ số 0 là tin padding, giữ toàn 0
        sl = slice(start, min(start + batch_size, n))
        enc = {k: torch.from_numpy(v[sl].astype(np.int64)).to(device) for k, v in tokens.items()}
        with torch.autocast("cuda", enabled=use_amp):
            hidden = model(**enc, output_hidden_states=True).hidden_states[num_layers - keep]
        states[sl] = hidden.float().cpu().numpy().astype(np.float16)
    states.flush()
    np.save(out / "mask.npy", tokens["attention_mask"])
    (out / "meta.json").write_text(json.dumps({**cfg, "hidden_size": H, "num_layers": num_layers}, indent=2), encoding="utf-8")
    del states
    if (final / "meta.json").exists():  # run khác đã dựng xong trước
        shutil.rmtree(out, ignore_errors=True)
    else:
        shutil.rmtree(final, ignore_errors=True)  # bản dở dang (không có meta.json) của lần chạy bị ngắt
        out.rename(final)
    print(f"Đã lưu cache ({n}, {L}, {H}) vào {final}")
    return final


class PLMCache:
    """Hidden state đã tính sẵn.

    device: "cpu"  nạp toàn bộ vào RAM (mặc định)
            "mmap" đọc thẳng từ đĩa theo từng batch (khi RAM không đủ)
            "cuda" đặt lên GPU (nhanh nhất, cần đủ VRAM)
    """

    def __init__(self, directory, device="cpu"):
        directory = Path(directory)
        if not (directory / "meta.json").exists():
            raise FileNotFoundError(f"Chưa có PLM cache ở {directory}. Chạy: python -m newsrec.plm_cache")
        self.meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        self.mmap = device == "mmap"
        self.mask = torch.from_numpy(np.load(directory / "mask.npy"))
        if self.mmap:
            self.states = np.load(directory / "states.npy", mmap_mode="r")
            self.device = torch.device("cpu")
        else:
            self.states = torch.from_numpy(np.load(directory / "states.npy"))
            self.device = torch.device(device)
            if self.device.type == "cuda":
                self.states, self.mask = self.states.to(self.device), self.mask.to(self.device)

    def lookup(self, ids, device):
        ids = ids.to(self.device)
        if self.mmap:
            order = ids.numpy()
            states = torch.from_numpy(np.ascontiguousarray(self.states[order]))
        else:
            states = self.states[ids]
        return states.to(device, non_blocking=True), self.mask[ids].to(device, non_blocking=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--model", default=DEFAULTS["name"])
    parser.add_argument("--fields", default=DEFAULTS["fields"], choices=["title", "title_abstract"])
    parser.add_argument("--max-len", type=int, default=DEFAULTS["max_len"])
    parser.add_argument("--finetune-layers", type=lambda v: v if v == "all" else int(v), default=DEFAULTS["finetune_layers"],
                        help='số tầng trên cùng được fine-tune, hoặc "all"')
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    build_cache(MindData(args.data), {"name": args.model, "fields": args.fields, "max_len": args.max_len,
                                      "finetune_layers": args.finetune_layers}, args.device, args.batch_size)


if __name__ == "__main__":
    main()
