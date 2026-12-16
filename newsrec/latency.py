"""Đo chi phí phục vụ của một run đã train, trên CPU một luồng (giống một máy chủ web nhỏ không có GPU).

Hệ thống chạy thật có hai việc:
  * mỗi lượt gợi ý: mã hoá lịch sử đọc thành sở thích rồi chấm điểm các tin ứng viên (vector tin đã tính sẵn);
  * mỗi tin mới đăng: chạy PLM một lần để có vector của tin (làm ngay khi tin lên trang, không cần train lại).
Kết quả ghi vào <run>/latency.json; newsrec.aspects đưa vào bảng chi phí.

    python -m newsrec.latency --run runs/full_seed42
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from newsrec.config import load_config
from newsrec.data import MindData, pad_history
from newsrec.model import build_model
from newsrec.plm_cache import plm_path


@torch.no_grad()
def measure(run, n_requests=300, n_news=50, threads=1, seed=0):
    run = Path(run)
    torch.set_num_threads(threads)
    cfg = load_config(run / "config.yaml")
    data = MindData(cfg["data"]["dir"])
    # vector tin đã tính sẵn (news_vecs.npy, ghi ra khi train xong) nên không cần dựng phần mã hoá tin
    model = build_model(cfg, data, with_text=False)
    state = torch.load(run / "best.pt", map_location="cpu")["model"]
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("news_encoder.")}, strict=False)
    model.eval()
    vecs = torch.from_numpy(np.load(run / "news_vecs.npy").astype(np.float32))
    dev = data.split("dev")
    rng = np.random.default_rng(seed)
    imps = rng.choice(len(dev), n_requests, replace=False)
    max_h = cfg["model"]["max_history"]
    times = []
    for i in imps:
        hist = torch.from_numpy(pad_history(dev.history(i), max_h))[None]
        cands = torch.from_numpy(dev.candidates(i).astype(np.int64))[None]
        t = torch.tensor([int(dev.time[i])])
        start = time.perf_counter()
        model.score_vectors(vecs[hist], hist, vecs[cands], cands, t)
        times.append(time.perf_counter() - start)
    out = {"ms_per_request": 1000 * float(np.median(times)), "ms_per_request_p95": 1000 * float(np.percentile(times, 95)),
           "candidates_per_request": float(np.mean(np.diff(dev.cand_ptr)[imps])), "threads": threads}

    plm = cfg["model"].get("plm", {})
    if cfg["model"].get("text_encoder", "plm") == "plm" and "text" in cfg["model"]["views"]:
        # tin mới: chạy toàn bộ PLM một lần (các tầng dưới được cache sẵn chỉ là mẹo lúc train)
        from transformers import AutoModel
        enc = AutoModel.from_pretrained(plm_path(plm["name"])).eval()
        ids = torch.randint(1000, 20000, (1, plm["max_len"]))
        mask = torch.ones_like(ids)
        enc(input_ids=ids, attention_mask=mask)  # khởi động
        news_times = []
        for _ in range(n_news):
            start = time.perf_counter()
            enc(input_ids=ids, attention_mask=mask)
            news_times.append(time.perf_counter() - start)
        out["ms_per_news"] = 1000 * float(np.median(news_times))
        out["news_tokens"] = plm["max_len"]
    (run / "latency.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    print(json.dumps(measure(args.run, args.requests, threads=args.threads), indent=1))


if __name__ == "__main__":
    main()
