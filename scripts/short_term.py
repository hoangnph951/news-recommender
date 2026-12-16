"""Kiểm tra sở thích ngắn hạn trên hệ thống chính: embedding vị trí làm gì, và tin cuối lịch sử có dự báo click tốt hơn không.

Trên các lượt của phần báo cáo (nửa sau dev) có lịch sử đủ 50 tin:
  * attention của User Encoder lên từng vị trí tính từ cuối lịch sử, khi giữ và khi đặt embedding vị trí = 0;
  * AUC của cosine(tin ứng viên, tin ở vị trí d tính từ cuối) - tin ở vị trí nào dự báo click tốt nhất.
Ghi runs/short_term.json; scripts/report_figures.py vẽ thành Hình 5.3.

    python scripts/short_term.py --run runs/full_seed42 --n 6000
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from newsrec.config import load_config
from newsrec.data import MindData, pad_history
from newsrec.evaluate import split_dev
from newsrec.model import build_model


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/full_seed42")
    p.add_argument("--n", type=int, default=6000)
    p.add_argument("--out", default="runs/short_term.json")
    args = p.parse_args()
    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    data = MindData(cfg["data"]["dir"])
    model = build_model(cfg, data, with_text=False)
    state = torch.load(run / "best.pt", map_location="cpu")["model"]
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("news_encoder.")}, strict=False)
    model.eval()
    vecs = torch.from_numpy(np.load(run / "news_vecs.npy").astype(np.float32))
    unit = torch.nn.functional.normalize(vecs, dim=-1)
    H = cfg["model"]["max_history"]
    dev = data.split("dev")
    _, rep = split_dev(dev)
    full = np.array([i for i in rep if len(dev.history(i)) >= H])
    imps = np.random.default_rng(0).choice(full, min(args.n, len(full)), replace=False)
    pos = model.user_encoder.position.data.clone()
    att = {"pos": np.zeros(H), "nopos": np.zeros(H)}
    auc = {"pos": [], "nopos": []}
    by_dist = [[] for _ in range(H)]
    for i in imps:
        y = dev.labels(i)
        if y.min() == y.max():
            continue
        hist = torch.from_numpy(pad_history(dev.history(i), H))[None]
        c = torch.from_numpy(dev.candidates(i).astype(np.int64))[None]
        t = torch.tensor([int(dev.time[i])])
        for key in att:
            model.user_encoder.position.data = pos if key == "pos" else torch.zeros_like(pos)
            out = model.score_vectors(vecs[hist], hist, vecs[c], c, t, return_weights=True)
            att[key] += out["weights"][0].mean(0).numpy()
            auc[key].append(roc_auc_score(y, out["scores"][0].numpy()))
        cos = (unit[c[0]] @ unit[hist[0]].T).numpy()
        for j in range(H):
            by_dist[j].append(roc_auc_score(y, cos[:, j]))
    model.user_encoder.position.data = pos
    n = len(auc["pos"])
    res = {
        "impressions": n, "report_impressions_full_history": int(len(full)),
        "position_norm_by_distance": pos.norm(dim=1).flip(0).tolist(),  # phần tử 0 = tin đọc gần nhất
        "news_vec_norm": float(vecs[1:].norm(dim=1).mean()),
        "attention_by_distance": {k: (v / n)[::-1].tolist() for k, v in att.items()},
        "auc": {k: 100 * float(np.mean(v)) for k, v in auc.items()},
        "cos_auc_by_distance": [100 * float(np.mean(x)) for x in by_dist][::-1],
        "lambda": float(model.recent_sim.weight) if model.recent_sim is not None else None,
    }
    Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("impressions", "auc", "lambda")}, indent=1))


if __name__ == "__main__":
    main()
