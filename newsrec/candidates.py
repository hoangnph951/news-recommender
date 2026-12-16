"""Tầng chọn ứng viên (candidate generation / retrieval) trước mô hình xếp hạng, và phép đo recall trên dev MIND-large.

Hệ thống lớn không chấm điểm cả kho bằng mô hình xếp hạng: một tầng truy xuất rẻ lấy vài trăm đến vài nghìn ứng viên từ
nhiều nguồn, rồi mới đến mô hình xếp hạng và tầng quy tắc (YouTube: Covington và cộng sự, 2016; Twitter/X 2023: khoảng
1.500 ứng viên mỗi lượt từ nhiều nguồn trong và ngoài mạng theo dõi). Ở đây có 4 nguồn, áp trên các tin còn "sống"
(xuất hiện trong WINDOW giờ gần nhất; trên dev, cửa sổ 72 giờ chứa khoảng 93% số click):

  * interest - hợp sở thích: tích vô hướng lớn nhất giữa vector tin và K vector sở thích MINER của người dùng. Điểm nội
    dung của mô hình là trung bình có trọng số của các tích này nên không vượt quá giá trị lớn nhất, vì vậy đây là
    chặn trên của phần nội dung (truy xuất đa sở thích, như hệ thống MIND của Alibaba, Li và cộng sự 2019);
  * trending - đang nổi: nhiều click nhất trong 24 giờ trước đó;
  * coclick  - đọc cùng: hàng xóm đồng-click của các tin vừa đọc (đồ thị theo ngày, chỉ chứa click của các ngày trước);
  * newest   - mới nhất: tin xuất hiện gần đây nhất.

Mỗi nguồn lấy tối đa SIZES[nguồn] tin; hợp các nguồn là tập ứng viên đưa vào mô hình xếp hạng.

    python -m newsrec.candidates --run runs/full_seed42 --data data/processed/mind_large --out runs/candidates.md

Phép đo: với các lượt hiển thị của phần báo cáo (nửa sau dev), recall = tỉ lệ tin được click nằm trong tập ứng viên
sinh ra từ toàn bộ kho tin còn sống ở thời điểm đó (không dùng danh sách ứng viên của Microsoft News).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

WINDOW = 72  # giờ
SIZES = {"interest": 500, "trending": 1000, "coclick": 100, "newest": 100}  # khoảng 1.500 ứng viên, như Twitter/X
NAMES = {"interest": "hợp sở thích", "trending": "đang nổi", "coclick": "đọc cùng", "newest": "mới nhất"}
COCLICK_HISTORY = 20  # số tin đọc gần nhất dùng để tìm hàng xóm đồng-click


@torch.no_grad()
def user_interests(model, hist_vecs, hist_ids):
    """K vector sở thích MINER [B, K, D] (cùng cách tính như lúc chấm điểm), hoặc vector người dùng [B, 1, D]."""
    enc = model.user_encoder
    mask = hist_ids != 0
    if enc.kind != "miner":
        return enc(hist_vecs, mask)[0].unsqueeze(1)
    mask = mask.clone()
    mask[:, -1] = True
    return enc.interests(enc.add_position(hist_vecs, mask), mask)[0]


def interest_scores(interests, vecs):
    """max_k <n_c, i_k> cho từng tin: interests [K, D], vecs [N, D] -> [N]."""
    return (np.asarray(vecs, dtype=np.float32) @ np.asarray(interests, dtype=np.float32).T).max(1)


def coclick_scores(ids, history, neighbors, weights):
    """Tổng trọng số đồng-click từ các tin vừa đọc tới từng tin trong ids (0 nếu không có liên hệ)."""
    acc = {}
    for h in list(history)[-COCLICK_HISTORY:]:
        if not 0 < h < len(neighbors):  # tin không có trong đồ thị (ví dụ bài mới đã đọc trong demo)
            continue
        for nb, w in zip(neighbors[h].tolist(), weights[h].tolist()):
            if nb and w > 0:
                acc[nb] = acc.get(nb, 0.0) + w
    return np.array([acc.get(int(i), 0.0) for i in ids], dtype=np.float64)


def generate(ids, signals, sizes=SIZES):
    """Hợp các nguồn. signals: tên nguồn -> điểm cùng thứ tự với ids (None: nguồn không dùng được); với trending và
    coclick chỉ lấy tin có điểm > 0. Trả về (ứng viên theo thứ tự nguồn, {id: [các nguồn đã lấy nó]})."""
    picked, order = {}, []
    for name, scores in signals.items():
        if scores is None or not len(ids):
            continue
        scores = np.asarray(scores, dtype=np.float64)
        ok = np.isfinite(scores) & ((scores > 0) if name in ("trending", "coclick") else True)
        cand = np.flatnonzero(ok)
        n = min(sizes.get(name, 0), len(cand))
        if not n:
            continue
        top = cand[np.argpartition(-scores[cand], n - 1)[:n]]
        for j in top[np.argsort(-scores[top], kind="stable")]:
            i = int(ids[j])
            if i not in picked:
                picked[i] = []
                order.append(i)
            picked[i].append(name)
    return np.array(order, dtype=np.int64), picked


# ----------------------------------------------------------------------------- phép đo trên dev
def main():
    from newsrec.config import load_config
    from newsrec.data import MindData
    from newsrec.evaluate import split_dev
    from newsrec.model import build_model

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="runs/full_seed42")
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--out", default="runs/candidates.md")
    parser.add_argument("--impressions", type=int, default=10000, help="số lượt lấy mẫu từ phần báo cáo")
    args = parser.parse_args()

    data = MindData(args.data)
    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    model = build_model(cfg, data, with_text=False).eval()
    state = torch.load(run / "best.pt", map_location="cpu")["model"]
    model.load_state_dict({k: v for k, v in state.items() if not k.startswith("news_encoder.")})
    vecs = torch.from_numpy(np.load(run / "news_vecs.npy").astype(np.float32))
    clicks, shows = data.popularity
    cum = np.hstack([np.zeros((clicks.shape[0], 1), np.int64), clicks.cumsum(1)])
    seen = shows > 0
    first = np.where(seen.any(1), seen.argmax(1), 10**9)
    nb_all, w_all, first_day = data.cf
    max_hist = cfg["model"]["max_history"]

    dev = data.split("dev")
    _, rep = split_dev(dev)
    rng = np.random.default_rng(0)
    rep = rep[[dev.labels(i).sum() > 0 for i in rep]]
    sample = np.sort(rng.choice(rep, min(args.impressions, len(rep)), replace=False))

    # Các ngân sách ứng viên để so: một nguồn riêng lẻ và hợp các nguồn với kích thước tăng dần
    configs = {
        "chỉ đang nổi, 1000": {"trending": 1000},
        "chỉ hợp sở thích, 1000": {"interest": 1000},
        "4 nguồn, 200/100/100/100": {"interest": 200, "trending": 100, "coclick": 100, "newest": 100},
        "4 nguồn, 500/500/100/100": {"interest": 500, "trending": 500, "coclick": 100, "newest": 100},
        "4 nguồn, 500/1000/100/100 (mặc định)": SIZES,
        "4 nguồn, 1000/1000/100/100": {"interest": 1000, "trending": 1000, "coclick": 100, "newest": 100},
        "4 nguồn, 2000/2000/100/100": {"interest": 2000, "trending": 2000, "coclick": 100, "newest": 100},
    }
    names = list(SIZES)
    total, in_window, top10_full = 0, 0, 0
    per_source = {n: 0 for n in names}
    res = {c: {"hit": 0, "top10": 0, "sizes": []} for c in configs}
    pool_sizes, t_gen, t_rank_pool, t_rank_cand = [], [], [], []
    for step, i in enumerate(sample):
        t = int(dev.time[i])
        hist = dev.history(i)[-max_hist:]
        clicked = set(dev.candidates(i)[dev.labels(i) == 1].tolist())
        pool = np.flatnonzero((first <= t) & (t - first <= WINDOW))
        pool = pool[pool > 0]
        pool = pool[~np.isin(pool, hist)]
        start = time.perf_counter()
        h = torch.zeros(1, max_hist, dtype=torch.long)
        if len(hist):
            h[0, -len(hist):] = torch.as_tensor(hist)
        signals = {
            "interest": interest_scores(user_interests(model, vecs[h], h)[0].numpy(), vecs[pool].numpy()) if len(hist) else None,
            "trending": (cum[pool, t] - cum[pool, max(t - 24, 0)]).astype(np.float64),
            "coclick": None,
            "newest": -(t - first[pool]).astype(np.float64),
        }
        if len(hist):
            snap = int(np.clip(t // 24 - first_day, 0, nb_all.shape[0] - 1))
            signals["coclick"] = coclick_scores(pool, hist, nb_all[snap], w_all[snap])
        cands, picked = generate(pool, signals)
        t_gen.append(time.perf_counter() - start)
        # Điểm của mô hình xếp hạng cho cả kho còn sống (điểm mỗi tin không phụ thuộc các tin khác)
        start = time.perf_counter()
        c = torch.as_tensor(pool, dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            full = model.score_vectors(vecs[h], h, vecs[c], c, torch.tensor([t]))["scores"][0].numpy()
        t_rank_pool.append(time.perf_counter() - start)
        if step < 300:
            start = time.perf_counter()
            c = torch.as_tensor(cands, dtype=torch.long).unsqueeze(0)
            with torch.no_grad():
                model.score_vectors(vecs[h], h, vecs[c], c, torch.tensor([t]))
            t_rank_cand.append(time.perf_counter() - start)
        score_of = dict(zip(pool.tolist(), full.tolist()))
        total += len(clicked)
        in_window += len(clicked & set(pool.tolist()))
        top10_full += len(clicked & set(pool[np.argsort(-full)[:10]].tolist()))
        for n in names:
            per_source[n] += sum(1 for x in clicked if n in picked.get(x, ()))
        for name, sizes in configs.items():
            ids, _ = generate(pool, signals, sizes)
            res[name]["sizes"].append(len(ids))
            res[name]["hit"] += len(clicked & set(ids.tolist()))
            top = sorted(ids.tolist(), key=lambda x: -score_of[x])[:10]
            res[name]["top10"] += len(clicked & set(top))
        pool_sizes.append(len(pool))
        if (step + 1) % 1000 == 0:
            print(f"{step + 1}/{len(sample)}", flush=True)

    out = {"impressions": int(len(sample)), "clicks": int(total), "window_hours": WINDOW, "default_sizes": SIZES,
           "mean_pool": float(np.mean(pool_sizes)), "recall_window": in_window / total, "top10_full": top10_full / total,
           "recall_per_source_default": {n: per_source[n] / total for n in names},
           "configs": {k: {"mean_candidates": float(np.mean(v["sizes"])), "recall": v["hit"] / total,
                           "top10": v["top10"] / total} for k, v in res.items()},
           "ms_generate": 1000 * float(np.mean(t_gen)), "ms_rank_pool": 1000 * float(np.mean(t_rank_pool)),
           "ms_rank_candidates_default": 1000 * float(np.mean(t_rank_cand))}
    pct = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    lines = [f"# Tầng chọn ứng viên ({args.run}; {len(sample):,} lượt có click của phần báo cáo, {total:,} tin được click)", "",
             f"Kho tin còn sống (xuất hiện trong {WINDOW} giờ trước): trung bình {out['mean_pool']:,.0f} tin, "
             f"chứa {pct(out['recall_window'])} số tin được click.", "",
             "Recall: tỉ lệ tin được click nằm trong tập ứng viên. Top-10: tỉ lệ tin được click lọt vào 10 tin đầu sau khi mô hình "
             "xếp hạng chấm tập ứng viên.", "",
             "| Tập ứng viên | Số tin TB | Recall | Top-10 |", "|---|---|---|---|",
             f"| Cả kho tin còn sống | {out['mean_pool']:,.0f} | {pct(out['recall_window'])} | {pct(out['top10_full'])} |"]
    for k, v in out["configs"].items():
        lines.append(f"| {k} | {v['mean_candidates']:,.0f} | {pct(v['recall'])} | {pct(v['top10'])} |")
    lines += ["", "Recall của từng nguồn trong cấu hình mặc định (" + "/".join(str(SIZES[n]) for n in names) + "):", "",
              "| Nguồn | Recall |", "|---|---|"]
    lines += [f"| {NAMES[n]} | {pct(out['recall_per_source_default'][n])} |" for n in names]
    lines += ["", f"Thời gian trên CPU: sinh ứng viên {out['ms_generate']:.1f} ms/lượt; mô hình xếp hạng chấm cả kho còn sống "
              f"{out['ms_rank_pool']:.1f} ms, chấm tập ứng viên mặc định {out['ms_rank_candidates_default']:.1f} ms."]
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
