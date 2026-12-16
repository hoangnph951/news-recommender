"""Quy tắc sau mô hình của demo và phép đo của chúng trên dev MIND-large.

Demo dùng hai quy tắc, đều dựa trên cosine giữa hai vector tin của chính mô hình (> SAME_STORY: cùng một bản tin):
  * bỏ bản tin trùng nhau trong cùng danh sách (nhiều báo cùng đăng một sự kiện);
  * bỏ tin gần như trùng với một trong RECENT tin người dùng vừa đọc (mô hình không làm việc này: phần "độ giống với
    các tin đọc gần nhất" của nó còn cộng điểm cho tin giống tin vừa đọc).

Phép đo thêm (chưa dùng trong demo): tin đã hiện cho người dùng mà họ không bấm thì lần sau có ít được bấm hơn không,
và trừ điểm những tin đó thì độ chính xác thay đổi thế nào: s' = z(s) - gamma * log(1 + số lần đã bỏ qua), gamma chọn
trên phần chọn (nửa đầu dev) theo AUC. Mọi con số báo cáo tính trên phần báo cáo (nửa sau dev), như Mục 4.

    python -m newsrec.heuristics --run runs/full_seed42 --data data/processed/mind_large --out runs/heuristics.md

Số lần bỏ qua chỉ đếm được cho người dùng đã có trong train: dữ liệu đã tiền xử lý gộp mọi người dùng mới vào mã 0.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from newsrec.data import MindData
from newsrec.evaluate import split_dev
from newsrec.metrics import NAMES, per_impression, summarize

SAME_STORY = 0.96   # cosine giữa hai vector tin: cao hơn thì coi là cùng một bản tin
RECENT = 20         # số tin đọc gần nhất dùng cho quy tắc "trùng với tin vừa đọc"


def zscore(x):
    x = np.asarray(x, dtype=np.float64)
    sd = x.std()
    return (x - x.mean()) / sd if sd > 1e-9 else np.zeros_like(x)


def fatigue(scores, ignored, gamma):
    """Điểm sau khi trừ phần phạt cho các tin người dùng đã thấy mà không bấm."""
    return zscore(scores) - gamma * np.log1p(np.asarray(ignored, dtype=np.float64))


def unit(vecs):
    vecs = np.asarray(vecs, dtype=np.float32)
    return vecs / np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-9)


def demote_duplicates(order, vecs, threshold=SAME_STORY):
    """Giữ thứ tự, nhưng tin trùng (cosine > ngưỡng) với một tin đã giữ ở trên bị đẩy xuống cuối.
    order: chỉ số dòng trong vecs. Trả về (thứ tự mới, số tin bị đẩy)."""
    order = np.asarray(order)
    if len(order) < 2:
        return order, 0
    u = unit(vecs[order])
    sim = u @ u.T
    kept, dup = [], []
    for pos in range(len(order)):
        (dup if kept and sim[pos, kept].max() > threshold else kept).append(pos)
    return order[kept + dup], len(dup)


def ignored_counts(train, dev, num_news):
    """Với mỗi ứng viên của dev: số lượt hiển thị TRƯỚC đó (train và phần trước của dev) mà cùng người dùng đã thấy
    cùng tin này và không bấm. Người dùng mã 0 (không có trong train) luôn được đếm 0."""
    def rows(beh, offset):
        imp = np.repeat(np.arange(len(beh), dtype=np.int64), np.diff(beh.cand_ptr))
        return beh.user[imp].astype(np.int64), beh.cand.astype(np.int64), beh.label.astype(np.int8), \
            beh.time[imp].astype(np.int64), imp + offset

    du, dc, dl, dt, di = rows(dev, len(train))
    dkey = du * num_news + dc
    known = du > 0
    tu, tc, tl, tt, ti = rows(train, 0)
    tkey = tu * num_news + tc
    keep = (tu > 0) & np.isin(tkey, np.unique(dkey[known]))
    key = np.concatenate([tkey[keep], dkey[known]])
    ign = np.concatenate([(tl[keep] == 0), (dl[known] == 0)]).astype(np.int64)
    seq = np.concatenate([ti[keep], di[known]])
    time = np.concatenate([tt[keep], dt[known]])
    is_dev = np.concatenate([np.zeros(keep.sum(), bool), np.ones(known.sum(), bool)])
    pos_in_dev = np.concatenate([np.full(keep.sum(), -1), np.flatnonzero(known)])
    order = np.lexsort((seq, time, key))
    key, ign, is_dev, pos_in_dev = key[order], ign[order], is_dev[order], pos_in_dev[order]
    cum = np.cumsum(ign) - ign                     # số lần bỏ qua trước dòng này, tính từ đầu mảng
    start = np.r_[0, np.flatnonzero(key[1:] != key[:-1]) + 1]
    group_first = np.repeat(start, np.diff(np.r_[start, len(key)]))
    prior = cum - cum[group_first]                 # trừ phần thuộc các nhóm (người, tin) trước
    out = np.zeros(len(dc), dtype=np.int64)
    out[pos_in_dev[is_dev]] = prior[is_dev]
    return out


def take(beh, arr, impressions):
    return np.concatenate([arr[beh.cand_ptr[i] : beh.cand_ptr[i + 1]] for i in impressions])


def subptr(beh, impressions):
    return np.r_[0, np.cumsum(beh.cand_ptr[impressions + 1] - beh.cand_ptr[impressions])]


def report(labels, scores, ptr, mask=None):
    return {k: 100 * v for k, v in summarize(per_impression(labels, scores, ptr), mask).items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="runs/full_seed42")
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--out", default="runs/heuristics.md")
    parser.add_argument("--gammas", type=float, nargs="+", default=[0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6])
    args = parser.parse_args()

    data = MindData(args.data)
    dev, train = data.split("dev"), data.split("train")
    scores = np.load(Path(args.run) / "dev_scores.npy").astype(np.float64)
    vecs_u = unit(np.load(Path(args.run) / "news_vecs.npy"))
    sel, rep = split_dev(dev)
    out, lines = {}, [f"# Quy tắc sau mô hình ({args.run}, phần báo cáo của dev: {len(rep):,} lượt)", ""]
    lab_r, sc_r, cand_r = take(dev, dev.label, rep), take(dev, scores, rep), take(dev, dev.cand, rep)
    ptr_r = subptr(dev, rep)
    base = report(lab_r, sc_r, ptr_r)

    # 1. Bản tin trùng nhau trong danh sách ứng viên
    n_dup, top10_dup = [], []
    for a, b in zip(ptr_r[:-1], ptr_r[1:]):
        order = np.argsort(-sc_r[a:b], kind="stable")
        n_dup.append(demote_duplicates(order, vecs_u[cand_r[a:b]])[1])
        top10_dup.append(demote_duplicates(order[:10], vecs_u[cand_r[a:b]])[1])
    n_dup, top10_dup = np.array(n_dup), np.array(top10_dup)
    lines += ["## 1. Bản tin trùng nhau (cosine giữa hai vector tin > 0,96)", "",
              f"- lượt có ít nhất một cặp tin trùng trong danh sách ứng viên: {(n_dup > 0).mean():.2%}",
              f"- lượt có tin trùng trong 10 tin đầu của mô hình: {(top10_dup > 0).mean():.2%}", ""]
    out["duplicates"] = {"share_any": float((n_dup > 0).mean()), "share_top10": float((top10_dup > 0).mean())}

    # 2. Tin gần như trùng với một trong RECENT tin đọc gần nhất
    near = np.zeros(len(cand_r), dtype=bool)
    kind = np.full(len(cand_r), "", dtype=object)  # chính tin đã đọc / cùng tiêu đề, mã khác / bài khác
    title = [t.strip().lower() for t in data.meta["title"]]
    for k, i in enumerate(rep):
        hist = dev.history(i)[-RECENT:]
        a, b = ptr_r[k], ptr_r[k + 1]
        if len(hist):
            sim = vecs_u[cand_r[a:b]] @ vecs_u[hist].T
            near[a:b] = sim.max(1) > SAME_STORY
            for j in np.flatnonzero(near[a:b]):
                c, h = cand_r[a + j], hist[int(sim[j].argmax())]
                kind[a + j] = "chính tin đã đọc" if c == h else ("cùng tiêu đề, mã khác" if title[c] == title[h] else "bài khác")
    lines += [f"## 2. Tin gần như trùng với một trong {RECENT} tin đọc gần nhất", "",
              "| Ứng viên | Số lượng | Tỉ lệ click |", "|---|---|---|",
              f"| Còn lại | {(~near).sum():,} | {lab_r[~near].mean():.2%} |",
              f"| Gần như trùng với tin đã đọc ({near.mean():.3%} số ứng viên) | {near.sum():,} | {lab_r[near].mean():.2%} |"]
    out["near_read"] = {"share": float(near.mean()), "ctr_near": float(lab_r[near].mean()) if near.any() else None,
                        "ctr_other": float(lab_r[~near].mean()), "kinds": {}}
    for name in ("chính tin đã đọc", "cùng tiêu đề, mã khác", "bài khác"):
        m = kind == name
        if m.any():
            lines.append(f"| trong đó: {name} | {m.sum():,} | {lab_r[m].mean():.2%} |")
            out["near_read"]["kinds"][name] = {"count": int(m.sum()), "ctr": float(lab_r[m].mean())}
    lines.append("")

    # 3. Tin đã hiện mà người dùng không bấm (chưa dùng trong demo)
    print("đếm số lần bỏ qua ...", flush=True)
    ignored = ignored_counts(train, dev, int(data.info["num_news"]))
    ign_r = take(dev, ignored, rep)
    known_r = take(dev, np.repeat(dev.user, np.diff(dev.cand_ptr)), rep) > 0
    lines += ["## 3. Tin đã hiện mà người dùng không bấm (chỉ người dùng đã có trong train)", "",
              "| Số lần đã bỏ qua trước đó | Tỉ lệ ứng viên | Tỉ lệ click |", "|---|---|---|"]
    ctr = {}
    for lo, hi in [(0, 0), (1, 1), (2, 2), (3, 3), (4, 5), (6, 10**9)]:
        m = known_r & (ign_r >= lo) & (ign_r <= hi)
        name = f"{lo}" if lo == hi else (f"{lo}-{hi}" if hi < 10**9 else f">= {lo}")
        ctr[name] = {"share": float(m.sum() / known_r.sum()), "ctr": float(lab_r[m].mean()) if m.any() else None}
        lines.append(f"| {name} | {100 * ctr[name]['share']:.1f}% | {100 * ctr[name]['ctr']:.2f}% |")
    lab_s, sc_s, ign_s, ptr_s = take(dev, dev.label, sel), take(dev, scores, sel), take(dev, ignored, sel), subptr(dev, sel)

    def fat_scores(sc, ign, ptr, g):
        return np.concatenate([fatigue(sc[a:b], ign[a:b], g) for a, b in zip(ptr[:-1], ptr[1:])])

    grid = {g: report(lab_s, fat_scores(sc_s, ign_s, ptr_s, g), ptr_s)["AUC"] for g in args.gammas}
    gamma = max(grid, key=grid.get)
    fat = report(lab_r, fat_scores(sc_r, ign_r, ptr_r, gamma), ptr_r)
    lines += ["", f"gamma chọn trên phần chọn theo AUC: {gamma} (" + ", ".join(f"{g}: {v:.2f}" for g, v in grid.items()) + ")", "",
              "| Trên phần báo cáo | " + " | ".join(NAMES) + " |", "|---|" + "---|" * len(NAMES),
              "| Mô hình | " + " | ".join(f"{base[k]:.2f}" for k in NAMES) + " |",
              f"| + giảm điểm tin đã bỏ qua (gamma = {gamma}) | " + " | ".join(f"{fat[k]:.2f}" for k in NAMES) + " |"]
    out["fatigue"] = {"ignored_ctr": ctr, "gamma": gamma, "grid_select_auc": grid, "base": base, "after": fat}

    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
