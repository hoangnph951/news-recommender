"""Đánh giá nhiều khía cạnh của hệ gợi ý trên NỬA SAU dev (phần báo cáo), chỉ cần dev_scores.npy của các run.

Ngoài độ chính xác tổng thể (AUC, MRR, nDCG), một hệ gợi ý tin tức còn phải trả lời:
  1. Độ chính xác theo nhóm người dùng: user mới / cũ, độ dài lịch sử đọc (cold-start người dùng)
  2. Theo độ mới của tin được click: tin vừa xuất hiện (cold-start tin) so với tin đã cũ
  3. Theo thời gian trong ngày: chất lượng giảm dần khi xa thời điểm train (độ trôi theo thời gian)
  4. Ngoài độ chính xác, trên 5 tin xếp đầu mỗi lượt: đa dạng chuyên mục, độ phổ biến (thiên vị tin hot),
     độ mới, độ phủ kho tin, mức cá nhân hoá (danh sách của hai người cùng giờ khác nhau bao nhiêu)
  5. Chi phí: thời gian train, số tham số, thời gian chấm điểm (và độ trễ phục vụ trên CPU nếu run có latency.json)
  6. Theo từng giờ, và giờ "có đợt tin mới" (nhiều click rơi vào tin vừa ra) so với giờ bình thường
  7. Cổng η (nếu run có dev_eta.npy): mỗi nhóm người dùng dựa vào độ phổ biến bao nhiêu
  8. Với --reference: bảng chênh lệch của từng phương pháp so với phương pháp tham chiếu trên mọi nhóm, để thấy
     một thành phần giúp ai (người dùng mới, tin mới, giờ có đợt tin mới...) chứ không chỉ con số tổng
Mỗi phương pháp có thể gồm nhiều seed: độ đo tính cho từng seed rồi lấy trung bình ± độ lệch.

Chạy:
    python -m newsrec.aspects --data data/processed/mind_large --out runs/aspects.md \
        --method "Đề xuất=runs/full_seed42,runs/full_seed43" --method "NRMS=runs/nrms_glove_seed42" ...
"""
import argparse
import json
from pathlib import Path

import numpy as np

from newsrec.data import MindData
from newsrec.evaluate import split_dev
from newsrec.metrics import NAMES, per_impression

K = 5
HIST_BUCKETS = [(0, 0, "0 tin"), (1, 4, "1-4"), (5, 9, "5-9"), (10, 19, "10-19"), (20, 49, "20-49"),
                (50, 10**9, ">= 50")]
AGE_BUCKETS = [(0, 3, "<= 3 giờ"), (4, 24, "4-24 giờ"), (25, 10**9, "> 1 ngày")]
CHURN_SHARE = 0.05  # giờ có >= 5% click vào tin <= 3 giờ tuổi (các giờ khác thường < 1%)
DELTA_COLS = [("nhóm người dùng", "tất cả"), ("nhóm người dùng", "user mới"), ("nhóm người dùng", "lịch sử 0 tin"),
              ("nhóm người dùng", "lịch sử 1-4"), ("nhóm người dùng", "lịch sử >= 50"),
              ("thời gian", "giờ có đợt tin mới"), ("thời gian", "giờ bình thường"),
              ("tuổi tin được click", "<= 3 giờ"), ("tuổi tin được click", "> 1 ngày")]


class Context:
    """Những gì không phụ thuộc phương pháp: nửa sau dev, nhóm người dùng, tuổi tin, chuyên mục."""

    def __init__(self, data_dir, seed=0):
        self.data = MindData(data_dir)
        dev = self.dev = self.data.split("dev")
        _, self.rep = split_dev(dev)
        ptr = dev.cand_ptr
        lens = ptr[self.rep + 1] - ptr[self.rep]
        self.lptr = np.concatenate([[0], np.cumsum(lens)])
        self.rows = np.repeat(ptr[self.rep] - self.lptr[:-1], lens) + np.arange(self.lptr[-1])
        self.local = np.repeat(np.arange(len(self.rep)), lens)
        self.labels = dev.label[self.rows]
        self.cand = dev.cand[self.rows].astype(np.int64)
        self.hist_len = (dev.hist_ptr[self.rep + 1] - dev.hist_ptr[self.rep])
        self.unseen = dev.user[self.rep] == 0
        self.hour = dev.time[self.rep].astype(np.int64)
        _, shows = self.data.popularity
        cum = np.hstack([np.zeros((shows.shape[0], 1), np.int64), shows.cumsum(1)])
        seen = shows > 0
        first = np.where(seen.any(1), seen.argmax(1), shows.shape[1])
        t = self.hour[self.local].clip(0, cum.shape[1] - 1)
        self.age = np.maximum(t - first[self.cand], 0)                      # giờ kể từ lần hiển thị đầu (0: tin mới)
        self.shows24 = np.log1p(cum[self.cand, t] - cum[self.cand, np.maximum(t - 24, 0)])
        self.category = self.data.news["category"][self.cand]
        self.rng = np.random.default_rng(seed)
        # giờ "có đợt tin mới": ít nhất CHURN_SHARE số click của giờ đó rơi vào tin vừa xuất hiện (<= 3 giờ)
        clicked = self.labels == 1
        h_click = self.hour[self.local[clicked]]
        fresh = self.age[clicked] <= 3
        self.hours = np.unique(self.hour)
        n_click = np.array([(h_click == h).sum() for h in self.hours])
        self.fresh_share = np.array([fresh[h_click == h].sum() for h in self.hours]) / np.maximum(n_click, 1)
        self.churn = np.isin(self.hour, self.hours[self.fresh_share >= CHURN_SHARE])
        train_end = int(self.data.split("train").time.max())
        self.day_start = int(self.hour.min()) // 24 * 24
        never_train = first[self.cand] > train_end
        self.facts = {
            "lượt gợi ý": int(len(self.rep)), "tin ứng viên trung bình mỗi lượt": float(np.diff(self.lptr).mean()),
            "tỉ lệ lượt của người dùng mới (không có trong train)": float(self.unseen.mean()),
            "tỉ lệ lượt có lịch sử rỗng": float((self.hist_len == 0).mean()),
            "tỉ lệ click vào tin <= 3 giờ tuổi": float(fresh.mean()),
            "tỉ lệ click vào tin <= 24 giờ tuổi": float((self.age[clicked] <= 24).mean()),
            "tỉ lệ click vào tin chưa từng xuất hiện trong train": float(never_train[clicked].mean()),
            "số giờ có đợt tin mới": int((self.fresh_share >= CHURN_SHARE).sum()),
            "tỉ lệ lượt rơi vào giờ có đợt tin mới": float(self.churn.mean()),
        }

    def scores(self, run_dir):
        s = np.load(Path(run_dir) / "dev_scores.npy")
        if len(s) != len(self.dev.cand):
            raise ValueError(f"{run_dir}: dev_scores.npy không khớp dev")
        return s[self.rows].astype(np.float64)


def group_means(rows, masks):
    return {name: dict(zip(NAMES, np.nanmean(rows[m], 0).tolist())) if m.any() else None for name, m in masks.items()}


def age_auc(ctx, s):
    """AUC chỉ trên các cặp (tin được click thuộc nhóm tuổi, tin không click) trong cùng lượt: hệ thống có xếp được
    tin vừa ra lò lên trên các tin người đọc bỏ qua không."""
    out = {}
    for lo, hi, name in AGE_BUCKETS:
        vals = []
        for i in range(len(ctx.rep)):
            a, b = ctx.lptr[i], ctx.lptr[i + 1]
            lab, sc, age = ctx.labels[a:b], s[a:b], ctx.age[a:b]
            pos = sc[(lab == 1) & (age >= lo) & (age <= hi)]
            neg = sc[lab == 0]
            if len(pos) and len(neg):
                vals.append(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
                            / (len(pos) * len(neg)))
        out[name] = {"AUC": float(np.mean(vals)) if vals else None, "n": len(vals)}
    return out


def top_k(ctx, s, k=K):
    """Chỉ số (trong mảng nửa sau dev) của k tin điểm cao nhất mỗi lượt có ít nhất 2k ứng viên."""
    order = np.lexsort((-s, ctx.local))
    pos = np.arange(len(order)) - ctx.lptr[ctx.local[order]]
    lens = np.diff(ctx.lptr)
    keep = (pos < k) & (lens[ctx.local[order]] >= 2 * k)
    return order[keep].reshape(-1, k)                                         # [số lượt đủ dài, k]


def beyond_accuracy(ctx, s, pairs=20000):
    top = top_k(ctx, s)
    cats = ctx.category[top]
    same = (cats[:, :, None] == cats[:, None, :]).sum((1, 2)) - K
    imps = ctx.local[top[:, 0]]
    # cá nhân hoá: hai lượt khác nhau trong CÙNG giờ (cùng kho tin) có danh sách khác nhau bao nhiêu (1 - Jaccard)
    by_hour = {}
    for j, i in enumerate(imps):
        by_hour.setdefault(ctx.hour[i], []).append(j)
    dissim = []
    groups = [g for g in by_hour.values() if len(g) > 1]
    for _ in range(pairs if groups else 0):
        g = groups[ctx.rng.integers(len(groups))]
        a, b = ctx.rng.choice(g, 2, replace=False)
        x, y = set(ctx.cand[top[a]].tolist()), set(ctx.cand[top[b]].tolist())
        dissim.append(1 - len(x & y) / len(x | y))
    clicked = ctx.labels == 1
    return {
        "đa dạng (số chuyên mục khác nhau / 5)": float(np.mean([len(set(r)) for r in cats.tolist()]) / K),
        "đa dạng ILD (1 - tỉ lệ cặp cùng chuyên mục)": float(np.mean(1 - same / (K * (K - 1)))),
        "độ phổ biến log(1 + hiển thị 24h) của top-5": float(ctx.shows24[top].mean()),
        "tuổi trung bình của top-5 (giờ)": float(ctx.age[top].mean()),
        "tỉ lệ tin <= 3 giờ trong top-5": float((ctx.age[top] <= 3).mean()),
        "độ phủ kho tin (tin khác nhau trong top-5 / tin ứng viên)": float(
            len(np.unique(ctx.cand[top])) / len(np.unique(ctx.cand))),
        "cá nhân hoá (1 - Jaccard top-5, cùng giờ)": float(np.mean(dissim)) if dissim else None,
        "_tham chiếu: tin được click": {"độ phổ biến": float(ctx.shows24[clicked].mean()),
                                        "tuổi trung bình (giờ)": float(ctx.age[clicked].mean()),
                                        "tỉ lệ tin <= 3 giờ": float((ctx.age[clicked] <= 3).mean())},
    }


def evaluate_run(ctx, run_dir):
    s = ctx.scores(run_dir)
    rows = per_impression(ctx.labels, s, ctx.lptr)
    users = {"tất cả": np.ones(len(ctx.rep), bool), "user cũ": ~ctx.unseen, "user mới": ctx.unseen}
    users.update({f"lịch sử {name}": (ctx.hist_len >= lo) & (ctx.hist_len <= hi) for lo, hi, name in HIST_BUCKETS})
    time = {"giờ có đợt tin mới": ctx.churn, "giờ bình thường": ~ctx.churn}
    hourly = {f"{int(h) - ctx.day_start:02d} giờ": ctx.hour == h for h in ctx.hours}
    metrics = Path(run_dir) / "metrics.json"
    m = json.loads(metrics.read_text(encoding="utf-8")) if metrics.exists() else {}
    timing = m.get("timing", {})
    latency = Path(run_dir) / "latency.json"
    lat = json.loads(latency.read_text(encoding="utf-8")) if latency.exists() else {}
    out = {"nhóm người dùng": group_means(rows, users), "thời gian": group_means(rows, time),
           "theo giờ": group_means(rows, hourly),
           "tuổi tin được click": age_auc(ctx, s), "ngoài độ chính xác": beyond_accuracy(ctx, s),
           "chi phí": {"số tham số học": m.get("params"), "giờ train": round(timing.get("train_seconds", 0) / 3600, 2)
                       if timing else None, "giây/bước": timing.get("sec_per_step"),
                       "giây đánh giá cuối": timing.get("final_eval_seconds"),
                       "ms/lượt gợi ý (CPU, 1 luồng)": lat.get("ms_per_request"),
                       "ms/tin mới cần mã hoá (CPU)": lat.get("ms_per_news")}}
    eta_file = Path(run_dir) / "dev_eta.npy"
    if eta_file.exists():
        eta = np.load(eta_file)
        if len(eta) == len(ctx.dev):
            e = eta[ctx.rep].astype(np.float64)
            out["cổng η"] = {name: float(e[mask].mean()) if mask.any() else None for name, mask in users.items()}
    return out


def mean_std(values):
    vals = [v for v in values if v is not None and not (isinstance(v, float) and np.isnan(v))]
    if not vals:
        return None
    return (float(np.mean(vals)), float(np.std(vals)), len(vals))


def fmt(x, pct=True):
    if x is None:
        return "-"
    m, s, n = x
    if not pct and abs(m) >= 1000:  # số tham số, số giây: số nguyên có dấu phân cách
        return f"{m:,.0f}" + (f" ± {s:,.0f}" if n > 1 else "")
    scale = 100 if pct else 1
    return f"{scale * m:.2f} ± {scale * s:.2f}" if n > 1 else f"{scale * m:.2f}"


def aggregate(per_seed, path):
    """Lấy giá trị theo đường dẫn khoá ở mỗi seed rồi tính trung bình ± độ lệch."""
    vals = []
    for r in per_seed:
        v = r
        for k in path:
            v = None if v is None else v.get(k)
        vals.append(v)
    return mean_std(vals)


def table(results, section, groups, key="AUC", pct=True, title=None):
    lines = [f"## {title or 'AUC theo ' + section}", "", "| Phương pháp | " + " | ".join(groups) + " |",
             "|---|" + "---|" * len(groups)]
    for label, rs in results.items():
        path = (lambda g: [section, g, key]) if key else (lambda g: [section, g])
        lines.append(f"| {label} | " + " | ".join(fmt(aggregate(rs, path(g)), pct=pct) for g in groups) + " |")
    return lines + [""]


def delta(rs, ref, path):
    """Chênh lệch (điểm AUC) so với tham chiếu: trung bình theo seed của mỗi bên; ± là độ lệch gộp của hai bên."""
    a, b = aggregate(rs, path), aggregate(ref, path)
    if a is None or b is None:
        return "-"
    d, sd = 100 * (a[0] - b[0]), 100 * float(np.hypot(a[1], b[1]))
    return f"{d:+.2f}" + (f" ± {sd:.2f}" if max(a[2], b[2]) > 1 else "")


def report(methods, data_dir, out, reference=None):
    ctx = Context(data_dir)
    results = {label: [evaluate_run(ctx, d) for d in dirs] for label, dirs in methods}
    lines = [f"# Đánh giá nhiều khía cạnh (nửa sau dev: {len(ctx.rep)} lượt gợi ý)", "",
             "## Dữ liệu (không phụ thuộc phương pháp)", ""]
    lines += [f"- {k}: {v:.1%}" if isinstance(v, float) and v < 1 else f"- {k}: {v:,.1f}" if isinstance(v, float)
              else f"- {k}: {v:,}" for k, v in ctx.facts.items()]
    lines += [f"- giờ có đợt tin mới: >= {CHURN_SHARE:.0%} click của giờ đó vào tin <= 3 giờ tuổi", ""]
    first = next(iter(results.values()))[0]
    if reference in results:
        ref = results[reference]
        names = [g for _, g in DELTA_COLS]
        lines += [f"## Chênh lệch AUC so với \"{reference}\" theo nhóm (điểm %, dương = tốt hơn tham chiếu)", "",
                  "| Phương pháp | " + " | ".join(names) + " | đa dạng | cá nhân hoá |", "|---|" + "---|" * (len(names) + 2)]
        for label, rs in results.items():
            if label == reference:
                continue
            cells = [delta(rs, ref, [sec, g, "AUC"]) for sec, g in DELTA_COLS]
            cells += [delta(rs, ref, ["ngoài độ chính xác", k]) for k in
                      ("đa dạng ILD (1 - tỉ lệ cặp cùng chuyên mục)", "cá nhân hoá (1 - Jaccard top-5, cùng giờ)")]
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    for section in ("nhóm người dùng", "thời gian"):
        groups = list(first[section])
        lines += [f"## AUC theo {section}", "", "| Phương pháp | " + " | ".join(groups) + " |",
                  "|---|" + "---|" * len(groups)]
        for label, rs in results.items():
            lines.append(f"| {label} | " + " | ".join(fmt(aggregate(rs, [section, g, "AUC"])) for g in groups) + " |")
        lines.append("")
    hours = list(first["theo giờ"])
    share = dict(zip([f"{int(h) - ctx.day_start:02d} giờ" for h in ctx.hours], ctx.fresh_share))
    lines += ["## AUC theo từng giờ của nửa sau dev", "",
              "| Giờ | % click vào tin <= 3 giờ | " + " | ".join(results) + " |", "|---|---|" + "---|" * len(results)]
    for h in hours:
        lines.append(f"| {h} | {100 * share[h]:.1f} | " + " | ".join(
            fmt(aggregate(rs, ["theo giờ", h, "AUC"])) for rs in results.values()) + " |")
    lines.append("")
    with_eta = {label: rs for label, rs in results.items() if all("cổng η" in r for r in rs)}
    if with_eta:
        groups = list(next(iter(with_eta.values()))[0]["cổng η"])
        lines += table(with_eta, "cổng η", groups, key=None, pct=False,
                       title="Cổng η trung bình theo nhóm người dùng (0 = chỉ dựa vào sở thích, 1 = chỉ dựa vào độ phổ biến)")
    groups = [name for _, _, name in AGE_BUCKETS]
    lines += ["## AUC theo tuổi của tin được click (tin mới = cold-start tin)", "",
              "| Phương pháp | " + " | ".join(groups) + " |", "|---|" + "---|" * len(groups)]
    for label, rs in results.items():
        lines.append(f"| {label} | " + " | ".join(fmt(aggregate(rs, ["tuổi tin được click", g, "AUC"])) for g in groups)
                     + " |")
    lines.append("")
    keys = [k for k in first["ngoài độ chính xác"] if not k.startswith("_")]
    lines += ["## Ngoài độ chính xác (5 tin xếp đầu mỗi lượt)", "", "| Phương pháp | " + " | ".join(keys) + " |",
              "|---|" + "---|" * len(keys)]
    for label, rs in results.items():
        lines.append(f"| {label} | " + " | ".join(fmt(aggregate(rs, ["ngoài độ chính xác", k]), pct=False)
                                                  for k in keys) + " |")
    ref = first["ngoài độ chính xác"]["_tham chiếu: tin được click"]
    lines += ["", "Tham chiếu, tin người đọc thực sự click: " + ", ".join(f"{k} {v:.2f}" for k, v in ref.items()), ""]
    keys = list(first["chi phí"])
    lines += ["## Chi phí", "", "| Phương pháp | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for label, rs in results.items():
        lines.append(f"| {label} | " + " | ".join(fmt(aggregate(rs, ["chi phí", k]), pct=False) for k in keys) + " |")
    text = "\n".join(lines) + "\n"
    Path(out).write_text(text, encoding="utf-8")
    Path(out).with_suffix(".json").write_text(json.dumps(results, indent=1, ensure_ascii=False, default=float),
                                              encoding="utf-8")
    print(text)
    return results


def parse_method(text):
    label, _, dirs = text.partition("=")
    return label, [d for d in dirs.split(",") if d and (Path(d) / "dev_scores.npy").exists()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--method", action="append", required=True, help='"Tên=run_dir[,run_dir_seed_khác...]"')
    parser.add_argument("--out", default="runs/aspects.md")
    parser.add_argument("--reference", help="tên phương pháp tham chiếu cho bảng chênh lệch theo nhóm")
    args = parser.parse_args()
    methods = [m for m in map(parse_method, args.method) if m[1]]
    report(methods, args.data, args.out, args.reference)


if __name__ == "__main__":
    main()
