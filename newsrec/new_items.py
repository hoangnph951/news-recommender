"""Tin mới và tin chưa có click có được xếp hạng tốt không? Đo trên phần báo cáo của dev.

AUC của một nhóm = với các tin được click thuộc nhóm đó, xác suất xếp trên một tin không được click trong cùng lượt
(các tin không click lấy từ mọi nhóm, giống cách đo AUC theo tuổi tin ở newsrec/aspects.py). Trung bình trên các lượt có
tin được click thuộc nhóm, rồi trung bình qua các seed.

Ba cách chia (đều chỉ dùng thông tin có trước lượt hiển thị, hoặc thông tin của tập train):
  A. Số click tin đã nhận trước giờ của lượt (0, 1-4, 5-19, từ 20);
  B. Tin chưa có click nào trước lượt, chia theo tuổi tin;
  C. Theo tập train: chưa từng hiển thị, đã hiển thị nhưng chưa ai click, đã có click.

    python -m newsrec.new_items --runs runs/full_seed42 runs/full_seed43 runs/full_seed44 --out runs/new_items.md
"""
import argparse
import json
from pathlib import Path

import numpy as np

from newsrec.aspects import Context

PRIOR_BUCKETS = [("chưa có click nào", 0, 0), ("1-4 click", 1, 4), ("5-19 click", 5, 19), ("từ 20 click", 20, 10**9)]


def group_masks(ctx):
    """{nhóm: mặt nạ theo ứng viên của phần báo cáo}. Nhóm cùng cách chia là một phép chia (không giao nhau)."""
    clicks, shows = ctx.data.popularity
    cum_c = np.hstack([np.zeros((clicks.shape[0], 1), np.int64), clicks.cumsum(1)])
    cum_s = np.hstack([np.zeros((shows.shape[0], 1), np.int64), shows.cumsum(1)])
    t = ctx.hour[ctx.local].clip(0, clicks.shape[1])
    prior = cum_c[ctx.cand, t]                                   # click của tin trong các giờ TRƯỚC giờ của lượt
    train_end = int(ctx.data.split("train").time.max()) + 1
    train_clicks, train_shows = cum_c[ctx.cand, train_end], cum_s[ctx.cand, train_end]
    age = ctx.age
    out = {}
    for name, lo, hi in PRIOR_BUCKETS:
        out[("A. Click trước giờ của lượt", name)] = (prior >= lo) & (prior <= hi)
    out[("B. Chưa có click, theo tuổi tin", "tuổi <= 3 giờ")] = (prior == 0) & (age <= 3)
    out[("B. Chưa có click, theo tuổi tin", "tuổi 4-24 giờ")] = (prior == 0) & (age >= 4) & (age <= 24)
    out[("B. Chưa có click, theo tuổi tin", "tuổi > 1 ngày")] = (prior == 0) & (age > 24)
    out[("C. Theo tập train", "chưa từng hiển thị")] = train_shows == 0
    out[("C. Theo tập train", "đã hiển thị, chưa ai click")] = (train_shows > 0) & (train_clicks == 0)
    out[("C. Theo tập train", "đã có click")] = train_clicks > 0
    return out


def group_auc(ctx, scores, masks):
    """AUC trung bình theo lượt của từng nhóm. Trả về {nhóm: (AUC theo thang 0-100, số lượt có tin click thuộc nhóm)}."""
    acc = {g: [] for g in masks}
    for i in range(len(ctx.rep)):
        a, b = ctx.lptr[i], ctx.lptr[i + 1]
        lab, sc = ctx.labels[a:b], scores[a:b]
        neg = sc[lab == 0]
        if not len(neg):
            continue
        for g, m in masks.items():
            pos = sc[(lab == 1) & m[a:b]]
            if len(pos):
                acc[g].append(((pos[:, None] > neg[None]).sum() + 0.5 * (pos[:, None] == neg[None]).sum())
                              / (len(pos) * len(neg)))
    return {g: (100 * float(np.mean(v)) if v else None, len(v)) for g, v in acc.items()}


def analyse(ctx, runs):
    masks = group_masks(ctx)
    positive = ctx.labels == 1
    per_run = [group_auc(ctx, ctx.scores(r), masks) for r in runs]
    rows = {}
    for g, m in masks.items():
        vals = [r[g][0] for r in per_run if r[g][0] is not None]
        rows[g] = {"share_clicks": float((positive & m).sum() / positive.sum()), "impressions": per_run[0][g][1],
                   "auc": float(np.mean(vals)) if vals else None, "auc_std": float(np.std(vals)) if vals else None}
    return rows


def render(rows, runs):
    lines = [f"# Tin mới và tin chưa có click ({len(runs)} seed, phần báo cáo của dev)", "",
             "AUC của tin được click thuộc nhóm so với các tin không được click trong cùng lượt; thang 0-100.", "",
             "| Nhóm tin được click | % số click | AUC | ± seed | Số lượt |", "|---|---|---|---|---|"]
    last = None
    for (split, name), r in rows.items():
        if split != last:
            lines.append(f"| **{split}** | | | | |")
            last = split
        auc = "–" if r["auc"] is None else f"{r['auc']:.2f}"
        lines.append(f"| {name} | {100 * r['share_clicks']:.1f}% | {auc} | {r['auc_std'] or 0:.2f} | {r['impressions']:,} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=["runs/full_seed42", "runs/full_seed43", "runs/full_seed44"])
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--out", default="runs/new_items.md")
    args = parser.parse_args()
    rows = analyse(Context(args.data), args.runs)
    text = render(rows, args.runs)
    Path(args.out).write_text(text, encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(
        json.dumps({f"{s} / {n}": r for (s, n), r in rows.items()}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
