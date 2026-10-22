"""Tổng hợp kết quả các run: bảng so sánh, ensemble, kiểm định paired bootstrap.

    python -m newsrec.analysis table                                  # bảng mean ± std theo cấu hình
    python -m newsrec.analysis ensemble runs/full_seed42 runs/full_attn_seed42 runs/recent_pop --name ens --tune
    python -m newsrec.analysis bootstrap runs/full_seed42 runs/nrms_glove_seed42
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from newsrec.data import MindData
from newsrec.evaluate import metrics_report, print_report, save_run
from newsrec.metrics import NAMES, per_impression

GROUPS = ("overall", "overlap", "unseen")


def load_runs(runs_dir="runs"):
    runs = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        m["dir"] = str(path.parent)
        runs.append(m)
    return runs


def results_table(runs_dir="runs"):
    """Gộp các seed của cùng cấu hình: trả về list dòng {name, method, n, group: {metric: (mean, std)}}."""
    by_name = defaultdict(list)
    for r in load_runs(runs_dir):
        by_name[r["name"]].append(r)
    rows = []
    for name, rs in by_name.items():
        row = {"name": name, "method": rs[0].get("method", name), "n": len(rs)}
        for g in GROUPS:
            vals = np.array([[r[g][k] for k in NAMES] for r in rs], dtype=float)
            row[g] = {k: (float(np.nanmean(vals[:, i])), float(np.nanstd(vals[:, i]))) for i, k in enumerate(NAMES)}
        rows.append(row)
    return sorted(rows, key=lambda r: r["overall"]["AUC"][0])


def markdown_table(rows, group="overall"):
    lines = [f"| Mô hình | seed | {' | '.join(NAMES)} |", "|---|---|" + "---|" * len(NAMES)]
    for r in rows:
        cells = [f"{100 * m:.2f} ± {100 * s:.2f}" if r["n"] > 1 else f"{100 * m:.2f}" for m, s in r[group].values()]
        lines.append(f"| {r['method']} | {r['n']} | {' | '.join(cells)} |")
    return "\n".join(lines)


def standardize(scores, ptr):
    """Chuẩn hoá z-score trong từng impression để cộng điểm của các mô hình khác thang đo."""
    out = np.empty_like(scores, dtype=np.float64)
    for a, b in zip(ptr[:-1], ptr[1:]):
        s = scores[a:b].astype(np.float64)
        out[a:b] = (s - s.mean()) / (s.std() + 1e-8)
    return out


def fast_auc(labels, scores, imp, n_imp):
    """AUC trung bình theo impression, tính vector hoá (dùng làm hàm mục tiêu khi chọn trọng số)."""
    order = np.lexsort((scores, imp))
    imp_sorted = imp[order]
    starts = np.searchsorted(imp_sorted, np.arange(n_imp))
    ranks = np.arange(len(order)) - starts[imp_sorted] + 1
    pos = labels[order] == 1
    n_pos = np.bincount(imp_sorted[pos], minlength=n_imp)
    n_all = np.bincount(imp_sorted, minlength=n_imp)
    rank_sum = np.bincount(imp_sorted[pos], weights=ranks[pos], minlength=n_imp)
    n_neg = n_all - n_pos
    ok = (n_pos > 0) & (n_neg > 0)
    return float(np.mean((rank_sum[ok] - n_pos[ok] * (n_pos[ok] + 1) / 2) / (n_pos[ok] * n_neg[ok])))


def tune_weights(members, labels, imp, n_imp, keep, grid=(0.0, 0.25, 0.5, 0.75, 1.0), rounds=2):
    """Coordinate ascent trên lưới trọng số, chỉ dùng các ứng viên có keep = True."""
    weights = np.ones(len(members))
    sub = [m[keep] for m in members]
    lab, im = labels[keep], imp[keep]
    best = fast_auc(lab, sum(w * m for w, m in zip(weights, sub)), im, n_imp)
    for _ in range(rounds):
        for j in range(len(members)):
            for g in grid:
                trial = weights.copy()
                trial[j] = g
                if trial.sum() == 0:
                    continue
                auc = fast_auc(lab, sum(w * m for w, m in zip(trial, sub)), im, n_imp)
                if auc > best:
                    best, weights = auc, trial
    return weights / weights.sum()


def ensemble(run_dirs, data_dir, name, weights=None, tune=False, runs_dir="runs", folds=2, seed=0):
    """Cộng điểm đã chuẩn hoá của nhiều run.

    tune=True: chọn trọng số bằng cross-fitting. Tập dev chia ngẫu nhiên theo impression thành `folds`
    phần; điểm của mỗi phần dùng trọng số chọn trên các phần còn lại. Nhờ vậy độ đo báo cáo trên toàn
    bộ dev không bị "học trên chính tập đánh giá".
    """
    dev = MindData(data_dir).split("dev")
    members = [standardize(np.load(Path(d) / "dev_scores.npy"), dev.cand_ptr) for d in run_dirs]
    extra = {"members": [str(d) for d in run_dirs]}
    if tune:
        imp = dev.impression_of_candidate
        fold_of_imp = np.random.default_rng(seed).integers(0, folds, len(dev))
        fold = fold_of_imp[imp]
        total = np.zeros(len(dev.cand))
        extra["fold_weights"] = []
        for f in range(folds):
            w = tune_weights(members, dev.label, imp, len(dev), fold != f)
            total[fold == f] = sum(wi * m[fold == f] for wi, m in zip(w, members))
            extra["fold_weights"].append(w.round(3).tolist())
            print(f"  fold {f}: trọng số {w.round(3).tolist()}")
    else:
        weights = weights or [1.0] * len(run_dirs)
        total = sum(w * m for w, m in zip(weights, members))
        extra["weights"] = weights
    report = metrics_report(dev, total.astype(np.float32))
    print_report(name, report)
    method = f"Ensemble {len(run_dirs)} mô hình" + (" (trọng số cross-fit)" if tune else "")
    save_run(Path(runs_dir) / name, name, method, report, total.astype(np.float32), extra)
    return report


def bootstrap(run_a, run_b, data_dir, n=1000, seed=0):
    """Paired bootstrap theo impression: A có tốt hơn B một cách có ý nghĩa thống kê không?"""
    dev = MindData(data_dir).split("dev")
    rows_a = per_impression(dev.label, np.load(Path(run_a) / "dev_scores.npy"), dev.cand_ptr)
    rows_b = per_impression(dev.label, np.load(Path(run_b) / "dev_scores.npy"), dev.cand_ptr)
    ok = ~(np.isnan(rows_a).any(1) | np.isnan(rows_b).any(1))
    diff = rows_a[ok] - rows_b[ok]
    rng = np.random.default_rng(seed)
    means = np.array([diff[rng.integers(0, len(diff), len(diff))].mean(0) for _ in range(n)])
    result = {}
    for i, k in enumerate(NAMES):
        lo, hi = np.percentile(means[:, i], [2.5, 97.5])
        result[k] = {"diff": float(diff[:, i].mean()), "ci95": [float(lo), float(hi)],
                     "p_value": float((means[:, i] <= 0).mean())}  # một phía: H0 là A không tốt hơn B
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--runs-dir", default="runs")
    t.add_argument("--out", default="results.md")
    e = sub.add_parser("ensemble")
    e.add_argument("runs", nargs="+")
    e.add_argument("--name", required=True)
    e.add_argument("--weights", nargs="*", type=float)
    e.add_argument("--tune", action="store_true", help="chọn trọng số bằng cross-fitting trên dev")
    e.add_argument("--runs-dir", default="runs")
    b = sub.add_parser("bootstrap")
    b.add_argument("run_a")
    b.add_argument("run_b")
    b.add_argument("-n", type=int, default=1000)
    for p in (e, b):
        p.add_argument("--data", default="data/processed/mind_large")
    args = parser.parse_args()

    if args.cmd == "table":
        rows = results_table(args.runs_dir)
        text = "\n\n".join(f"### {g}\n\n{markdown_table(rows, g)}" for g in GROUPS)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "ensemble":
        ensemble(args.runs, args.data, args.name, args.weights, args.tune, args.runs_dir)
    else:
        for k, v in bootstrap(args.run_a, args.run_b, args.data, args.n).items():
            print(f"{k:<8} chênh lệch {100 * v['diff']:+.2f}  CI95 [{100 * v['ci95'][0]:+.2f}, {100 * v['ci95'][1]:+.2f}]"
                  f"  p = {v['p_value']:.4f}")


if __name__ == "__main__":
    main()
