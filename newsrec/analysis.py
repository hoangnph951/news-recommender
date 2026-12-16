"""Tổng hợp kết quả các run: bảng so sánh, ensemble, kiểm định paired bootstrap.

    python -m newsrec.analysis table                                  # bảng mean ± std theo cấu hình
    python -m newsrec.analysis ensemble runs/full_seed42 runs/full_attn_seed42 runs/recent_pop --name ens --tune
    python -m newsrec.analysis bootstrap runs/full_seed42 runs/nrms_glove_seed42
    python -m newsrec.analysis ablation runs/abl4_reference_seed42 runs/abl4_*_seed42 --data data/processed/mind_small
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from newsrec.data import MindData
from newsrec.evaluate import dev_report, print_report, save_run, split_dev, write_prediction
from newsrec.metrics import NAMES, per_impression

GROUPS = ("overall", "overlap", "unseen")


def load_runs(runs_dir="runs"):
    runs = []
    for path in sorted(Path(runs_dir).glob("*/metrics.json")):
        m = json.loads(path.read_text(encoding="utf-8"))
        m["dir"] = str(path.parent)
        runs.append(m)
    return runs


def results_table(runs_dir="runs", include=None, exclude=None):
    """Gộp các seed của cùng cấu hình: trả về list dòng {name, method, n, group: {metric: (mean, std)}}.
    include/exclude: chỉ lấy / bỏ các run có tên bắt đầu bằng tiền tố này (ví dụ tách ablation MIND-small)."""
    by_name = defaultdict(list)
    for r in load_runs(runs_dir):
        if r.get("dev_in_sample"):  # run train trên cả dev: độ đo dev không công bằng, chỉ dùng cho tập test
            continue
        if (include and not r["name"].startswith(include)) or (exclude and r["name"].startswith(exclude)):
            continue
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


def ensemble(run_dirs, data_dir, name, weights=None, tune=False, runs_dir="runs", test=False):
    """Cộng điểm đã chuẩn hoá z-score trong từng impression của nhiều run.

    tune=True: chọn trọng số chỉ trên phần "chọn" của dev (nửa đầu theo thời gian), độ đo báo cáo tính trên
    phần còn lại, nên không bị "học trên chính tập đánh giá". test=True: gộp thêm test_scores.npy của các
    run bằng cùng trọng số và ghi file nộp leaderboard.
    """
    data = MindData(data_dir)
    dev = data.split("dev")
    members = [standardize(np.load(Path(d) / "dev_scores.npy"), dev.cand_ptr) for d in run_dirs]
    extra = {"members": [str(d) for d in run_dirs]}
    if tune:
        select, _ = split_dev(dev)
        keep = np.zeros(len(dev), dtype=bool)
        keep[select] = True
        weights = tune_weights(members, dev.label, dev.impression_of_candidate, len(dev),
                               keep[dev.impression_of_candidate]).tolist()
        print(f"  trọng số chọn trên phần chọn của dev: {np.round(weights, 3).tolist()}")
    weights = list(weights or [1.0] * len(run_dirs))
    extra["weights"] = np.round(weights, 4).tolist()
    total = sum(w * m for w, m in zip(weights, members)).astype(np.float32)
    report = dev_report(dev, total)
    print_report(name, report)
    method = f"Ensemble {len(run_dirs)} mô hình" + (" (trọng số chọn trên phần chọn của dev)" if tune else "")
    out = Path(runs_dir) / name
    save_run(out, name, method, report, total, extra)
    if test:
        test_split = data.split("test")
        test_total = sum(w * standardize(np.load(Path(d) / "test_scores.npy"), test_split.cand_ptr)
                         for w, d in zip(weights, run_dirs)).astype(np.float32)
        np.save(out / "test_scores.npy", test_total)
        write_prediction(test_split, test_total, out / "prediction")
        print(f"  -> {out / 'prediction.zip'}")
    return report


def rescore(run_dirs, data_dir):
    """Tính lại metrics.json theo giao thức chia dev từ dev_scores.npy đã có (không cần mô hình hay GPU)."""
    dev = MindData(data_dir).split("dev")
    for d in run_dirs:
        path = Path(d) / "metrics.json"
        old = json.loads(path.read_text(encoding="utf-8"))
        report = dev_report(dev, np.load(Path(d) / "dev_scores.npy"))
        keep = {k: v for k, v in old.items() if k not in report and k not in ("overall", "overlap", "unseen")}
        path.write_text(json.dumps({**keep, **report}, indent=2, ensure_ascii=False), encoding="utf-8")
        print_report(str(d), report)


def bootstrap(run_a, run_b, data_dir, n=1000, seed=0):
    """Paired bootstrap theo impression trên phần báo cáo của dev: A có tốt hơn B có ý nghĩa thống kê không?"""
    dev = MindData(data_dir).split("dev")
    _, report_imps = split_dev(dev)
    rows_a = per_impression(dev.label, np.load(Path(run_a) / "dev_scores.npy"), dev.cand_ptr)[report_imps]
    rows_b = per_impression(dev.label, np.load(Path(run_b) / "dev_scores.npy"), dev.cand_ptr)[report_imps]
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


def ablation_table(reference, runs, data_dir, n=1000, delta_label="Đóng góp (AUC)", note=None):
    """Bảng ablation: độ đo của từng biến thể và phần đóng góp của thành phần bị bỏ = (đầy đủ - biến thể) trên
    nửa sau dev, kèm khoảng tin cậy 95% và p-value của paired bootstrap theo impression."""
    ref = json.loads((Path(reference) / "metrics.json").read_text(encoding="utf-8"))
    lines = [f"| Biến thể | AUC | MRR | nDCG@10 | {delta_label} | CI95 | p |", "|---|---|---|---|---|---|---|",
             f"| {ref.get('method', ref['name'])} (đầy đủ) | {100 * ref['overall']['AUC']:.2f} | "
             f"{100 * ref['overall']['MRR']:.2f} | {100 * ref['overall']['nDCG@10']:.2f} | | | |"]
    rows = []
    for d in runs:
        if Path(d).resolve() == Path(reference).resolve() or not (Path(d) / "dev_scores.npy").exists():
            continue
        m = json.loads((Path(d) / "metrics.json").read_text(encoding="utf-8"))
        b = bootstrap(reference, d, data_dir, n)["AUC"]
        rows.append((b["diff"], f"| {m.get('method', m['name'])} | {100 * m['overall']['AUC']:.2f} | "
                                f"{100 * m['overall']['MRR']:.2f} | {100 * m['overall']['nDCG@10']:.2f} | "
                                f"{100 * b['diff']:+.2f} | [{100 * b['ci95'][0]:+.2f}, {100 * b['ci95'][1]:+.2f}] | "
                                f"{b['p_value']:.3f} |"))
    lines += [row for _, row in sorted(rows, key=lambda r: -r[0])]
    note = note or ("Đóng góp dương: bỏ thành phần đó làm mô hình kém đi (thành phần có ích). "
                    "p < 0,05: khác biệt có ý nghĩa thống kê (một phía).")
    return "\n".join(lines) + "\n\n" + note


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("table")
    t.add_argument("--runs-dir", default="runs")
    t.add_argument("--out", default="results.md")
    t.add_argument("--include", help="chỉ lấy run có tên bắt đầu bằng tiền tố này")
    t.add_argument("--exclude", help="bỏ run có tên bắt đầu bằng tiền tố này")
    a = sub.add_parser("ablation", help="bảng ablation so với bản đầy đủ, kèm paired bootstrap")
    a.add_argument("reference")
    a.add_argument("runs", nargs="+")
    a.add_argument("--out", default="ablation.md")
    a.add_argument("-n", type=int, default=1000)
    a.add_argument("--compare", action="store_true",
                   help="so mô hình tham chiếu với các phương pháp khác (cột: tham chiếu hơn bao nhiêu AUC)")
    e = sub.add_parser("ensemble")
    e.add_argument("runs", nargs="+")
    e.add_argument("--name", required=True)
    e.add_argument("--weights", nargs="*", type=float)
    e.add_argument("--tune", action="store_true", help="chọn trọng số trên phần chọn của dev")
    e.add_argument("--test", action="store_true", help="gộp thêm test_scores.npy và ghi prediction.zip")
    e.add_argument("--runs-dir", default="runs")
    b = sub.add_parser("bootstrap")
    b.add_argument("run_a")
    b.add_argument("run_b")
    b.add_argument("-n", type=int, default=1000)
    r = sub.add_parser("rescore", help="tính lại metrics.json theo giao thức chia dev cho run cũ")
    r.add_argument("runs", nargs="+")
    for p in (e, b, r, a):
        p.add_argument("--data", default="data/processed/mind_large")
    args = parser.parse_args()

    if args.cmd == "table":
        rows = results_table(args.runs_dir, args.include, args.exclude)
        text = "\n\n".join(f"### {g}\n\n{markdown_table(rows, g)}" for g in GROUPS)
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "ensemble":
        ensemble(args.runs, args.data, args.name, args.weights, args.tune, args.runs_dir, args.test)
    elif args.cmd == "ablation":
        text = ablation_table(args.reference, args.runs, args.data, args.n,
                              *(("Mô hình đề xuất hơn (AUC)", "Số dương: mô hình đề xuất tốt hơn phương pháp đó. "
                                 "p < 0,05: khác biệt có ý nghĩa thống kê (paired bootstrap một phía, nửa sau dev).")
                                if args.compare else ()))
        Path(args.out).write_text(text + "\n", encoding="utf-8")
        print(text)
    elif args.cmd == "rescore":
        rescore(args.runs, args.data)
    else:
        for k, v in bootstrap(args.run_a, args.run_b, args.data, args.n).items():
            print(f"{k:<8} chênh lệch {100 * v['diff']:+.2f}  CI95 [{100 * v['ci95'][0]:+.2f}, {100 * v['ci95'][1]:+.2f}]"
                  f"  p = {v['p_value']:.4f}")


if __name__ == "__main__":
    main()
