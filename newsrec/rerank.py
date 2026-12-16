"""Tầng xếp hạng thứ hai: LightGBM lambdarank trên điểm của các mô hình và đặc trưng chỉ dùng quá khứ.

Theo cách của bài keepkeen trên leaderboard MIND (73,56 AUC test, chỉ dùng quá khứ): các mô hình nội dung chấm điểm
trước, rồi một mô hình cây học cách kết hợp điểm đó với đặc trưng hiển thị/độ mới/độ khớp chủ đề. Bỏ 9 đặc trưng
hiển thị trong quá khứ làm bài đó mất 1,6 AUC dev.

Đặc trưng của mỗi ứng viên (đều tính được tại thời điểm gợi ý, không dùng nhãn):
  * mỗi thành viên: z-score điểm trong impression và thứ hạng tương đối; trung bình/độ lệch/lớn nhất của các z-score
  * số lần tin được HIỂN THỊ trong 1/6/24/72 giờ TRƯỚC giờ của impression, độ mới, tin chưa từng hiển thị: chỉ ở dạng
    TƯƠNG ĐỐI so với các tin khác trong cùng impression. KHÔNG dùng số click: tập test không có nhãn nên số click ở đó
    luôn bằng 0 (lý do run đầu đạt 72,6 dev mà không nộp được).
  * độ khớp với lịch sử đọc: tỉ lệ tin cùng chuyên mục/chuyên mục con, số thực thể trùng, tin đã có trong lịch sử
  * ngữ cảnh: độ dài lịch sử, user mới, số ứng viên

Giao thức:
  dev chia theo thời gian: A = nửa đầu (phần chọn), B = nửa sau (phần báo cáo).
  1. Train LightGBM trên 80% đầu của A (A1), dừng sớm theo 20% cuối của A (A2).
  2. Trên A2 chọn hệ số trộn alpha: điểm cuối = alpha * z(LightGBM) + (1 - alpha) * trung bình z của thành viên.
  3. Độ đo báo cáo: chấm B bằng mô hình đó.
  4. Bản cho test: train lại trên toàn bộ dev với số vòng đã chọn (dev là quá khứ của tuần test).

Lưu ý khi đọc kết quả: A2 nằm sát A1 về thời gian, cùng một nhóm tin, nên AUC trên A2 lạc quan hơn nhiều so với B
(thử với run 12/11 làm thành viên: LightGBM +3,4 AUC trên A2 nhưng chỉ +0,27 trên B). B là ước lượng sát thực tế hơn.
Bộ đặc trưng (bỏ số hiển thị tuyệt đối, giờ trong ngày, tuổi tuyệt đối; cây nông, lá lớn) được chọn qua chính thử
nghiệm đó, tức là có nhìn B: bản đầu dùng số tuyệt đối làm B tệ đi 1,0 AUC. Vì vậy với tầng này, kiểm định thật sự
là leaderboard (tập test).
Điểm thành viên trên dev phải out-of-sample (mô hình chỉ train trên train). Với test, một thành viên có thể lấy điểm
của bản train lại trên train + dev (cách "shadow" của keepkeen), viết dạng <dev>@<test>.

Chạy:
    python -m newsrec.rerank --name v4_rank --test \
        --member runs/v3_bge_seed42,runs/v3_bge_seed43 \
        --member runs/v4_bge_seed42@runs/v4_bge_full_seed42
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np

from newsrec.analysis import fast_auc
from newsrec.data import MindData
from newsrec.evaluate import metrics_report, split_dev, write_prediction
from newsrec.metrics import format_metrics

WINDOWS = (1, 6, 24, 72)
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
# Cây nông, lá lớn, phạt L2: tránh việc cây "nhận ra" từng tin qua tổ hợp đặc trưng rồi học thuộc tỉ lệ click của
# nó trong vài giờ (giúp ngay sau đó nhưng không giúp gì cho tuần test).
PARAMS = {"objective": "lambdarank", "metric": "ndcg", "eval_at": [10], "learning_rate": 0.05, "num_leaves": 31,
          "min_data_in_leaf": 2000, "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1,
          "lambda_l2": 10.0, "lambdarank_truncation_level": 30, "verbosity": -1, "seed": 0}


# ----------------------------------------------------------------------------- tiện ích theo impression
def zscore(scores, ptr):
    """z-score trong từng impression (vector hoá)."""
    n = np.diff(ptr)
    s = scores.astype(np.float64)
    mean = np.add.reduceat(s, ptr[:-1]) / n
    var = np.maximum(np.add.reduceat(s * s, ptr[:-1]) / n - mean ** 2, 0.0)
    rep = np.repeat(np.arange(len(n)), n)
    return ((s - mean[rep]) / (np.sqrt(var[rep]) + 1e-6)).astype(np.float32)


def rank_pct(scores, ptr):
    """Thứ hạng tương đối trong impression = tỉ lệ ứng viên khác có giá trị NHỎ HƠN HẲN (0 = thấp nhất, 1 = cao nhất);
    các giá trị bằng nhau có cùng thứ hạng."""
    n = np.diff(ptr)
    imp = np.repeat(np.arange(len(n)), n)
    order = np.lexsort((scores, imp))
    s, i = scores[order], imp[order]
    new = np.ones(len(order), dtype=bool)
    new[1:] = (s[1:] != s[:-1]) | (i[1:] != i[:-1])
    first = np.maximum.accumulate(np.where(new, np.arange(len(order)), 0))  # vị trí đầu của nhóm bằng nhau
    ranks = np.empty(len(scores), dtype=np.float32)
    ranks[order] = first - ptr[i]
    return ranks / np.maximum(n[imp] - 1, 1)


def rows_of(ptr, imps):
    """Chỉ số các ứng viên (trong mảng cand của split) của các impression đã chọn, và ptr cục bộ."""
    lens = ptr[imps + 1] - ptr[imps]
    local_ptr = np.concatenate([[0], np.cumsum(lens)])
    rows = np.repeat(ptr[imps] - local_ptr[:-1], lens) + np.arange(local_ptr[-1])
    return rows, local_ptr


def member_scores(spec, split, beh):
    """spec: danh sách thư mục run (các seed). Trung bình z-score của <split>_scores.npy."""
    total = None
    for d in spec:
        s = np.load(Path(d) / f"{split}_scores.npy")
        if len(s) != len(beh.cand):
            raise ValueError(f"{d}: {split}_scores.npy có {len(s)} điểm, split có {len(beh.cand)} ứng viên")
        z = zscore(s, beh.cand_ptr)
        total = z if total is None else total + z
    return total / len(spec)


# ----------------------------------------------------------------------------- đặc trưng
class Features:
    """clicks=True (chế độ hệ thống thực tế): thêm số click và tỉ lệ click (CTR) của tin trong 1/6/24/72 giờ TRƯỚC
    giờ của impression, như một hệ thống đang chạy luôn biết. Chỉ đánh giá được trên dev: tập test của MIND giấu nhãn
    nên số click ở đó luôn bằng 0."""

    def __init__(self, data, clicks=False):
        self.news = data.news
        click_counts, shows = data.popularity
        zeros = np.zeros((shows.shape[0], 1), dtype=np.int32)
        self.cum_shows = np.hstack([zeros, shows.cumsum(1, dtype=np.int32)])  # cum[:, t] = số lần hiển thị trước giờ t
        self.clicks = clicks
        self.cum_clicks = np.hstack([zeros, click_counts.cumsum(1, dtype=np.int32)]) if clicks else None
        seen = shows > 0
        self.first_seen = np.where(seen.any(1), seen.argmax(1), shows.shape[1])
        self.num_news = shows.shape[0]
        self.num_cat = int(self.news["category"].max()) + 1
        self.num_sub = int(self.news["subcategory"].max()) + 1
        self.num_ent = int(self.news["entities"].max()) + 1

    def names(self, num_members):
        names = []
        for j in range(num_members):
            names += [f"m{j}_z", f"m{j}_pct"]
        names += ["z_mean", "z_std", "z_max"]
        names += [f"rel_shows_{w}h" for w in WINDOWS] + [f"pct_shows_{w}h" for w in WINDOWS]
        names += ["never_shown", "rel_age"]
        names += ["log_hist_len", "unseen_user", "log_num_cands"]
        names += ["cat_frac", "sub_frac", "ent_common", "ent_frac", "in_history"]
        if self.clicks:
            for kind in ("clicks", "ctr"):
                names += [f"rel_{kind}_{w}h" for w in WINDOWS] + [f"pct_{kind}_{w}h" for w in WINDOWS]
            names += [f"ctr_{w}h" for w in WINDOWS]
        return names

    def build(self, beh, members, imps):
        """Ma trận đặc trưng [số ứng viên của imps, F] (float32), nhãn và ptr cục bộ."""
        rows, lptr = rows_of(beh.cand_ptr, imps)
        n_imp = len(imps)
        lens = np.diff(lptr)
        local = np.repeat(np.arange(n_imp), lens)
        cand = beh.cand[rows].astype(np.int64)
        cols = []
        zs = []
        for m in members:
            z = m[rows]
            zs.append(z)
            cols += [z, rank_pct(z, lptr)]
        zs = np.stack(zs, 1)
        cols += [zs.mean(1), zs.std(1), zs.max(1)]

        # Số lần hiển thị chỉ dùng dạng TƯƠNG ĐỐI trong impression (z-score, thứ hạng): số tuyệt đối phụ thuộc lưu
        # lượng của từng giờ/ngày nên lệch giữa lúc học (dev) và lúc dùng (tuần test). Thử trên dev MIND-large: dùng
        # số tuyệt đối và giờ trong ngày thì LightGBM học trên buổi sáng tốt lên 3 AUC ngay sau đó nhưng tệ đi
        # 1 AUC ở nửa sau của ngày.
        t = beh.time[imps].astype(np.int64)[local].clip(0, self.cum_shows.shape[1] - 1)
        shows = {w: np.log1p(self.cum_shows[cand, t] - self.cum_shows[cand, np.maximum(t - w, 0)]).astype(np.float32)
                 for w in WINDOWS}
        cols += [zscore(shows[w], lptr) for w in WINDOWS] + [rank_pct(shows[w], lptr) for w in WINDOWS]
        first = self.first_seen[cand]
        log_age = np.log1p(np.maximum(t - first, 0)).astype(np.float32)
        cols += [(first >= t).astype(np.float32), zscore(-log_age, lptr)]

        h_ptr = beh.hist_ptr
        h_lens = h_ptr[imps + 1] - h_ptr[imps]
        hist_len = h_lens[local]
        cols += [np.log1p(hist_len), (beh.user[imps] == 0)[local], np.log1p(lens)[local]]

        hrows, hptr = rows_of(h_ptr, imps)
        h_ids = beh.hist[hrows].astype(np.int64)
        h_local = np.repeat(np.arange(n_imp), np.diff(hptr))
        denom = np.maximum(hist_len, 1)
        for attr, size in ((self.news["category"], self.num_cat), (self.news["subcategory"], self.num_sub)):
            counts = np.bincount(h_local * size + attr[h_ids], minlength=n_imp * size)
            cols.append(counts[local * size + attr[cand]] / denom)
        ents_c = self.news["entities"][cand].astype(np.int64)                       # [R, K]
        ents_h = self.news["entities"][h_ids].astype(np.int64)                      # [Hn, K]
        keys_h = np.unique((h_local[:, None] * self.num_ent + ents_h)[ents_h != 0])
        keys_c = local[:, None] * self.num_ent + ents_c
        pos = np.searchsorted(keys_h, keys_c).clip(0, max(len(keys_h) - 1, 0))
        hit = (keys_h[pos] == keys_c) & (ents_c != 0) if len(keys_h) else np.zeros_like(ents_c, dtype=bool)
        common = hit.sum(1)
        cols += [common, common / np.maximum((ents_c != 0).sum(1), 1)]
        seen_keys = np.unique(h_local * self.num_news + h_ids)
        cols.append(np.isin(local * self.num_news + cand, seen_keys, assume_unique=False))

        if self.clicks:  # chỉ click của các giờ TRƯỚC giờ của impression: cum[:, t] không gồm giờ t
            raw_c = {w: self.cum_clicks[cand, t] - self.cum_clicks[cand, np.maximum(t - w, 0)] for w in WINDOWS}
            raw_s = {w: self.cum_shows[cand, t] - self.cum_shows[cand, np.maximum(t - w, 0)] for w in WINDOWS}
            log_c = {w: np.log1p(raw_c[w]).astype(np.float32) for w in WINDOWS}
            # CTR làm trơn (tin ít lượt hiển thị kéo về mức trung bình ~4%), là tỉ lệ nên ít phụ thuộc lưu lượng từng giờ
            ctr = {w: ((raw_c[w] + 0.8) / (raw_s[w] + 20.0)).astype(np.float32) for w in WINDOWS}
            for feat in (log_c, ctr):
                cols += [zscore(feat[w], lptr) for w in WINDOWS] + [rank_pct(feat[w], lptr) for w in WINDOWS]
            cols += [ctr[w] for w in WINDOWS]

        X = np.stack([np.asarray(c, dtype=np.float32) for c in cols], 1)
        y = beh.label[rows].astype(np.float32) if beh.has_labels else None
        return X, y, lptr


# nhóm đặc trưng, để ablation (--drop): bỏ cả nhóm rồi xem độ đo trên nửa sau dev thay đổi bao nhiêu
GROUPS = {"member_rank": "thứ hạng của từng thành viên", "pop": "số lần hiển thị và độ mới (tương đối)",
          "match": "độ khớp chuyên mục, thực thể với lịch sử", "context": "độ dài lịch sử, user mới, số ứng viên",
          "click": "số click và CTR trong quá khứ"}


def group_of(name):
    if "clicks" in name or "ctr" in name:
        return "click"
    if name.endswith("_pct") and name.startswith("m"):
        return "member_rank"
    if "shows" in name or name in ("never_shown", "rel_age"):
        return "pop"
    if name in ("cat_frac", "sub_frac", "ent_common", "ent_frac", "in_history"):
        return "match"
    if name in ("log_hist_len", "unseen_user", "log_num_cands"):
        return "context"
    return "member"


# ----------------------------------------------------------------------------- huấn luyện và đánh giá
def by_time(beh, imps):
    return imps[np.lexsort((imps, beh.time[imps]))]


def auc_of(y, scores, lptr):
    n = np.diff(lptr)
    return fast_auc(y, scores, np.repeat(np.arange(len(n)), n), len(n))


def blend(pred, base, lptr, alpha):
    return alpha * zscore(pred, lptr) + (1 - alpha) * base


def fit(X, y, lptr, rounds=None, valid=None, num_threads=None):
    import lightgbm as lgb

    params = {**PARAMS, "num_threads": num_threads or os.cpu_count() or 1}
    train = lgb.Dataset(X, y, group=np.diff(lptr), free_raw_data=True)
    if valid is None:
        return lgb.train(params, train, num_boost_round=rounds)
    Xv, yv, pv = valid
    dv = lgb.Dataset(Xv, yv, group=np.diff(pv), reference=train)
    return lgb.train(params, train, num_boost_round=rounds or 3000, valid_sets=[dv],
                     callbacks=[lgb.early_stopping(100, verbose=False), lgb.log_evaluation(100)])


def rerank(members, data_dir, name, runs_dir="runs", test=False, chunk=250_000, max_rounds=3000, drop=(),
           clicks=False):
    """members: list (dev_dirs, test_dirs). drop: các nhóm đặc trưng bỏ đi (GROUPS). clicks: chế độ hệ thống thực tế
    (thêm số click quá khứ; chỉ dev). Ghi runs/<name>/ (metrics.json, dev_scores.npy, test_scores.npy, prediction.zip)."""
    if clicks and test:
        raise ValueError("clicks=True không chấm được tập test: tập test của MIND giấu nhãn nên không có số click")
    unknown = set(drop) - set(GROUPS)
    if unknown:
        raise ValueError(f"nhóm đặc trưng không có: {sorted(unknown)}; chọn trong {sorted(GROUPS)}")
    data = MindData(data_dir)
    dev = data.split("dev")
    feats = Features(data, clicks=clicks)
    dev_m = [member_scores(d, "dev", dev) for d, _ in members]
    all_names = feats.names(len(members))
    keep = [i for i, n in enumerate(all_names) if group_of(n) not in drop]
    names = [all_names[i] for i in keep]
    i_mean = all_names.index("z_mean")

    def build(beh, ms, imps):
        """Đặc trưng đã bỏ các nhóm trong drop, nhãn, ptr cục bộ và trung bình z của thành viên (để trộn)."""
        X, y, lptr = feats.build(beh, ms, imps)
        return X[:, keep], y, lptr, X[:, i_mean].copy()

    sel, rep = split_dev(dev)
    a_sorted = by_time(dev, sel)
    cut = int(round(0.8 * len(a_sorted)))
    a1, a2 = np.sort(a_sorted[:cut]), np.sort(a_sorted[cut:])
    X1, y1, p1, _ = build(dev, dev_m, a1)
    X2, y2, p2, base2 = build(dev, dev_m, a2)
    model = fit(X1, y1, p1, max_rounds, valid=(X2, y2, p2))
    best_iter = int(model.best_iteration or model.current_iteration())
    del X1, y1

    # hệ số trộn chọn trên A2 (alpha = 0: chỉ ensemble trung bình các thành viên)
    pred2 = model.predict(X2, num_iteration=best_iter)
    aucs = {a: auc_of(y2, blend(pred2, base2, p2, a), p2) for a in ALPHAS}
    alpha = max(aucs, key=aucs.get)
    print(f"  số vòng: {best_iter}; AUC trên A2 theo alpha: " + ", ".join(f"{a}: {100 * v:.2f}" for a, v in aucs.items()))
    del X2

    # độ đo báo cáo trên B (nửa sau dev), và điểm trên toàn dev để lưu (phần A là in-sample)
    dev_scores = np.zeros(len(dev.cand), dtype=np.float32)
    baseline = np.zeros(len(dev.cand), dtype=np.float32)
    for part in (a1, a2, rep):
        Xp, _, pp, base = build(dev, dev_m, part)
        rows, _ = rows_of(dev.cand_ptr, part)
        dev_scores[rows] = blend(model.predict(Xp, num_iteration=best_iter), base, pp, alpha)
        baseline[rows] = base
        del Xp
    take = lambda s, imps: s[rows_of(dev.cand_ptr, imps)[0]]  # noqa: E731
    report = metrics_report(dev, take(dev_scores, rep), rep)
    report["select"] = metrics_report(dev, take(dev_scores, a2), a2)["overall"]
    report["baseline"] = {"report": metrics_report(dev, take(baseline, rep), rep)["overall"],
                          "select": metrics_report(dev, take(baseline, a2), a2)["overall"]}
    print(f"{name}  [B: {len(rep)} impression]")
    print(f"  LightGBM (alpha={alpha}) B  {format_metrics(report['overall'])}")
    print(f"  trung bình thành viên  B  {format_metrics(report['baseline']['report'])}")
    print(f"  LightGBM A2 {format_metrics(report['select'])} | trung bình thành viên A2 "
          f"{format_metrics(report['baseline']['select'])}")
    importance = dict(zip(names, model.feature_importance("gain").round(1).tolist()))
    out = Path(runs_dir) / name
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "dev_scores.npy", dev_scores)

    rounds_final = max(1, int(round(best_iter * 1.1)))
    method = f"LightGBM xếp hạng lại {len(members)} thành viên + đặc trưng quá khứ"
    if clicks:
        method += ", có click quá khứ (hệ thống thực tế, chỉ đánh giá trên dev)"
    if drop:
        method += " (bỏ " + ", ".join(GROUPS[g] for g in drop) + ")"
    meta = {"name": name, "method": method, "drop": list(drop), "clicks": clicks,
            **report, "alpha": alpha, "alpha_auc_a2": {str(a): v for a, v in aucs.items()},
            "best_iteration": best_iter, "rounds_final": rounds_final, "feature_gain": importance,
            "members": [{"dev": d, "test": t} for d, t in members],
            "protocol": "train A1 (80% đầu của nửa đầu dev), dừng sớm và chọn alpha trên A2, báo cáo trên B (nửa sau "
                        "dev); bản cho test train lại trên toàn dev. dev_scores.npy: phần A là in-sample."}
    if test and data.has_split("test"):
        full_X, full_y, full_p, _ = build(dev, dev_m, np.arange(len(dev)))
        final = fit(full_X, full_y, full_p, rounds_final)
        del full_X, full_y
        test_split = data.split("test")
        test_m = [member_scores(t, "test", test_split) for _, t in members]
        test_scores = np.zeros(len(test_split.cand), dtype=np.float32)
        for start in range(0, len(test_split), chunk):
            imps = np.arange(start, min(start + chunk, len(test_split)))
            Xt, _, pt, base_t = build(test_split, test_m, imps)
            rows, _ = rows_of(test_split.cand_ptr, imps)
            test_scores[rows] = blend(final.predict(Xt), base_t, pt, alpha)
            del Xt
        np.save(out / "test_scores.npy", test_scores)
        write_prediction(test_split, test_scores, out / "prediction")
        print(f"  -> {out / 'prediction.zip'}")
    (out / "metrics.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def parse_member(text):
    dev, _, test = text.partition("@")
    dev_dirs = [d for d in dev.split(",") if d]
    return dev_dirs, ([d for d in test.split(",") if d] or dev_dirs)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--member", action="append", required=True,
                        help="run dùng cho dev (các seed cách nhau dấu phẩy), tuỳ chọn @run dùng cho test")
    parser.add_argument("--name", default="v4_rank")
    parser.add_argument("--data", default="data/processed/mind_large")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--test", action="store_true", help="chấm tập test và ghi prediction.zip")
    parser.add_argument("--drop", nargs="*", default=[], choices=sorted(GROUPS), help="ablation: bỏ nhóm đặc trưng")
    parser.add_argument("--clicks", action="store_true",
                        help="hệ thống thực tế: thêm số click quá khứ (chỉ đánh giá trên dev, không dùng với --test)")
    args = parser.parse_args()
    rerank([parse_member(m) for m in args.member], args.data, args.name, args.runs_dir, args.test, drop=args.drop,
           clicks=args.clicks)


if __name__ == "__main__":
    main()
