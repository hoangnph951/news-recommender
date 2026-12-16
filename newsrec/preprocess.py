"""Tiền xử lý MIND thành các mảng numpy phẳng, đủ gọn để chạy với MIND-large.

Kết quả ghi vào một thư mục (mặc định data/processed/mind_large):
  info.json              thống kê, mốc thời gian, kích thước
  meta.pkl               văn bản của tin (để hiển thị, TF-IDF, PLM), các bảng ánh xạ id
  news.npz               title (token id cho GloVe), category, subcategory, entities
  entity_emb.npy         vector entity 100 chiều (từ entity_embedding.vec)
  glove.npy              (tuỳ chọn) word embedding khởi tạo cho GloVe
  behaviors_<split>.npz  impression dạng CSR: hist_ptr/hist, cand_ptr/cand/label, user, time
  popularity.npz         số click / số lần hiển thị của mỗi tin theo từng giờ
  cf.npz                 đồ thị đồng-click (chỉ từ tập train), một ảnh chụp cho mỗi ngày: 20 tin hàng xóm và
                         trọng số cho mỗi tin, chỉ dùng click của các ngày trước đó

Chỉ số tin 0 là padding. User chỉ số 0 là user không xuất hiện trong tập train.
Thời gian được quy về số giờ kể từ 0h ngày đầu tiên của dữ liệu.

Chạy:
    python -m newsrec.preprocess --raw data/raw --size large --out data/processed/mind_large
"""
import argparse
import json
import pickle
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from newsrec.mind import (TIME_FORMAT, iter_behaviors_raw, parse_entities, read_behavior_users_times,
                          read_entity_embeddings, read_news, tokenize)

PAD, UNK = 0, 1
SPLITS = ("train", "dev", "test")


def build_vocab(token_lists, min_freq):
    counter = Counter(tok for tokens in token_lists for tok in tokens)
    vocab = {"<pad>": PAD, "<unk>": UNK}
    for word, freq in counter.most_common():
        if freq >= min_freq:
            vocab[word] = len(vocab)
    return vocab


def pad_rows(rows, width, dtype=np.int32):
    """rows là list các list chỉ số; dòng 0 của kết quả là padding."""
    out = np.zeros((len(rows) + 1, width), dtype=dtype)
    for i, row in enumerate(rows, start=1):
        row = row[:width]
        out[i, : len(row)] = row
    return out


def flatten(lists, index=None, dtype=np.int32):
    lengths = np.fromiter((len(l) for l in lists), dtype=np.int64, count=len(lists))
    ptr = np.zeros(len(lists) + 1, dtype=np.int64)
    np.cumsum(lengths, out=ptr[1:])
    items = (x for l in lists for x in l) if index is None else (index[x] for l in lists for x in l)
    return ptr, np.fromiter(items, dtype=dtype, count=int(ptr[-1]))


def behavior_arrays(path, news_index, user_index, base, chunksize=200_000):
    """Đọc behaviors.tsv thành các mảng CSR (impression_id, user, time, hist_ptr/hist, cand_ptr/cand/label).

    Xử lý theo từng khúc và đổi ngay sang số, nên RAM chỉ cỡ vài GB kể cả với tập train/test của MIND-large.
    Ứng viên dạng "N123-1" (có nhãn) hoặc "N123" (tập test, nhãn -1).
    """
    parts = {k: [] for k in ("impression_id", "user", "time", "hist_len", "hist", "cand_len", "cand", "label")}
    for chunk in iter_behaviors_raw(path, chunksize):
        hist = chunk["history"].str.split()
        parts["hist_len"].append(hist.str.len().to_numpy(np.int64))
        parts["hist"].append(np.fromiter((news_index[x] for h in hist for x in h), np.int32))
        toks = chunk["impressions"].str.split()
        parts["cand_len"].append(toks.str.len().to_numpy(np.int64))
        flat = [t for ts in toks for t in ts]
        labelled = [len(t) > 2 and t[-2] == "-" for t in flat]
        parts["cand"].append(np.fromiter((news_index[t[:-2] if l else t] for t, l in zip(flat, labelled)), np.int32,
                                         count=len(flat)))
        parts["label"].append(np.fromiter((int(t[-1]) if l else -1 for t, l in zip(flat, labelled)), np.int8,
                                          count=len(flat)))
        del flat, labelled, toks, hist
        time = pd.to_datetime(chunk["time"], format=TIME_FORMAT)
        parts["time"].append(((time - base) / pd.Timedelta(hours=1)).astype(np.int32).to_numpy())
        parts["user"].append(np.fromiter((user_index.get(u, 0) for u in chunk["user_id"]), np.int32, count=len(chunk)))
        parts["impression_id"].append(chunk["impression_id"].astype(np.int64).to_numpy())
    cat = {k: np.concatenate(v) for k, v in parts.items()}

    def ptr(lengths):
        return np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)

    return dict(impression_id=cat["impression_id"], user=cat["user"].astype(np.int32), time=cat["time"].astype(np.int32),
                hist_ptr=ptr(cat["hist_len"]), hist=cat["hist"].astype(np.int32),
                cand_ptr=ptr(cat["cand_len"]), cand=cat["cand"].astype(np.int32), label=cat["label"].astype(np.int8))


def load_glove(path, vocab, dim=300, seed=0):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0, 0.1, (len(vocab), dim)).astype(np.float32)
    matrix[PAD] = 0
    found = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, rest = line.rstrip().partition(" ")
            idx = vocab.get(word)
            if idx is not None:
                values = np.asarray(rest.split(" "), dtype=np.float32)
                if len(values) == dim:
                    matrix[idx] = values
                    found += 1
    print(f"GloVe phủ {found}/{len(vocab)} từ ({found / len(vocab):.1%})")
    return matrix


def user_sequences(users, hours, hist_ptr, hist, cand_ptr, cand, label, return_hours=False):
    """Chuỗi đọc của mỗi user trong một tập: lịch sử (lấy ở lượt hiển thị đầu tiên) + các tin được click, theo thời gian.
    return_hours=True: trả thêm giờ của từng tin trong chuỗi (-1 cho tin trong lịch sử, vì đọc trước cả tập)."""
    order = np.lexsort((hours, users))
    first = order[np.r_[True, users[order][1:] != users[order][:-1]]]
    clicked_imp = np.repeat(np.arange(len(users)), np.diff(cand_ptr))[label == 1]
    clicked = cand[label == 1]
    by_user = {}
    for k in np.argsort(hours[clicked_imp], kind="stable"):
        by_user.setdefault(int(users[clicked_imp[k]]), []).append((int(clicked[k]), int(hours[clicked_imp[k]])))
    seqs, seq_hours = [], []
    for i in first:
        h = hist[hist_ptr[i] : hist_ptr[i + 1]]
        later = by_user.get(int(users[i]), [])
        seqs.append(np.concatenate([h, np.asarray([n for n, _ in later], dtype=h.dtype)]))
        seq_hours.append(np.concatenate([np.full(len(h), -1, np.int32), np.asarray([t for _, t in later], np.int32)]))
    return (seqs, seq_hours) if return_hours else seqs


def build_coclick(seqs, num_news, window=3, top_k=20):
    """Đồ thị đồng-click cho lọc cộng tác item-based (slide L2): hai tin là "hàng xóm" nếu hay được cùng
    một người đọc cách nhau không quá `window` tin. Trọng số = số lần đồng-click / sqrt(n_a * n_b) (kiểu cosine).
    Trả về (neighbors [num_news, top_k], weights [num_news, top_k]); hàng 0 và chỗ trống là 0."""
    avail = [np.zeros(len(s), np.int32) for s in seqs]
    neighbors, weights = build_coclick_snapshots(seqs, avail, 1, num_news, window, top_k)
    return neighbors[0], weights[0]


def build_coclick_snapshots(seqs, avail, num_snapshots, num_news, window=3, top_k=20):
    """Đồ thị đồng-click theo từng ảnh chụp: ảnh chụp k chỉ dùng các lần đọc có avail <= k.

    Một lượt hiển thị chỉ được dùng ảnh chụp xây từ dữ liệu có trước nó, nên click của chính lượt đó
    (nhãn) và click của người khác về sau không lọt vào đặc trưng CF. Kết quả giống hệt việc gọi
    build_coclick trên chuỗi đã cắt bỏ các tin có avail > k, nhưng chỉ phải gom cặp một lần.
    Trả về (neighbors, weights) dạng [num_snapshots, num_news, top_k]."""
    lengths = np.array([len(s) for s in seqs], dtype=np.int64)
    seq = np.concatenate(seqs).astype(np.int64) if len(seqs) else np.zeros(0, np.int64)
    av = np.concatenate(avail).astype(np.int32) if len(avail) else np.zeros(0, np.int32)
    owner = np.repeat(np.arange(len(seqs)), lengths)
    a_all, b_all, t_all = [], [], []
    for d in range(1, window + 1):
        same = owner[:-d] == owner[d:]
        a, b = seq[:-d][same], seq[d:][same]
        t = np.maximum(av[:-d][same], av[d:][same])  # cặp chỉ có khi cả hai lần đọc đã xảy ra
        keep = a != b
        a_all += [a[keep], b[keep]]
        b_all += [b[keep], a[keep]]
        t_all += [t[keep], t[keep]]
    neighbors = np.zeros((num_snapshots, num_news, top_k), dtype=np.int32)
    weights = np.zeros((num_snapshots, num_news, top_k), dtype=np.float32)
    if not a_all or sum(len(x) for x in a_all) == 0:
        return neighbors, weights
    keys, inverse = np.unique(np.concatenate(a_all) * num_news + np.concatenate(b_all), return_inverse=True)
    t = np.concatenate(t_all)
    for k in range(num_snapshots):
        counts = np.bincount(inverse.ravel()[t <= k], minlength=len(keys))
        present = counts > 0
        a, b, c = keys[present] // num_news, keys[present] % num_news, counts[present]
        n = np.bincount(seq[av <= k], minlength=num_news).astype(np.float64)
        w = c / np.sqrt(n[a] * n[b])
        order = np.lexsort((-w, a))
        a, b, w = a[order], b[order], w[order]
        start = np.searchsorted(a, np.arange(num_news))
        rank = np.arange(len(a)) - start[a]
        keep = rank < top_k
        neighbors[k, a[keep], rank[keep]] = b[keep]
        weights[k, a[keep], rank[keep]] = w[keep]
    return neighbors, weights


def build(split_dirs, out_dir, max_title_len=30, min_word_freq=1, max_entities=8, glove_path=None):
    """split_dirs: dict {"train": dir, "dev": dir, "test": dir (tuỳ chọn)}."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split_dirs = {s: Path(d) for s, d in split_dirs.items() if d}

    # ---- tin tức ----
    news_frames = {s: read_news(d / "news.tsv") for s, d in split_dirs.items()}
    news = pd.concat(news_frames.values()).drop_duplicates("news_id").reset_index(drop=True)
    news_index = {nid: i for i, nid in enumerate(news["news_id"], start=1)}
    print(f"{len(news)} tin")

    title_tokens = [tokenize(t) for t in news["title"]]
    train_ids = set(news_frames["train"]["news_id"])
    vocab = build_vocab([t for t, n in zip(title_tokens, news["news_id"]) if n in train_ids], min_word_freq)
    titles = pad_rows([[vocab.get(t, UNK) for t in toks] for toks in title_tokens], max_title_len)

    categories = {c: i for i, c in enumerate(sorted(news["category"].unique()), start=1)}
    subcategories = {c: i for i, c in enumerate(sorted(news["subcategory"].unique()), start=1)}

    entity_vectors = {}
    for d in split_dirs.values():
        if (d / "entity_embedding.vec").exists():
            entity_vectors.update(read_entity_embeddings(d / "entity_embedding.vec"))
    entity_index = {q: i for i, q in enumerate(entity_vectors, start=1)}
    entity_dim = len(next(iter(entity_vectors.values()))) if entity_vectors else 100
    entity_emb = np.zeros((len(entity_index) + 1, entity_dim), dtype=np.float32)
    for q, i in entity_index.items():
        entity_emb[i] = entity_vectors[q]
    news_entities = []
    for te, ae in zip(news["title_entities"], news["abstract_entities"]):
        qids = dict.fromkeys(q for q in parse_entities(te) + parse_entities(ae) if q in entity_index)
        news_entities.append([entity_index[q] for q in qids])
    entities = pad_rows(news_entities, max_entities)

    np.savez_compressed(
        out / "news.npz", title=titles, entities=entities,
        category=np.array([0] + [categories[c] for c in news["category"]], dtype=np.int32),
        subcategory=np.array([0] + [subcategories[c] for c in news["subcategory"]], dtype=np.int32),
    )
    np.save(out / "entity_emb.npy", entity_emb)
    if glove_path:
        np.save(out / "glove.npy", load_glove(glove_path, vocab))

    # ---- hành vi ----
    # Lượt quét đầu chỉ đọc user và thời gian (nhẹ) để có mốc thời gian chung và bảng user; sau đó mỗi tập được
    # đọc riêng theo từng khúc rồi giải phóng, để MIND-large kèm tập test vừa RAM ~30 GB.
    users_times = {s: read_behavior_users_times(d / "behaviors.tsv") for s, d in split_dirs.items()}
    base = min(df["time"].min() for df in users_times.values()).normalize()
    user_index = {u: i for i, u in enumerate(users_times["train"]["user_id"].unique(), start=1)}
    num_hours = 1 + max(int((df["time"].max() - base) / pd.Timedelta(hours=1)) for df in users_times.values())
    num_users = {s: int(df["user_id"].nunique()) for s, df in users_times.items()}
    del users_times
    clicks = np.zeros((len(news_index) + 1, num_hours), dtype=np.int32)
    shows = np.zeros_like(clicks)

    stats = {}
    for split, d in split_dirs.items():
        arr = behavior_arrays(d / "behaviors.tsv", news_index, user_index, base)
        np.savez(out / f"behaviors_{split}.npz", **arr)
        hours, cand, cand_ptr, label = arr["time"], arr["cand"], arr["cand_ptr"], arr["label"]
        cell = cand.astype(np.int64) * num_hours + np.repeat(hours, np.diff(cand_ptr))
        shows += np.bincount(cell, minlength=shows.size).reshape(shows.shape).astype(np.int32)
        clicked = label == 1  # tập test không có nhãn nên chỉ góp vào số lần hiển thị
        clicks += np.bincount(cell[clicked], minlength=clicks.size).reshape(clicks.shape).astype(np.int32)
        del cell
        stats[split] = {
            "impressions": len(arr["impression_id"]), "users": num_users[split],
            "candidates": int(len(cand)), "clicks": int(clicked.sum()),
            "hours": [int(hours.min()), int(hours.max())],
        }
        print(f"{split}: {stats[split]}", flush=True)
        if split == "train":  # đồ thị đồng-click chỉ xây từ tập train để không rò rỉ dữ liệu dev
            train_seqs, train_hours = user_sequences(arr["user"], hours, arr["hist_ptr"], arr["hist"], cand_ptr, cand,
                                                     label, return_hours=True)
            first_day, last_day = int(hours.min()) // 24, int(hours.max()) // 24
        del arr, hours, cand, cand_ptr, label, clicked
    np.savez_compressed(out / "popularity.npz", clicks=clicks, shows=shows)
    # Ảnh chụp theo ngày: lượt hiển thị ngày d dùng ảnh chụp d - first_day, gồm lịch sử và các click train
    # của những ngày TRƯỚC d. Ảnh chụp cuối (đủ mọi click train) dùng cho dev, test và demo.
    avail = [np.where(h < 0, 0, h // 24 - first_day + 1) for h in train_hours]
    cf_neighbors, cf_weights = build_coclick_snapshots(train_seqs, avail, last_day - first_day + 2, len(news_index) + 1)
    np.savez_compressed(out / "cf.npz", neighbors=cf_neighbors, weights=cf_weights, first_day=first_day)
    covered = ", ".join(str(int((nb[:, 0] > 0).sum())) for nb in cf_neighbors)
    print(f"đồ thị đồng-click: {len(cf_neighbors)} ảnh chụp theo ngày, số tin có hàng xóm: {covered}")

    with open(out / "meta.pkl", "wb") as f:
        pickle.dump({
            "news_ids": [""] + news["news_id"].tolist(),
            "title": [""] + news["title"].tolist(),
            "abstract": [""] + news["abstract"].tolist(),
            "category": [""] + news["category"].tolist(),
            "subcategory": [""] + news["subcategory"].tolist(),
            "url": [""] + news["url"].tolist(),
            "news_index": news_index,
            "vocab": vocab,
            "categories": categories,
            "subcategories": subcategories,
            "users": [""] + list(user_index),
        }, f, protocol=pickle.HIGHEST_PROTOCOL)

    info = {
        "num_news": len(news_index) + 1, "vocab_size": len(vocab), "num_users": len(user_index) + 1,
        "num_categories": len(categories) + 1, "num_subcategories": len(subcategories) + 1,
        "num_entities": len(entity_index) + 1, "entity_dim": entity_dim,
        "num_hours": num_hours, "base_time": str(base), "max_title_len": max_title_len,
        "splits": list(split_dirs), "glove": bool(glove_path), "stats": stats,
    }
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def add_glove(out_dir, glove_path):
    """Thêm glove.npy cho dữ liệu đã tiền xử lý (dùng từ điển đã lưu trong meta.pkl), không phải xử lý lại từ đầu."""
    out = Path(out_dir)
    with open(out / "meta.pkl", "rb") as f:
        vocab = pickle.load(f)["vocab"]
    np.save(out / "glove.npy", load_glove(glove_path, vocab))
    info = json.loads((out / "info.json").read_text(encoding="utf-8"))
    info["glove"] = True
    (out / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw", help="thư mục chứa MIND<size>_train, _dev, _test")
    parser.add_argument("--size", default="large", choices=["large", "small"])
    parser.add_argument("--out", help="mặc định data/processed/mind_<size>")
    parser.add_argument("--no-test", action="store_true", help="bỏ qua tập test")
    parser.add_argument("--max-title-len", type=int, default=30)
    parser.add_argument("--min-word-freq", type=int, default=1)
    parser.add_argument("--max-entities", type=int, default=8)
    parser.add_argument("--glove", help="đường dẫn glove.840B.300d.txt (cho baseline NRMS-GloVe)")
    parser.add_argument("--add-glove-only", action="store_true",
                        help="chỉ thêm glove.npy vào dữ liệu đã tiền xử lý ở --out (cần --glove)")
    args = parser.parse_args()
    if args.add_glove_only:
        add_glove(args.out or f"data/processed/mind_{args.size}", args.glove)
        return

    raw = Path(args.raw)
    dirs = {s: raw / f"MIND{args.size}_{s}" for s in SPLITS}
    if args.no_test or not (dirs["test"] / "behaviors.tsv").exists():
        dirs.pop("test")
    build(dirs, args.out or f"data/processed/mind_{args.size}", args.max_title_len,
          args.min_word_freq, args.max_entities, args.glove)


if __name__ == "__main__":
    main()
