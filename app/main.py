"""Demo web: gợi ý bài báo mới (lấy từ RSS) cho một người dùng, và trang kết quả thực nghiệm.

Trang gợi ý có ba mục:
  * Dành cho bạn: 10 tin theo điểm của mô hình đã huấn luyện, kèm điểm và lý do ("vì bạn đã đọc ...": các tin đã đọc đẩy điểm lên nhiều nhất).
    Trước mô hình là tầng chọn ứng viên (newsrec/candidates.py: hợp sở thích, đang nổi, đọc cùng, mới nhất); sau mô hình
    bỏ bản tin trùng nhau và tin gần như trùng với tin vừa đọc (cosine giữa hai vector tin > SAME_STORY).
  * Khám phá: 5 tin được đọc nhiều nhất trong 24 giờ.
  * Gợi ý từ người đọc giống bạn: 5 tin theo lọc cộng tác dựa trên người dùng (newsrec/usercf.py).
Chỉ gợi ý tin còn sống: đăng trong WINDOW giờ trước "bây giờ". Bài mới chưa có ai đọc thật nên lượt đọc, "Khám phá" và
lọc cộng tác dùng log mô phỏng ở mức từng người đọc (newsrec/simulate.py), cộng các lượt bấm thật trong demo; giao diện
gắn nhãn "mô phỏng". Nhánh độ phổ biến của mô hình cũng đọc số lượt hiển thị và click từ log này, nên thứ tự của
"Dành cho bạn" phụ thuộc vào giả định của mô phỏng, không phải hành vi đọc thật.
Kho tin có hai phần: bài RSS (newsrec/crawl.py) và các tin chỉ có trong tập test của MIND-large (newsrec/teststore.py,
tuần 16 đến 22/11/2019). Giờ đăng của từng phần được dịch cùng một khoảng để bài mới nhất của phần đó trùng với lúc mở
demo: khoảng cách giữa các bài giữ nguyên, file bài đã lưu không đổi. Phần test không có ảnh và link bài; giờ đăng của
nó là lần hiển thị đầu tiên trong tập test.

Chạy (từ thư mục gốc của repo):
    uvicorn app.main:app
rồi mở http://127.0.0.1:8000

Biến môi trường:
    NEWSREC_DATA  thư mục tiền xử lý (mặc định data/processed/mind_large)
    NEWSREC_RUN   thư mục run đã huấn luyện, có config.yaml, best.pt, news_vecs.npy (mặc định runs/full_seed42)
    NEWSREC_RUNS  thư mục chứa các run của hệ thống chính, tên bắt đầu bằng "full" (mặc định runs)
    NEWSREC_RUNS_SMALL  thư mục chứa các run ablation trên MIND-small, tên bắt đầu bằng "abl_" (mặc định runs_small)
    NEWSREC_CRAWL thư mục lưu bài crawl về (mặc định: thư mục "crawled" cạnh file feedback, tức data/crawled)
    NEWSREC_TEST  thư mục kho tin tập test do `python -m newsrec.teststore` tạo (mặc định: "test_store" cạnh file feedback)
    NEWSREC_KEEP_STATE  đặt "1" để giữ lượt đọc và chủ đề đã chọn giữa các lần chạy; mặc định demo tự xoá chúng lúc khởi
                  động và lúc tắt (xem reset_all), nên mỗi lần chạy lại bắt đầu từ trạng thái sạch
"""
import os
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from newsrec import candidates as retrieval, crawl, heuristics, simulate, teststore
from newsrec.analysis import GROUPS, results_table
from newsrec.config import load_config
from newsrec.data import MindData
from newsrec.model import Popularity, build_model
from newsrec.usercf import UserCF

STATIC = Path(__file__).parent / "static"
WINDOW = simulate.WINDOW   # tin còn sống: đăng trong 72 giờ trước "bây giờ" (trên MIND, 93,3% số click rơi vào tin <= 72 giờ)
SAME_STORY = 0.96          # cosine giữa hai vector tin: cao hơn thì coi là cùng một bản tin
RECENT_READ = 20           # không gợi ý tin gần như trùng với ngần này tin đọc gần nhất,
SAME_EVENT_HOURS = 24      # nếu hai bài đăng cách nhau không quá ngần này giờ (bài cách xa hơn thường là số sau của một
                           # chuyên mục định kỳ, ví dụ "Week 11" và "Week 12": trên MIND người đọc vẫn bấm, xem runs/heuristics.md)
SIM_READERS = 20000        # số người dùng MIND thật làm người đọc mô phỏng; mỗi người bấm ~6 tin mới, nên kho ~13.500 tin sống
                           # cần cỡ này để đa số tin có người đọc (2.000 người: 83% tin sống không có lượt đọc nào)
ENCODE_CHUNK = 1000        # số bài mã hoá giữa hai lần lưu cache vector
K_FOR_YOU, K_EXPLORE, K_CF = 10, 5, 5
REASON_MIN_SHARE = 0.1     # tin đã đọc chỉ được nêu làm lý do nếu đóng góp ít nhất ngần này phần tổng đóng góp dương
CANDIDATE_SIZES = retrieval.SIZES  # 500 hợp sở thích, 1.000 đang nổi, 100 đọc cùng, 100 mới nhất
# Người dùng mẫu: hồ sơ đọc dựng từ các bài được đọc nhiều nhất của chủ đề (chuyên mục, chuyên mục con)
PERSONAS = {
    "demo:nba": ("Mẫu · Fan bóng rổ NBA", [("sports", "basketball_nba")]),
    "demo:invest": ("Mẫu · Nhà đầu tư", [("finance", None)]),
    "demo:cars": ("Mẫu · Mê xe", [("autos", None)]),
    "demo:world": ("Mẫu · Chính trị, thế giới", [("news", "newspolitics"), ("news", "newsworld")]),
}
SEEDS_PER_TOPIC = 3     # số bài đọc giả định cho mỗi chủ đề của người dùng mẫu
SEEDS_PER_CATEGORY = 2  # và cho mỗi chuyên mục người dùng mới chọn lúc bắt đầu


class Recommender:
    def __init__(self, data_dir, run_dir, feedback_db, crawl_dir=None, test_dir=None):
        self.lock = threading.RLock()         # FastAPI chạy các request trên nhiều luồng
        self.crawl_lock = threading.Lock()    # mỗi lúc chỉ một lượt crawl
        self.crawl_dir = Path(crawl_dir or Path(feedback_db).parent / "crawled")
        self.test_dir = Path(test_dir or Path(feedback_db).parent / "test_store")
        self.data = MindData(data_dir)
        self.meta = self.data.meta
        self.user_ids = self.meta["users"]
        self.user_index = {u: i for i, u in enumerate(self.user_ids) if u}
        self._index_last_impressions()
        self.category = np.array(self.meta["category"], dtype=object)  # tên chuyên mục, bài crawl được nối thêm
        self.n_mind = self.data.info["num_news"]  # chỉ số >= n_mind là bài crawl
        self.fresh = {}  # chỉ số tin -> bài mới (RSS hoặc tập test): nguồn, giờ đăng, ảnh, thẻ
        self.shift = 0.0  # số giây cộng vào giờ đăng thật của bài RSS để kho tin thành "tin vừa đăng"
        self.test_shift = None  # như trên cho kho tin tập test (tuần 11/2019); đặt một lần lúc nạp, không trượt theo giờ
        self.pub = np.zeros(0)  # giờ đăng sau khi dịch của từng bài mới, theo chỉ số - n_mind

        run = Path(run_dir)
        self.run_dir, self.encoder, self.model = run, None, None
        if (run / "news_vecs.npy").exists():
            cfg = load_config(run / "config.yaml")
            self.model = build_model(cfg, self.data, with_text=False).eval()
            state = torch.load(run / "best.pt", map_location="cpu")["model"]
            self.model.load_state_dict({k: v for k, v in state.items() if not k.startswith("news_encoder.")})
            self.vecs = torch.from_numpy(np.load(run / "news_vecs.npy").astype(np.float32))
            self.max_history = cfg["model"]["max_history"]
            self.method = cfg.get("method", cfg["name"])
            self.cfg = cfg
        else:
            self.method = "Chưa có mô hình: chỉ có mục Khám phá và lọc cộng tác"

        self.db = sqlite3.connect(feedback_db, check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS clicks (user TEXT, news_id TEXT, ts REAL)")
        self.db.execute("CREATE TABLE IF NOT EXISTS interests (user TEXT, category TEXT)")
        self.interests = {}  # chuyên mục người dùng mới chọn lúc bắt đầu
        for user, category in self.db.execute("SELECT user, category FROM interests"):
            self.interests.setdefault(user, []).append(category)

        self._readers()
        rss = crawl.load_articles(self.crawl_dir)
        if sum(crawl.relabel(a) for a in rss):  # bài lưu từ bản cũ: gán lại nhãn theo bảng hiện tại
            crawl.save_articles(self.crawl_dir, rss)
        test = crawl.load_articles(self.test_dir)
        if rss or test:
            vectors = [self._vectors(rss, self.crawl_dir), self._vectors(test, self.test_dir)]
            self.add_articles(rss + test, None if self.model is None else np.concatenate(vectors))
        else:
            self._simulate()
        self._load_clicks()

    # ---- người dùng MIND ----
    def _index_last_impressions(self):
        """Impression gần nhất của mỗi user (train hoặc dev) để lấy lịch sử đọc mới nhất."""
        self.splits = [s for s in ("train", "dev") if self.data.has_split(s)]
        users, times, refs = [], [], []
        for k, s in enumerate(self.splits):
            beh = self.data.split(s)
            users.append(beh.user)
            times.append(beh.time)
            refs.append(np.stack([np.full(len(beh), k), np.arange(len(beh))], 1))
        users, times, refs = np.concatenate(users), np.concatenate(times), np.concatenate(refs)
        order = np.lexsort((times, users))
        last = np.r_[users[order][1:] != users[order][:-1], True]
        self.last_ref = {int(u): tuple(r) for u, r in zip(users[order][last], refs[order][last]) if u > 0}

    def base_history(self, user):
        """Lịch sử gốc trong MIND (rỗng với người dùng không thuộc MIND)."""
        if user in self.user_index and self.user_index[user] in self.last_ref:
            split, i = self.last_ref[self.user_index[user]]
            beh = self.data.split(self.splits[split])
            return beh.history(i).tolist() + beh.candidates(i)[beh.labels(i) == 1].tolist()
        return []

    def history(self, user):
        """Lịch sử gốc, rồi các bài đọc giả định từ chủ đề (người dùng mẫu hoặc chủ đề đã chọn), rồi các click trong demo."""
        return self.base_history(user) + self.seeds(user) + self.extra.get(user, [])

    def _readers(self):
        """Người đọc mô phỏng: SIM_READERS người dùng MIND thật có lịch sử từ 5 tin, cùng cơ cấu chuyên mục của họ."""
        rng = np.random.default_rng(simulate.SEED)
        pool = [u for u in self.last_ref]
        pick = rng.choice(pool, min(SIM_READERS, len(pool)), replace=False)
        self.reader_ids = [self.user_ids[int(u)] for u in pick]
        self.reader_hist = [self.base_history(u) for u in self.reader_ids]
        sub = np.array(self.meta["subcategory"][: self.n_mind], dtype=object)
        self.cats = sorted({str(c) for c in self.category[1 : self.n_mind]})
        self.subs = sorted({str(c) for c in sub[1:]})
        self.reader_cat = simulate.profiles([self.category[h] for h in self.reader_hist], self.cats)
        self.reader_sub = simulate.profiles([sub[h] for h in self.reader_hist], self.subs)
        self.reader_of = {u: v for v, u in enumerate(self.reader_ids)}

    # ---- bài crawl ----
    def _run_key(self):
        stat = (self.run_dir / "best.pt").stat()
        return f"{self.run_dir.name}:{stat.st_size}:{int(stat.st_mtime)}"

    def _vectors(self, articles, directory):
        """Vector của các bài trong `directory`, lấy từ cache (vecs.npz ở đó) và chỉ mã hoá những bài chưa có.
        None nếu không có mô hình."""
        if self.model is None:
            return None
        if not articles:
            return np.zeros((0, self.vecs.shape[1]), np.float32)
        # Khoá gồm cả nhãn: vector phụ thuộc chuyên mục, nên đổi nhãn thì phải mã hoá lại bài đó
        label = lambda a: f"{a['news_id']}|{a['category']}|{a['subcategory']}"  # noqa: E731
        cache, path, key = {}, Path(directory) / "vecs.npz", self._run_key()
        if path.exists():
            with np.load(path) as f:
                if str(f["run"]) == key:  # đổi mô hình thì mã hoá lại
                    cache = dict(zip(f["ids"].tolist(), f["vecs"]))
        missing = [a for a in articles if label(a) not in cache]
        if missing:
            if self.encoder is None:
                from newsrec.encode import ArticleEncoder

                self.encoder = ArticleEncoder(self.cfg, self.data, self.run_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name("vecs.tmp.npz")
            for start in range(0, len(missing), ENCODE_CHUNK):  # lưu từng đoạn: kho lớn mã hoá lâu, bị ngắt thì không mất hết
                part = missing[start : start + ENCODE_CHUNK]
                cache.update(zip((label(a) for a in part), self.encoder(part)))
                np.savez(tmp, run=key, ids=np.array(list(cache)), vecs=np.stack(list(cache.values())))
                tmp.replace(path)
                print(f"mã hoá {min(start + ENCODE_CHUNK, len(missing)):,}/{len(missing):,} bài mới ({path.parent.name})", flush=True)
            cache = {label(a): cache[label(a)] for a in articles}  # bỏ vector của nhãn cũ
            np.savez(tmp, run=key, ids=np.array(list(cache)), vecs=np.stack(list(cache.values())))
            tmp.replace(path)
        return np.stack([cache[label(a)] for a in articles])

    def add_articles(self, articles, vectors):
        """Nối bài mới vào cuối kho tin, rồi chạy lại mô phỏng trên toàn bộ bài."""
        with self.lock:
            m, start = self.meta, len(self.meta["news_ids"])
            for offset, a in enumerate(articles):
                self.fresh[start + offset] = a
                m["news_index"][a["news_id"]] = start + offset
                for key, field in (("news_ids", "news_id"), ("title", "title"), ("abstract", "abstract"),
                                   ("category", "category"), ("subcategory", "subcategory"), ("url", "url")):
                    m[key].append(a[field])
            self.category = np.append(self.category, np.array([a["category"] for a in articles], dtype=object))
            self._set_times()
            if vectors is not None:
                self.vecs = torch.cat([self.vecs, torch.from_numpy(vectors.astype(np.float32))])
            self._simulate()

    def _set_times(self):
        """Dịch giờ đăng của từng kho tin về gần lúc mở demo: bài mới nhất của kho trùng với "bây giờ". Kho RSS tính lại
        mỗi lần lấy tin mới; kho tập test chỉ tính một lần, để các bài của nó già đi theo giờ thật."""
        now = time.time()
        rss = [a["published"] for a in self.fresh.values() if a.get("corpus") != teststore.CORPUS]
        test = [a["published"] for a in self.fresh.values() if a.get("corpus") == teststore.CORPUS]
        self.shift = max(0.0, now - max(rss)) if rss else 0.0
        if test and self.test_shift is None:
            self.test_shift = now - max(test)
        self.pub = np.array([self.fresh[i]["published"] + self._shift_of(self.fresh[i])
                             for i in range(self.n_mind, self.n_mind + len(self.fresh))], dtype=float)

    def _shift_of(self, article):
        return self.test_shift if article.get("corpus") == teststore.CORPUS else self.shift

    def clock(self):
        """"Bây giờ" của demo: giờ thật, nhưng không quá 2 giờ sau bài mới nhất, để kho tin chưa kịp lấy lại vẫn dùng được."""
        newest = self.pub.max() if len(self.pub) else time.time()
        return min(time.time(), newest + 2 * 3600)

    def published(self, idx):
        """Giờ đăng dùng trong demo (đã dịch về gần lúc mở demo)."""
        if int(idx) not in self.fresh:
            raise KeyError(idx)
        return float(self.pub[int(idx) - self.n_mind])

    def _simulate(self):
        """Log mô phỏng trên toàn bộ bài crawl, và lọc cộng tác dựng từ lịch sử MIND + bài mới mà người đọc mô phỏng đã bấm."""
        articles = [{**self.fresh[i], "published": self.published(i)}
                    for i in range(self.n_mind, self.n_mind + len(self.fresh))]
        self.sim = simulate.Simulation(articles, self.reader_cat, self.cats, self.reader_sub, self.subs, self.clock())
        self.sim_reads, self.sim_shows = self.sim.reads(len(articles))
        clicked = self.sim.clicked_by_user(len(self.reader_ids))
        self.reader_fresh = [[self.n_mind + i for i in c] for c in clicked]
        self.cf = UserCF([h + f for h, f in zip(self.reader_hist, self.reader_fresh)])
        self.sim_readers = np.zeros(len(articles), dtype=np.int64)  # số người đọc mô phỏng khác nhau trong 24 giờ
        recent = self.sim.click & (self.sim.hour < 24)
        pairs = np.unique(np.stack([self.sim.item[recent], self.sim.user[recent]], 1), axis=0) if recent.any() else np.zeros((0, 2), int)
        np.add.at(self.sim_readers, pairs[:, 0], 1)

    def _load_clicks(self):
        self.extra, self.real = {}, []  # click trong demo: lịch sử thêm của từng người, và (người, tin, thời điểm)
        for user, news_id, ts in self.db.execute("SELECT user, news_id, ts FROM clicks ORDER BY ts"):
            if news_id in self.meta["news_index"]:
                idx = self.meta["news_index"][news_id]
                self.extra.setdefault(user, []).append(idx)
                self.real.append((user, idx, ts))

    def refresh(self, fetch=None):
        """Lấy tin mới từ RSS (kèm thẻ của trang bài), mã hoá và thêm vào kho. Mạng và mã hoá chạy ngoài khoá."""
        if not self.crawl_lock.acquire(blocking=False):
            return None
        try:
            start = time.time()
            old = self._rss()
            articles, errors = crawl.crawl(fetch=fetch, existing=list(self.fresh.values()))
            new = crawl.unique(articles, list(self.fresh.values()))
            if new:
                vectors = self._vectors(old + new, self.crawl_dir)
                with self.lock:
                    self.add_articles(new, None if vectors is None else vectors[len(old):])
                crawl.save_articles(self.crawl_dir, self._rss())
            return {"added": len(new), "total": len(self._rss()), "errors": errors,
                    "pages": sum(a.get("page") == "ok" for a in new), "seconds": round(time.time() - start, 1)}
        finally:
            self.crawl_lock.release()

    def _rss(self):
        return [a for a in self.fresh.values() if a.get("corpus") != teststore.CORPUS]

    # ---- số liệu của bài ----
    def age_hours(self, ids):
        return (self.clock() - self.pub[np.asarray(ids, dtype=np.int64) - self.n_mind]) / 3600

    def live(self):
        """Tin còn sống: bài mới (RSS hoặc tập test) đăng trong WINDOW giờ trước "bây giờ"."""
        ids = np.arange(self.n_mind, len(self.meta["news_ids"]))
        return ids[self.age_hours(ids) <= WINDOW] if len(ids) else ids

    def reads24(self, ids):
        """Lượt đọc 24 giờ (mô phỏng cộng lượt bấm thật trong demo) và số người đọc khác nhau."""
        ids = np.asarray(ids, dtype=np.int64)
        reads = self.sim_reads[ids - self.n_mind].astype(np.int64)
        readers = self.sim_readers[ids - self.n_mind].copy()
        since = time.time() - 24 * 3600
        pos = {int(i): p for p, i in enumerate(ids)}
        seen = set()
        for user, idx, ts in self.real:
            if ts >= since and idx in pos:
                reads[pos[idx]] += 1
                if (user, idx) not in seen:
                    readers[pos[idx]] += 1
                    seen.add((user, idx))
        return reads, readers

    def popularity_scores(self, ids):
        """f_pop của các bài crawl: MLP độ phổ biến của mô hình, đầu vào là số hiển thị và click theo giờ lấy từ log mô
        phỏng cộng lượt bấm thật trong demo. Trả về [1, C], hoặc None nếu mô hình không có nhánh độ phổ biến."""
        if self.model.popularity is None:
            return None
        hours, sim = simulate.HOURS, self.sim
        shows = np.zeros((len(self.fresh), hours), dtype=np.int32)  # cột cuối là giờ gần nhất
        clicks = np.zeros_like(shows)
        np.add.at(shows, (sim.item, hours - 1 - sim.hour), 1)
        np.add.at(clicks, (sim.item[sim.click], hours - 1 - sim.hour[sim.click]), 1)
        now = time.time()
        for _, idx, ts in self.real:
            ago = max(0, int((now - ts) // 3600))
            if ago < hours and idx >= self.n_mind:
                shows[idx - self.n_mind, hours - 1 - ago] += 1
                clicks[idx - self.n_mind, hours - 1 - ago] += 1
        table = Popularity(clicks, shows, use_clicks=self.model.popularity.use_clicks)
        table.mlp = self.model.popularity.mlp
        local = torch.as_tensor(np.asarray(ids) - self.n_mind, dtype=torch.long).unsqueeze(0)
        return table(local, torch.tensor([hours]))

    def news(self, idx, **extra):
        m, a = self.meta, self.fresh.get(idx, {})
        out = {"news_id": m["news_ids"][idx], "title": m["title"][idx], "abstract": m["abstract"][idx],
               "category": m["category"][idx], "subcategory": m["subcategory"][idx], "url": m["url"][idx],
               "fresh": bool(a), "corpus": a.get("corpus"), "source": a.get("source"), "published": self.published(idx) if a else None,
               "image": a.get("image"),
               "tags": (a.get("section") or []) + (a.get("tags") or []) if a else []}
        if a:
            reads, readers = self.reads24([idx])
            out["stats"] = {"reads": int(reads[0]), "readers": int(readers[0]), "simulated": True,
                            "live": sum(1 for u, i, _ in self.real if i == idx)}
        return {**out, **extra}

    def categories(self):
        with self.lock:
            live = self.live()
            names, counts = np.unique(self.category[live].astype(str), return_counts=True)
        return sorted(({"name": str(c), "count": int(n)} for c, n in zip(names, counts)), key=lambda r: -r["count"])

    def distinct(self, ordered, k):
        """k tin đầu theo thứ tự, bỏ bản tin gần như trùng nhau. Trả về (k tin, số tin bị bỏ)."""
        if self.model is None or not len(ordered):
            return list(ordered)[:k], 0
        ordered = list(ordered)
        keep, n_dup = heuristics.demote_duplicates(np.arange(len(ordered)), self.vecs[ordered].numpy(), SAME_STORY)
        kept = keep[: len(keep) - n_dup] if len(keep) - n_dup >= k else keep  # thiếu tin thì chỉ đẩy bản trùng xuống cuối
        return [int(ordered[p]) for p in kept[:k]], min(n_dup, max(0, len(ordered) - k))

    def near_read(self, ids, history):
        """Mặt nạ các tin cùng một bản tin với một trong RECENT_READ bài mới đọc gần nhất: cosine giữa hai vector tin
        > SAME_STORY và hai bài đăng cách nhau không quá SAME_EVENT_HOURS giờ."""
        recent = [h for h in dict.fromkeys(history[-RECENT_READ:]) if h in self.fresh]
        if self.model is None or not recent or not len(ids):
            return np.zeros(len(ids), dtype=bool)
        unit = lambda v: v / v.norm(dim=1, keepdim=True).clamp_min(1e-9)  # noqa: E731
        sim = (unit(self.vecs[torch.as_tensor(ids, dtype=torch.long)]) @ unit(self.vecs[recent]).T).numpy()
        gap = np.abs(self.age_hours(ids)[:, None] - self.age_hours(recent)[None, :])
        return ((sim > SAME_STORY) & (gap <= SAME_EVENT_HOURS)).any(1)

    # ---- ba mục gợi ý ----
    def constrain(self, ids, valid, k, categories=None, max_age_hours=None):
        """Gợi ý dựa trên ràng buộc (slide L5): chỉ giữ tin thoả yêu cầu; không đủ k tin thì nới độ mới, rồi chuyên mục."""
        by_cat = np.isin(self.category[ids], list(categories)) if categories else np.ones_like(valid)
        by_age = self.age_hours(ids) <= max_age_hours if max_age_hours else np.ones_like(valid)
        relaxed, steps = [], [(valid & by_cat & by_age, None)]
        if max_age_hours:
            steps.append((valid & by_cat, "độ mới"))
        if categories:
            steps.append((valid, "chuyên mục"))
        for mask, dropped in steps:
            if dropped:
                relaxed.append(dropped)
            if mask.sum() >= k:
                return mask, relaxed
        return valid, relaxed

    @torch.no_grad()
    def for_you(self, user, history, k=K_FOR_YOU, categories=None, max_age_hours=None):
        """Dành cho bạn: tầng chọn ứng viên -> điểm của mô hình -> bỏ tin trùng nhau và trùng với tin vừa đọc."""
        empty = {"items": [], "relaxed": [], "candidates": None, "near_read_removed": 0, "duplicates_removed": 0}
        ids = self.live()
        if self.model is None or not len(ids):
            return empty
        valid = ~np.isin(ids, history)
        mask, relaxed = self.constrain(ids, valid, k, categories, max_age_hours)
        ids = ids[mask]
        near = self.near_read(ids, history)
        ids = ids[~near]
        if not len(ids):
            return {**empty, "relaxed": relaxed, "near_read_removed": int(near.sum())}
        recent = history[-self.max_history:]
        hist = torch.zeros(1, self.max_history, dtype=torch.long)
        if recent:  # người mới: lịch sử rỗng, mô hình dùng vector mặc định và cổng eta nghiêng về độ phổ biến
            hist[0, -len(recent):] = torch.tensor(recent)
        hist_vecs = self.vecs[hist]
        reads, _ = self.reads24(ids)
        allowed = set(ids.tolist())
        co = self.cf.coclick([h for h in history if h >= self.n_mind], allowed)
        signals = {
            "interest": retrieval.interest_scores(retrieval.user_interests(self.model, hist_vecs, hist)[0].numpy(),
                                                  self.vecs[torch.from_numpy(ids)].numpy()),
            "trending": reads.astype(np.float64),
            "coclick": np.array([co.get(int(i), 0) for i in ids], dtype=np.float64),
            "newest": -self.age_hours(ids),
        }
        cands, picked = retrieval.generate(ids, signals, CANDIDATE_SIZES)
        # Bài mới không có trong đồ thị đồng-click của MIND: đưa chỉ số 0. Độ phổ biến lấy từ log mô phỏng.
        c = torch.from_numpy(cands).unsqueeze(0)
        out = self.model.score_vectors(hist_vecs, hist, self.vecs[c], torch.zeros_like(c), torch.tensor([0]),
                                       return_weights=True, popularity=self.popularity_scores(cands))
        scores, weights = out["scores"][0].numpy(), out["weights"][0]
        order = np.argsort(-scores, kind="stable")
        top, n_dup = self.distinct(cands[order[: k * 5]].tolist(), k)
        pos = {int(i): p for p, i in enumerate(cands)}
        counts = {name: sum(1 for v in picked.values() if name in v) for name in CANDIDATE_SIZES}
        # Nhãn nguồn chỉ có nghĩa khi nguồn đó đã loại bớt tin; nguồn lấy hết mọi tin thì gắn cho tin nào cũng như nhau
        # (ví dụ lọc một chuyên mục chỉ còn 13 tin trong khi hạn mức mỗi nguồn là 100 đến 1.000)
        selective = {name for name, n in counts.items() if n < len(ids)}
        contrib = self.model.history_contributions(hist_vecs, hist, self.vecs[c], out["weights"])
        items = []
        for i in top:
            p = pos[i]
            because = self.because(hist[0], None if contrib is None else contrib[0, p],
                                   weights[p] if weights.dim() == 2 else weights)  # candidate-aware: riêng cho từng tin
            items.append(self.news(i, score=round(float(scores[p]), 3), because=because,
                                   sources=[s for s in picked.get(i, []) if s in selective]))
        return {"items": items, "relaxed": relaxed, "near_read_removed": int(near.sum()), "duplicates_removed": n_dup,
                "candidates": {"live": int(len(self.live())), "count": int(len(cands)), "sources": counts}}

    def because(self, hist_row, contrib, weights):
        """Tin đã đọc làm tin này được điểm cao ("Vì bạn đã đọc"), mạnh nhất trước, tối đa 3 tin.

        contrib: đóng góp của từng tin đã đọc vào điểm nội dung (NewsRecModel.history_contributions). Chỉ giữ tin đóng góp
        dương và ít nhất REASON_MIN_SHARE tổng phần dương, vì tin kéo điểm xuống hay chỉ nhích điểm không phải là lý do.
        Không có tin nào đủ mạnh thì không nêu lý do. contrib là None (user encoder không phân rã được) thì xếp theo
        trọng số attention, giống cách giải thích trước đây."""
        valid = hist_row != 0
        if contrib is None:
            score, keep = weights, valid
        else:
            score = contrib.masked_fill(~valid, 0)  # vị trí đệm không phải tin đã đọc, không tính vào tổng
            keep = valid & (score > REASON_MIN_SHARE * score.clamp(min=0).sum())
        order = torch.argsort(score, descending=True).tolist()
        return list(dict.fromkeys(self.meta["title"][int(hist_row[p])] for p in order if keep[p]))[:3]

    def explore(self, user, history, k=K_EXPLORE):
        """Khám phá: tin được đọc nhiều nhất trong 24 giờ (chưa đọc, bỏ bản tin trùng nhau)."""
        ids = self.live()
        ids = ids[~np.isin(ids, history)]
        if not len(ids):
            return []
        reads, _ = self.reads24(ids)
        order = ids[np.argsort(-reads, kind="stable")][: k * 4]
        top, _ = self.distinct([int(i) for i in order], k)
        return [self.news(i) for i in top]

    def collaborative(self, user, history, k=K_CF):
        """Gợi ý từ người đọc giống bạn: lọc cộng tác dựa trên người dùng, trên các tin còn sống chưa đọc."""
        if not history:
            return []
        allowed = set(self.live().tolist()) - set(history)
        found = self.cf.recommend(history, allowed, k * 3, exclude=self.reader_of.get(user))
        top, _ = self.distinct([i for i, *_ in found], k)
        info = {i: (s, n, m) for i, s, n, m in found}
        return [self.news(i, cf_score=round(info[i][0], 3), neighbors_read=info[i][1], neighbors=info[i][2]) for i in top]

    def recommend(self, user, k=K_FOR_YOU, categories=None, max_age_hours=None):
        with self.lock:
            history = self.history(user)
            seeds = self.seeds(user)
            out = self.for_you(user, history, k, categories, max_age_hours)
            return {**out, "explore": self.explore(user, history), "collaborative": self.collaborative(user, history),
                    "cold_start": not history, "interests": self.interests.get(user, []),
                    "profile_from_topics": bool(seeds) and not self.base_history(user) and not self.extra.get(user),
                    "constraints": {"categories": categories or [], "max_age_hours": max_age_hours},
                    "window_hours": WINDOW, "stale": time.time() - self.clock() > 3600}

    # ---- hồ sơ mẫu và chủ đề người dùng mới chọn ----
    def topics(self, user):
        """Chủ đề (chuyên mục, chuyên mục con) và số bài giả định cho mỗi chủ đề; rỗng nếu là người dùng thường."""
        if user in PERSONAS:
            return [(c, s, SEEDS_PER_TOPIC) for c, s in PERSONAS[user][1]]
        return [(c, None, SEEDS_PER_CATEGORY) for c in self.interests.get(user, [])]

    def seeds(self, user):
        """Bài đọc giả định dựng từ chủ đề: các bài được đọc nhiều nhất của chủ đề. Không ghi vào lịch sử, không tính là click."""
        topics = self.topics(user)
        if not topics or not self.fresh:
            return []
        ids = self.live()
        if not len(ids):
            return []
        score = self.sim_reads[ids - self.n_mind]
        picked = []
        for category, sub, count in topics:
            rows = [int(i) for i in ids[np.argsort(-score, kind="stable")]
                    if self.category[i] == category and (sub is None or self.meta["subcategory"][i] == sub)]
            picked += rows[:count]
        return list(dict.fromkeys(picked))[::-1]  # bài nổi nhất ở cuối = gần đây nhất

    def set_interests(self, user, categories):
        with self.lock:
            self.interests[user] = list(dict.fromkeys(categories))
            self.db.execute("DELETE FROM interests WHERE user = ?", (user,))
            self.db.executemany("INSERT INTO interests VALUES (?, ?)", [(user, c) for c in self.interests[user]])
            self.db.commit()

    def personas(self):
        return [{"user_id": u, "name": name, "topics": [s or c for c, s in topics]} for u, (name, topics) in PERSONAS.items()]

    def click(self, user, news_id):
        with self.lock:
            idx = self.meta["news_index"].get(news_id)
            if idx is None:
                raise KeyError(news_id)
            ts = time.time()
            self.extra.setdefault(user, []).append(idx)
            self.real.append((user, idx, ts))
            self.db.execute("INSERT INTO clicks VALUES (?, ?, ?)", (user, news_id, ts))
            self.db.commit()

    def reset(self, user):
        """Xoá các lượt đọc và chủ đề đã chọn của một user (lịch sử gốc trong MIND giữ nguyên)."""
        with self.lock:
            self.interests.pop(user, None)
            self.db.execute("DELETE FROM clicks WHERE user = ?", (user,))
            self.db.execute("DELETE FROM interests WHERE user = ?", (user,))
            self.db.commit()
            self._load_clicks()

    def reset_all(self):
        """Đưa demo về trạng thái trước khi thao tác: xoá lượt đọc và chủ đề của mọi người dùng (trong file và trong bộ
        nhớ). Không đụng đến bài đã lấy (data/crawled), kho tin tập test và log mô phỏng: đó là dữ liệu, không phải thao tác."""
        with self.lock:
            self.interests = {}
            self.db.execute("DELETE FROM clicks")
            self.db.execute("DELETE FROM interests")
            self.db.commit()
            self._load_clicks()

    def sample_users(self, limit):
        """Một số người dùng MIND có lịch sử dài để demo (không thuộc nhóm người đọc mô phỏng)."""
        rng = np.random.default_rng(0)
        idx = [u for u in self.last_ref if self.user_ids[int(u)] not in self.reader_of]
        pick = rng.choice(idx, min(len(idx), 3000), replace=False)
        lengths = [len(self.base_history(self.user_ids[int(u)])) for u in pick]
        order = np.argsort(lengths)[::-1][:limit]
        return [{"user_id": self.user_ids[int(pick[j])], "history_len": lengths[j]} for j in order]


@lru_cache
def get_recommender():
    return Recommender(
        os.environ.get("NEWSREC_DATA", "data/processed/mind_large"),
        os.environ.get("NEWSREC_RUN", "runs/full_seed42"),
        os.environ.get("NEWSREC_FEEDBACK", "data/feedback.db"),
        os.environ.get("NEWSREC_CRAWL"),
        os.environ.get("NEWSREC_TEST"),
    )


def reset_enabled():
    return os.environ.get("NEWSREC_KEEP_STATE") != "1"


@asynccontextmanager
async def preload(app):
    rec = get_recommender()  # nạp mô hình lúc khởi động để lần mở trang đầu tiên không phải chờ
    if reset_enabled():
        rec.reset_all()      # phòng lần trước bị tắt đột ngột (đóng cửa sổ dòng lệnh) nên chưa kịp xoá
    yield
    if reset_enabled():
        rec.reset_all()      # tắt demo (Ctrl+C) thì trả về trạng thái ban đầu để demo lại


app = FastAPI(title="News Recommender", lifespan=preload)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class Click(BaseModel):
    user_id: str
    news_id: str


class Interests(BaseModel):
    user_id: str
    categories: list[str]


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/results")
def results_page():
    return FileResponse(STATIC / "results.html")


@app.get("/api/info")
def info():
    rec = get_recommender()
    with rec.lock:
        fresh = rec._rss()
        test = [a["published"] for a in rec.fresh.values() if a.get("corpus") == teststore.CORPUS]
        live = int(len(rec.live()))
        ctr = rec.sim.ctr() if rec.fresh else 0.0
    day = lambda t: time.strftime("%d/%m/%Y", time.gmtime(t))  # noqa: E731
    return {"method": rec.method, "num_fresh": len(fresh), "num_test": len(test), "num_live": live,
            "window_hours": WINDOW, "newest_fresh": max((a["published"] for a in fresh), default=None),
            "test_period": [day(min(test)), day(max(test))] if test else None,
            "sources": len({a["source"] for a in fresh}), "readers": len(rec.reader_ids), "sim_ctr": round(ctr, 4)}


@app.get("/api/users")
def users(limit: int = 30):
    return get_recommender().sample_users(limit)


@app.get("/api/history")
def history(user_id: str, limit: int = 20):
    rec = get_recommender()
    with rec.lock:
        seeds = set(rec.seeds(user_id))
        return [rec.news(int(i), seed=int(i) in seeds) for i in reversed(rec.history(user_id)[-limit:])]


@app.delete("/api/history")
def reset_history(user_id: str):
    get_recommender().reset(user_id)
    return {"ok": True}


@app.post("/api/crawl")
def crawl_news():
    result = get_recommender().refresh()
    if result is None:
        raise HTTPException(409, "đang lấy tin, chờ lượt trước xong")
    return result


@app.get("/api/recommend")
def recommend(user_id: str, k: int = K_FOR_YOU, categories: str = "", max_age_hours: int | None = None):
    chosen = [c for c in categories.split(",") if c]
    return get_recommender().recommend(user_id, k, categories=chosen, max_age_hours=max_age_hours)


@app.get("/api/categories")
def categories():
    return get_recommender().categories()


@app.post("/api/click")
def click(c: Click):
    try:
        get_recommender().click(c.user_id, c.news_id)
    except KeyError:
        raise HTTPException(404, "không có tin này")
    return {"ok": True}


@app.get("/api/personas")
def personas():
    return get_recommender().personas()


@app.post("/api/interests")
def interests(body: Interests):
    get_recommender().set_interests(body.user_id, body.categories)
    return {"ok": True}


@app.get("/api/results")
def results():
    # Hệ thống chính: các seed của full.yaml trên MIND-large. Ablation: các biến thể trên MIND-small.
    # Mọi số đều tính trên phần báo cáo (nửa sau theo thời gian) của dev, giống bảng trong báo cáo.
    main_rows = results_table(os.environ.get("NEWSREC_RUNS", "runs"), include="full")
    ablation = results_table(os.environ.get("NEWSREC_RUNS_SMALL", "runs_small"), include="abl_")
    return {"groups": GROUPS, "main": main_rows, "ablation": ablation}
