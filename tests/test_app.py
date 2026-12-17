"""Demo: mô phỏng người đọc, lọc cộng tác dựa trên người dùng và ba mục gợi ý trên bài báo mới (dữ liệu giả, không mạng)."""
import time

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from newsrec import crawl, simulate
from newsrec.train import train
from newsrec.usercf import UserCF
from tests.test_crawl import FEEDS, fake_fetch


# ---------------------------------------------------------------- newsrec/simulate.py
def articles(n_per_cat=20, hours_ago=30):
    now = time.time()
    return [{"news_id": f"X{c}{i}", "published": now - 3600 * (1 + i * hours_ago / n_per_cat), "category": c,
             "subcategory": f"{c}_sub"} for c in ("a", "b") for i in range(n_per_cat)], now


def test_simulation_log_is_consistent_and_follows_interests():
    arts, now = articles()
    # 200 người thích chuyên mục a, 200 người thích chuyên mục b
    cat = np.array([[0.9, 0.1]] * 200 + [[0.1, 0.9]] * 200)
    sim = simulate.Simulation(arts, cat, ["a", "b"], cat, ["a_sub", "b_sub"], now, seed=1)
    again = simulate.Simulation(arts, cat, ["a", "b"], cat, ["a_sub", "b_sub"], now, seed=1)
    assert (sim.user == again.user).all() and (sim.click == again.click).all()  # lặp lại được
    published = np.array([a["published"] for a in arts])
    shown_at = now - (sim.hour + 0.5) * 3600
    assert (shown_at >= published[sim.item]).all()                               # chỉ hiện bài đã đăng
    clicked = np.stack([sim.user[sim.click], sim.item[sim.click]], 1)
    assert len(np.unique(clicked, axis=0)) == len(clicked)                       # mỗi người bấm một bài tối đa một lần
    assert 0.02 < sim.ctr() < 0.09                                               # MIND: 4,1%
    reads, shows = sim.reads(len(arts), hours=simulate.HOURS)
    assert reads.sum() == sim.click.sum() and (reads <= shows).all()
    is_a = np.array([a["category"] == "a" for a in arts])
    likes_a = sim.user[sim.click] < 200
    assert is_a[sim.item[sim.click][likes_a]].mean() > 0.7 > is_a[sim.item[sim.click][~likes_a]].mean()
    per_user = sim.clicked_by_user(400)
    assert sum(map(len, per_user)) == sim.click.sum()


def test_user_cf_recommends_what_similar_readers_read():
    cf = UserCF([{1, 2, 3, 10}, {1, 2, 3, 11}, {7, 8, 9, 12}])
    near = cf.neighbors({1, 2, 3})
    assert [v for v, _ in near][:2] == [0, 1] and near[0][1] > 0.8
    found = cf.recommend({1, 2, 3}, allowed={10, 11, 12}, k=3)
    assert [i for i, *_ in found] [:2] == [10, 11] and 12 not in [i for i, *_ in found]
    assert cf.recommend({1, 2, 3}, allowed={10, 11, 12}, exclude=0)[0][0] == 11  # bỏ chính người dùng khỏi hàng xóm
    assert cf.coclick({1}, allowed={10, 11, 12}) == {10: 1, 11: 1}
    assert cf.recommend(set(), allowed={10}) == []


# ---------------------------------------------------------------- app
@pytest.fixture
def client_factory(data_dir, tmp_path, monkeypatch):
    import app.main as main

    monkeypatch.setattr(crawl, "FEEDS", FEEDS)
    monkeypatch.setattr(crawl, "fetch_url", lambda url, **_: fake_fetch(url))
    monkeypatch.setitem(main.PERSONAS, "demo:sports", ("Mẫu · Thể thao", [("sports", None)]))

    def make(run_dir):
        monkeypatch.setenv("NEWSREC_DATA", str(data_dir))
        monkeypatch.setenv("NEWSREC_RUN", str(run_dir))
        monkeypatch.setenv("NEWSREC_RUNS", str(tmp_path / "runs"))
        monkeypatch.setenv("NEWSREC_RUNS_SMALL", str(tmp_path / "runs_small"))
        monkeypatch.setenv("NEWSREC_FEEDBACK", str(tmp_path / "feedback.db"))
        monkeypatch.delenv("NEWSREC_CRAWL", raising=False)
        main.get_recommender.cache_clear()
        return TestClient(main.app)

    yield make
    main.get_recommender.cache_clear()


def rec(client, user, **params):
    return client.get("/api/recommend", params={"user_id": user, **params}).json()


def check_common(client):
    """Phần không cần mô hình: lấy tin, Khám phá, đọc, lọc cộng tác, lưu và xoá lượt đọc, các trang."""
    assert rec(client, "__new__")["explore"] == []                    # chưa có bài nào
    result = client.post("/api/crawl").json()
    assert result["added"] == 12 and result["errors"] == []
    assert client.post("/api/crawl").json()["added"] == 0             # lần hai không thêm trùng
    info = client.get("/api/info").json()
    assert info["num_fresh"] == info["num_live"] == 12 and 0 <= info["sim_ctr"] < 0.2

    new = rec(client, "__new__")
    assert new["cold_start"] and new["collaborative"] == []
    assert bool(new["items"]) == ("Chưa có mô hình" not in info["method"])  # người mới vẫn được mô hình xếp hạng
    reads = [i["stats"]["reads"] for i in new["explore"]]
    assert len(new["explore"]) <= 5 and reads and reads[0] == max(reads)  # bản tin trùng nhau bị đẩy xuống cuối
    assert all(i["fresh"] and i["stats"]["simulated"] for i in new["explore"])

    assert new["explore"]                                              # người đọc mô phỏng đã đọc vài bài
    # đường dẫn /tech/ được đổi sang chuyên mục news (khoa học, công nghệ) của MIND; hai nguồn còn lại giữ nhãn nguồn cấp
    assert {c["name"] for c in client.get("/api/categories").json()} == {"sports", "finance", "news"}
    clicked = new["explore"][0]["news_id"]
    assert client.post("/api/click", json={"user_id": "__new__", "news_id": clicked}).json()["ok"]
    after = rec(client, "__new__")
    assert not after["cold_start"]
    assert clicked not in {i["news_id"] for i in after["explore"] + after["collaborative"] + after["items"]}
    assert client.get("/api/history", params={"user_id": "__new__"}).json()[0]["news_id"] == clicked
    assert client.delete("/api/history", params={"user_id": "__new__"}).json()["ok"]
    assert client.get("/api/history", params={"user_id": "__new__"}).json() == []
    for page in ("/", "/results", "/static/style.css"):
        assert client.get(page).status_code == 200
    assert {"main", "ablation"} <= set(client.get("/api/results").json())


def test_demo_without_model(client_factory, tmp_path):
    client = client_factory(tmp_path / "missing")
    assert "Chưa có mô hình" in client.get("/api/info").json()["method"]
    check_common(client)
    assert rec(client, "demo:sports")["items"] == []  # không có mô hình thì không có mục "Dành cho bạn"
    assert client.get("/api/results").json()["main"] == []


def test_demo_with_model(client_factory, cfg, tmp_path, monkeypatch):
    import app.main as main

    cfg["train"]["epochs"] = 1
    run = tmp_path / "runs" / "full_seed42"
    train(cfg, run)
    client = client_factory(run)
    check_common(client)
    r = main.get_recommender()

    out = rec(client, "demo:sports", k=5)
    assert out["profile_from_topics"] and 0 < len(out["items"]) <= 5
    assert all(i["fresh"] and isinstance(i["score"], float) for i in out["items"])
    assert any(i["because"] for i in out["items"])                                  # lý do từ lịch sử đọc
    cand = out["candidates"]
    assert 0 < cand["count"] <= cand["live"] == 12
    history = {h["news_id"] for h in client.get("/api/history", params={"user_id": "demo:sports"}).json()}
    assert history and not history & {i["news_id"] for i in out["items"]}      # không gợi ý lại tin đã đọc
    # Thứ tự theo điểm của mô hình; bản tin trùng nhau bị đẩy xuống cuối (dữ liệu giả có nhiều bài gần như giống hệt)
    scores = [i["score"] for i in out["items"]]
    assert scores[0] == max(scores)
    plain = r.distinct([5, 3, 9], 3)  # danh sách không có bản tin trùng thì giữ nguyên thứ tự
    assert plain[1] == 0 or plain[0] == [5, 3, 9][: len(plain[0])]

    only = rec(client, "demo:sports", categories="finance", k=2)
    assert {i["category"] for i in only["items"]} <= {"finance"}
    # Giờ đăng được dịch để bài mới nhất trùng lúc mở demo, khoảng cách giữa các bài giữ nguyên
    raw = np.array([r.fresh[int(i)]["published"] for i in r.live()])
    moved = np.array([r.published(i) for i in r.live()])
    assert np.allclose(moved - raw, r.shift) and abs(time.time() - moved.max()) < 600
    # Nhánh độ phổ biến nhận số liệu của từng bài, không còn là một hằng số
    pop = r.popularity_scores(r.live())
    assert pop.shape == (1, 12) and float(pop.std()) > 0
    # Tin gần như trùng với tin vừa đọc thì bị loại (một tin luôn trùng với chính nó)
    ids = r.live()
    assert r.near_read(ids, [int(ids[0])])[0] and not r.near_read(ids, [])[0]

    # Lý do "Vì bạn đã đọc": đóng góp của các tin đã đọc cộng lại đúng bằng điểm nội dung của mô hình
    hist = torch.zeros(1, r.max_history, dtype=torch.long)
    seen = r.history("demo:sports")[-r.max_history:]
    hist[0, -len(seen):] = torch.tensor(seen)
    hv, cv = r.vecs[hist], r.vecs[torch.as_tensor(ids, dtype=torch.long)].unsqueeze(0)
    with torch.no_grad():
        scored = r.model.score_vectors(hv, hist, cv, torch.zeros_like(cv[..., 0], dtype=torch.long), torch.tensor([0]),
                                       return_weights=True)
        cand_user = r.model.user_encoder.candidate_aware(hv, hist != 0, cv)[0]
        contrib = r.model.history_contributions(hv, hist, cv, scored["weights"])
    assert torch.allclose(contrib.sum(-1), (cand_user * cv).sum(-1), atol=1e-4)
    assert contrib[..., : r.max_history - len(seen)].eq(0).all()                 # vị trí đệm không đóng góp

    # Chọn lý do: chỉ tin đóng góp dương và đủ lớn, mạnh nhất trước; tin kéo điểm xuống hay chỉ nhích điểm thì bị bỏ
    t = [r.meta["title"][int(i)] for i in ids[:5]]
    row = torch.tensor([0, int(ids[1]), int(ids[2]), int(ids[3]), int(ids[4])])  # vị trí 0 là padding
    same = lambda got, want: got == list(dict.fromkeys(want))  # noqa: E731  (dữ liệu giả có tiêu đề trùng)
    assert same(r.because(row, torch.tensor([9.0, 2.0, -1.0, 0.05, 1.0]), None), [t[1], t[4]])
    assert r.because(row, torch.tensor([0.0, -1.0, -2.0, 0.0, -0.5]), None) == []  # không tin nào đẩy điểm lên
    assert same(r.because(row, None, torch.tensor([0.9, 0.1, 0.5, 0.2, 0.3])), [t[2], t[4], t[3]])  # không phân rã được

    # Nhãn nguồn chỉ hiện khi nguồn đã loại bớt tin: hạn mức lớn hơn kho thì nguồn lấy hết, nhãn không phân biệt được gì
    out = rec(client, "demo:sports", k=12)
    assert all(not {"interest", "newest"} & set(i["sources"]) for i in out["items"])
    monkeypatch.setattr(main, "CANDIDATE_SIZES", {"interest": 3, "trending": 3, "coclick": 3, "newest": 3})
    out = rec(client, "demo:sports", k=12)
    n_cand = out["candidates"]["count"]
    assert n_cand > 3 and len(out["items"]) == n_cand
    for name in ("interest", "newest"):
        assert sum(name in i["sources"] for i in out["items"]) == out["candidates"]["sources"][name] == 3


# ---------------------------------------------------------------- kho tin tập test MIND (newsrec/teststore.py)
def write_test_split(raw, rows, news):
    """rows: (giờ hiển thị, danh sách tin) cho behaviors.tsv; news: (id, chuyên mục, chuyên mục con, tiêu đề) cho news.tsv."""
    raw.mkdir(parents=True)
    behaviors = [f"{i}\tU{i}\t{when}\t\t{' '.join(shown)}" for i, (when, shown) in enumerate(rows, 1)]
    (raw / "behaviors.tsv").write_text("\n".join(behaviors) + "\n", encoding="utf-8")
    lines = [f"{n}\t{cat}\t{sub}\t{title}\tabstract of {title}\thttps://x/{n}.html\t[]\t[]" for n, cat, sub, title in news]
    (raw / "news.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_teststore_keeps_new_news_of_the_last_hours_only(tmp_path):
    from newsrec import teststore

    news = [("N1", "sports", "nba", "Old story"), ("N2", "news", "us", "Seen before"), ("N3", "news", "us", "Fresh one"),
            ("N4", "finance", "markets", "Fresh two"), ("N5", "news", "us", "Never shown")]
    rows = [("11/16/2019 12:00:00 AM", ["N1", "N2"]),            # đầu tuần test
            ("11/22/2019 10:00:00 AM", ["N3", "N1"]),            # N3 lần đầu hiển thị ở đây, N1 đã xuất hiện trước đó
            ("11/22/2019 11:30:00 PM", ["N4", "N3"]),
            ("11/22/2019 11:50:00 PM", ["N4"])]
    write_test_split(tmp_path / "raw", rows, news)
    first, last = teststore.first_shown(tmp_path / "raw" / "behaviors.tsv")
    assert last - first["N3"] == (13 * 60 + 50) * 60 and first["N4"] - first["N3"] == 13.5 * 3600  # lần đầu, không phải lần cuối
    out = teststore.build(tmp_path / "raw", known_ids={"N2"}, hours=24)
    # N1 ngoài 24 giờ cuối, N2 đã có trong dữ liệu đã xử lý, N5 chưa từng hiển thị
    assert [a["news_id"] for a in out] == ["N4", "N3"]                                      # mới nhất trước
    assert all(a["url"] == "" and a["corpus"] == teststore.CORPUS and a["source"] == teststore.SOURCE for a in out)
    assert out[1]["published"] == first["N3"] and out[1]["title"] == "Fresh one"


def test_demo_with_test_store_shifts_its_own_clock(client_factory, cfg, tmp_path):
    import app.main as main

    cfg["train"]["epochs"] = 1
    run = tmp_path / "runs" / "full_seed42"
    train(cfg, run)
    # 30 tin của tuần 11/2019, cách nhau 1 giờ, mới nhất lúc 23:00 ngày 22/11
    end = 1574463600.0
    store = [{"news_id": f"NT{i}", "title": f"Story {i} about {('sports', 'finance', 'news')[i % 3]}",
              "abstract": f"Details of story {i}", "category": ("sports", "finance", "news")[i % 3], "subcategory": "x",
              "url": "", "published": end - 3600 * i, "source": "MIND test", "image": None, "section": [], "tags": [],
              "corpus": "mind_test"} for i in range(30)]
    crawl.save_articles(tmp_path / "test_store", store)
    client = client_factory(run)
    r = main.get_recommender()

    info = client.get("/api/info").json()
    assert info["num_test"] == 30 and info["num_fresh"] == 0 and info["num_live"] == 30
    assert info["test_period"] == ["21/11/2019", "22/11/2019"] and info["sources"] == 0
    pub = np.array([r.published(i) for i in r.live()])
    assert abs(time.time() - pub.max()) < 60 and np.isclose(pub.max() - pub.min(), 29 * 3600)   # khoảng cách giữ nguyên

    out = rec(client, "demo:sports", k=5)
    assert out["items"] and all(i["url"] == "" and i["corpus"] == "mind_test" and i["source"] == "MIND test"
                                for i in out["items"] + out["explore"])
    assert all(i["stats"]["simulated"] for i in out["explore"])
    assert client.post("/api/click", json={"user_id": "u", "news_id": out["items"][0]["news_id"]}).json()["ok"]

    # Lấy tin RSS: kho test không bị ghi vào file RSS, và giờ đăng của nó không trượt theo lượt lấy tin
    before = r.pub[:30].copy()
    assert client.post("/api/crawl").json()["added"] == 12
    saved = crawl.load_articles(tmp_path / "crawled")
    assert len(saved) == 12 and all(a.get("corpus") != "mind_test" for a in saved)
    assert np.array_equal(r.pub[:30], before) and len(r.fresh) == 42
    info = client.get("/api/info").json()
    assert info["num_fresh"] == 12 and info["num_test"] == 30


# ---------------------------------------------------------------- tự reset khi tắt demo
def stored(tmp_path):
    import sqlite3

    db = sqlite3.connect(tmp_path / "feedback.db")
    try:
        return [db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("clicks", "interests")]
    finally:
        db.close()


def test_demo_resets_clicks_and_topics_when_it_stops(client_factory, tmp_path):
    client = client_factory(tmp_path / "missing")
    with client:                                                       # khởi động, rồi tắt khi ra khỏi khối
        assert client.post("/api/crawl").json()["added"] == 12
        news_id = rec(client, "__new__")["explore"][0]["news_id"]
        assert client.post("/api/click", json={"user_id": "u1", "news_id": news_id}).json()["ok"]
        assert client.post("/api/interests", json={"user_id": "u2", "categories": ["sports"]}).json()["ok"]
        assert client.get("/api/history", params={"user_id": "u1"}).json()[0]["news_id"] == news_id
        assert stored(tmp_path) == [1, 1]
    assert stored(tmp_path) == [0, 0]                                  # tắt demo: trạng thái đã được xoá
    assert len(crawl.load_articles(tmp_path / "crawled")) == 12        # bài đã lấy thì giữ lại

    client = client_factory(tmp_path / "missing")
    with client:                                                       # chạy lại: không còn lịch sử
        assert client.get("/api/history", params={"user_id": "u1"}).json() == []
        assert rec(client, "u2")["interests"] == []


def test_demo_clears_leftovers_of_a_crashed_run_and_can_keep_state(client_factory, tmp_path, monkeypatch):
    import sqlite3

    client_factory(tmp_path / "missing")                               # tạo file cơ sở dữ liệu
    import app.main as main
    main.get_recommender()
    db = sqlite3.connect(tmp_path / "feedback.db")
    db.execute("INSERT INTO clicks VALUES ('u1', 'X1', 1.0)")          # còn sót lại vì lần trước bị tắt đột ngột
    db.commit()
    db.close()
    client = client_factory(tmp_path / "missing")
    with client:
        assert stored(tmp_path) == [0, 0]                              # khởi động xoá phần sót lại

    monkeypatch.setenv("NEWSREC_KEEP_STATE", "1")                      # chế độ giữ trạng thái giữa các lần chạy
    client = client_factory(tmp_path / "missing")
    with client:
        db = sqlite3.connect(tmp_path / "feedback.db")
        db.execute("INSERT INTO clicks VALUES ('u1', 'X1', 1.0)")
        db.commit()
        db.close()
    assert stored(tmp_path) == [1, 0]
