"""Demo: mô phỏng người đọc, lọc cộng tác dựa trên người dùng và ba mục gợi ý trên bài báo mới (dữ liệu giả, không mạng)."""
import time

import numpy as np
import pytest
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
    assert new["cold_start"] and new["items"] == [] and new["collaborative"] == []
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


def test_demo_with_model(client_factory, cfg, tmp_path):
    import app.main as main

    cfg["train"]["epochs"] = 1
    run = tmp_path / "runs" / "full_seed42"
    train(cfg, run)
    client = client_factory(run)
    check_common(client)
    r = main.get_recommender()

    out = rec(client, "demo:sports", k=5)
    assert out["profile_from_topics"] and 0 < len(out["items"]) <= 5
    assert all(i["fresh"] and i["sources"] and isinstance(i["score"], float) for i in out["items"])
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
    # Tin gần như trùng với tin vừa đọc thì bị loại (một tin luôn trùng với chính nó)
    ids = r.live()
    assert r.near_read(ids, [int(ids[0])])[0] and not r.near_read(ids, [])[0]
