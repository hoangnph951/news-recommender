"""Lọc cộng tác item-based (đồ thị đồng-click) và gợi ý dựa trên ràng buộc trong demo."""
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from newsrec.model import CoClick, build_model
from newsrec.preprocess import build_coclick, user_sequences


def test_coclick_graph_counts_nearby_pairs():
    # user 1 đọc 1 -> 2 -> 3, user 2 đọc 2 -> 3: cặp (2, 3) xuất hiện 2 lần, (1, 2) 1 lần
    nb, w = build_coclick([np.array([1, 2, 3]), np.array([2, 3])], num_news=5, window=1, top_k=3)
    assert nb[2].tolist()[:2] == [3, 1]                # hàng xóm mạnh nhất của tin 2 là tin 3
    assert w[2, 0] == pytest.approx(2 / np.sqrt(2 * 2))  # 2 lần đồng-click / sqrt(n_2 * n_3)
    assert set(nb[1].tolist()) == {2, 0}               # chỉ có 1 hàng xóm, còn lại là padding 0
    assert (nb[0] == 0).all() and (nb[4] == 0).all()   # tin padding và tin không ai đọc


def test_user_sequences_history_then_clicks_in_time_order():
    users = np.array([7, 7, 9])
    hours = np.array([5, 1, 3])
    hist_ptr, hist = np.array([0, 2, 4, 5]), np.array([10, 11, 10, 11, 12])
    cand_ptr, cand = np.array([0, 2, 4, 6]), np.array([20, 21, 22, 23, 24, 25])
    label = np.array([1, 0, 0, 1, 1, 0], dtype=np.int8)
    seqs = user_sequences(users, hours, hist_ptr, hist, cand_ptr, cand, label)
    assert [s.tolist() for s in seqs] == [[10, 11, 23, 20], [12, 24]]  # click lúc giờ 1 đứng trước giờ 5


def test_coclick_score_uses_only_history_neighbors():
    nb = np.array([[0, 0], [2, 3], [1, 0], [1, 0]])
    w = np.array([[0, 0], [0.5, 0.25], [0.5, 0], [0.25, 0]], dtype=np.float32)
    cf = CoClick(nb, w)
    hist = torch.tensor([[0, 2, 3]])
    cands = torch.tensor([[1, 2]])
    assert torch.allclose(cf.raw(cands, hist), torch.tensor([[0.75, 0.0]]))  # tin 2 có hàng xóm 1, không nằm trong lịch sử
    assert torch.allclose(cf(cands, hist), torch.zeros(1, 2))  # khởi tạo 0: chưa ảnh hưởng điểm


def test_preprocess_writes_coclick_graph(data):
    nb, w = data.cf
    assert nb.shape == (data.info["num_news"], 20) and nb.shape == w.shape
    assert (nb[1:, 0] > 0).any() and nb.max() < data.info["num_news"]
    assert (w >= 0).all()


def test_model_with_and_without_cf(cfg, data):
    model = build_model(cfg, data)
    assert model.coclick is not None
    cfg["model"]["cf"] = False
    assert build_model(cfg, data).coclick is None


@pytest.fixture
def client(data_dir, tmp_path, monkeypatch):
    import app.main as main

    monkeypatch.setenv("NEWSREC_DATA", str(data_dir))
    monkeypatch.setenv("NEWSREC_RUN", str(tmp_path / "missing"))
    monkeypatch.setenv("NEWSREC_FEEDBACK", str(tmp_path / "feedback.db"))
    main.get_recommender.cache_clear()
    yield TestClient(main.app)
    main.get_recommender.cache_clear()


def test_constraints_filter_by_category(client):
    cats = client.get("/api/categories").json()
    assert {c["name"] for c in cats} == {"sports", "finance", "tech"}
    rec = client.get("/api/recommend", params={"user_id": "__new__", "k": 5, "categories": "tech"}).json()
    assert len(rec["items"]) == 5 and {i["category"] for i in rec["items"]} == {"tech"}
    assert rec["relaxed"] == []


def test_constraints_are_relaxed_when_not_enough_news(client):
    # chỉ có 10 tin công nghệ: đòi 15 tin thì phải nới ràng buộc chuyên mục
    rec = client.get("/api/recommend", params={"user_id": "__new__", "k": 15, "categories": "tech"}).json()
    assert len(rec["items"]) == 15 and rec["relaxed"] == ["chuyên mục"]
    # độ mới 1 giờ quá chặt: nới độ mới trước, rồi mới đến chuyên mục
    rec = client.get("/api/recommend", params={"user_id": "__new__", "k": 15, "categories": "tech",
                                               "max_age_hours": 1}).json()
    assert rec["relaxed"] == ["độ mới", "chuyên mục"]
