"""Độ giống giữa tin ứng viên và các tin vừa đọc (kiểm chứng giả thuyết của Wu et al., SIGIR 2022)."""
import pytest
import torch

from newsrec.data import TrainDataset, collate
from newsrec.model import RecentSimilarity, build_model

E = torch.eye(4)  # 4 "chủ đề" trực giao


def test_raw_uses_only_most_recent_valid_news():
    rs = RecentSimilarity(last=2)
    # lịch sử pad trái: user 0 đọc chủ đề 0 từ lâu, 2 tin gần nhất là chủ đề 1 và 2; user 1 chưa đọc gì
    hist = torch.stack([torch.stack([E[0], E[1], E[2]]), torch.zeros(3, 4)])
    ids = torch.tensor([[5, 6, 7], [0, 0, 0]])
    cands = torch.stack([E[[0, 1, 3]], E[[0, 1, 3]]])
    raw = rs.raw(hist, ids, cands)
    assert raw[0].tolist() == pytest.approx([0.0, 1.0, 0.0])  # chủ đề 0 đọc từ lâu nên không tính
    assert raw[1].tolist() == [0.0, 0.0, 0.0]                 # chưa đọc tin nào: đặc trưng bằng 0


def test_starts_at_zero_and_sign_decides_direction():
    rs = RecentSimilarity(last=1)
    hist, ids = E[[0, 1]].unsqueeze(0), torch.tensor([[3, 4]])
    cands = E[[1, 2]].unsqueeze(0)               # ứng viên 0 trùng chủ đề tin vừa đọc, ứng viên 1 thì không
    assert torch.equal(rs(hist, ids, cands), torch.zeros(1, 2))
    with torch.no_grad():
        rs.weight.fill_(-1.0)                    # hệ số âm: tránh gợi ý trùng lặp
    score = rs(hist, ids, cands)
    assert score[0, 0] < score[0, 1]


def test_model_trains_weight_and_can_turn_off(cfg, data):
    model = build_model(cfg, data)
    assert model.recent_sim is not None and model.recent_sim.last == cfg["model"]["recent_sim"]
    batch = collate([TrainDataset(data.split("train"), cfg["model"]["max_history"])[i] for i in range(8)])
    model(batch)["scores"].logsumexp(-1).sum().backward()
    assert model.recent_sim.weight.grad is not None and model.recent_sim.weight.grad != 0
    cfg["model"]["recent_sim"] = 0
    assert build_model(cfg, data).recent_sim is None
