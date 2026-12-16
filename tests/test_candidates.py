"""Tầng chọn ứng viên: hợp các nguồn theo hạn mức, đồng-click, và chặn trên của truy xuất đa sở thích."""
import numpy as np
import torch

from newsrec.candidates import coclick_scores, generate, interest_scores, user_interests
from newsrec.model import UserEncoder


def test_generate_takes_top_of_each_source_and_records_sources():
    ids = np.array([10, 11, 12, 13, 14])
    signals = {"interest": np.array([5.0, 4.0, 0.0, 0.0, 1.0]),
               "trending": np.array([0.0, 9.0, 8.0, 0.0, 0.0]),   # 0 = không có click: không lấy
               "coclick": None,                                   # nguồn không dùng được
               "newest": np.array([-1.0, -5.0, -9.0, -0.5, -7.0])}
    cands, picked = generate(ids, signals, {"interest": 2, "trending": 5, "coclick": 3, "newest": 1})
    assert cands.tolist() == [10, 11, 12, 13]                    # hợp, không trùng, theo thứ tự nguồn
    assert picked[11] == ["interest", "trending"] and picked[13] == ["newest"]
    assert 14 not in picked


def test_coclick_scores_sum_weights_from_recent_history():
    neighbors = np.zeros((6, 2), dtype=np.int64)
    weights = np.zeros((6, 2))
    neighbors[1], weights[1] = [3, 4], [0.5, 0.2]   # tin 1 đã đọc: hàng xóm 3, 4
    neighbors[2], weights[2] = [3, 0], [0.25, 0.0]  # tin 2 đã đọc: hàng xóm 3
    out = coclick_scores(np.array([3, 4, 5]), [1, 2, 99], neighbors, weights)  # 99: ngoài đồ thị, bỏ qua
    assert np.allclose(out, [0.75, 0.2, 0.0])


def test_max_interest_score_bounds_miner_content_score():
    """Điểm nội dung của MINER là trung bình có trọng số của <n_c, i_k>, nên không vượt quá max_k <n_c, i_k>: truy xuất
    theo max là chặn trên đúng của phần nội dung."""
    torch.manual_seed(0)
    enc = UserEncoder("miner", 16, {"interests": 4, "attn_hidden": 8, "recency": "position"}, max_history=6).eval()

    class Model:
        user_encoder = enc

    hist_ids = torch.tensor([[0, 0, 3, 5, 7, 9]])
    hist = torch.randn(1, 6, 16)
    cands = torch.randn(1, 20, 16)
    with torch.no_grad():
        cand_user, _, _ = enc.candidate_aware(hist, hist_ids != 0, cands)
        content = (cand_user * cands).sum(-1)[0].numpy()
        bound = interest_scores(user_interests(Model, hist, hist_ids)[0].numpy(), cands[0].numpy())
    assert np.all(content <= bound + 1e-5)
