"""Quy tắc sau mô hình: đếm số lần bỏ qua, giảm điểm, gộp bản tin trùng."""
import numpy as np

from newsrec.data import Behaviors
from newsrec.heuristics import demote_duplicates, fatigue, ignored_counts


def behaviors(users, times, cands, labels):
    ptr = np.r_[0, np.cumsum([len(c) for c in cands])]
    n = len(users)
    return Behaviors(np.arange(n), np.array(users), np.array(times), np.zeros(n + 1, int), np.zeros(0, int),
                     ptr, np.concatenate(cands), np.concatenate(labels))


def test_ignored_counts_only_earlier_unclicked_impressions_of_same_user():
    # user 1: train thấy tin 5 (không bấm) và tin 6 (bấm); dev lượt 1 thấy 5, 6, 7 không bấm; lượt 2 thấy 5 (bấm), 7
    train = behaviors([1, 2], [0, 0], [np.array([5, 6]), np.array([5])], [np.array([0, 1]), np.array([0])])
    dev = behaviors([1, 1, 0], [10, 11, 11], [np.array([5, 6, 7]), np.array([5, 7]), np.array([5])],
                    [np.array([0, 0, 0]), np.array([1, 0]), np.array([0])])
    # user 2 ở train không ảnh hưởng user 1; user mã 0 (người dùng mới) luôn 0
    assert ignored_counts(train, dev, 100).tolist() == [1, 0, 0, 2, 1, 0]


def test_fatigue_lowers_only_ignored_items():
    scores = np.array([2.0, 1.0, 0.0])
    out = fatigue(scores, [0, 3, 0], gamma=1.0)
    base = fatigue(scores, [0, 0, 0], gamma=1.0)
    assert out[0] == base[0] and out[2] == base[2] and out[1] < base[1]
    assert np.array_equal(fatigue(scores, [5, 5, 5], gamma=0.0), base)


def test_demote_duplicates_moves_near_copies_to_the_end():
    vecs = np.array([[1, 0], [1, 0.01], [0, 1]], dtype=np.float32)  # tin 1 gần như trùng tin 0
    order, n = demote_duplicates(np.array([0, 1, 2]), vecs)
    assert order.tolist() == [0, 2, 1] and n == 1
