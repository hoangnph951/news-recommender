"""Tin mới và tin chưa có click: các nhóm phải là phép chia không giao nhau, AUC nằm trong thang 0-100."""
import numpy as np

from newsrec import new_items
from newsrec.aspects import Context


def scored_run(tmp_path, data_dir, seed):
    dev = Context(data_dir).dev
    run = tmp_path / f"run{seed}"
    run.mkdir()
    np.save(run / "dev_scores.npy", np.random.default_rng(seed).normal(size=len(dev.cand)).astype(np.float32))
    return str(run)


def test_groups_partition_the_candidates(data_dir):
    ctx = Context(data_dir)
    masks = new_items.group_masks(ctx)
    for split in ("A. Click trước giờ của lượt", "C. Theo tập train"):
        parts = [m for (s, _), m in masks.items() if s == split]
        assert (np.sum(parts, axis=0) == 1).all()                      # mỗi ứng viên thuộc đúng một nhóm
    never_clicked = masks[("A. Click trước giờ của lượt", "chưa có click nào")]
    by_age = [m for (s, _), m in masks.items() if s.startswith("B.")]
    assert (np.sum(by_age, axis=0) <= 1).all() and not (np.any(by_age, axis=0) & ~never_clicked).any()


def test_new_items_report(data_dir, tmp_path):
    ctx = Context(data_dir)
    runs = [scored_run(tmp_path, data_dir, s) for s in (1, 2)]
    rows = new_items.analyse(ctx, runs)
    for split in ("A. Click trước giờ của lượt", "C. Theo tập train"):
        assert abs(sum(r["share_clicks"] for (s, _), r in rows.items() if s == split) - 1.0) < 1e-9
    aucs = [r["auc"] for r in rows.values() if r["auc"] is not None]
    assert aucs and all(0 <= a <= 100 for a in aucs)
    text = new_items.render(rows, runs)
    assert "chưa từng hiển thị" in text and "đã hiển thị, chưa ai click" in text
