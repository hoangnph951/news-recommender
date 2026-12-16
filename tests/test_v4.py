"""Test các phần của v4: lịch sử có gradient, nhánh LLM đóng băng, train trên train + dev, tầng LightGBM."""
import json
import zipfile

import numpy as np
import pytest
import torch

from newsrec.analysis import results_table, standardize
from newsrec.data import MindData, TrainDataset, collate, concat_behaviors
from newsrec.evaluate import split_dev
from newsrec.model import EmbTextEncoder, build_model
from newsrec.train import train


def test_history_top_layers_give_history_path_gradient(cfg, data, tmp_path):
    cfg["model"]["plm"].update(finetune_layers="all", history_cache_refresh=3, history_top_layers=2)
    model = build_model(cfg, data)
    text = model.history_cache()
    assert text is not None and not text.ready
    text.refresh_cache()
    assert text.state_cache.shape[:2] == (data.info["num_news"], cfg["model"]["plm"]["max_len"])

    # ngay sau khi làm mới, chạy 2 tầng trên cùng từ cache phải ra đúng vector như chạy mọi tầng
    model.eval()
    ids = torch.arange(1, 9)
    with torch.no_grad():
        assert torch.allclose(text.encode_top(ids), text.encode(ids), atol=1e-4)

    ds = TrainDataset(data.split("train"), cfg["model"]["max_history"], "sampled", 4, 10)
    batch = collate([ds[i] for i in range(8)])
    full_calls = []
    encode = text.encode
    text.encode = lambda ids: full_calls.append(ids.clone()) or encode(ids)
    model.train()
    out = model(batch)
    assert set(torch.cat(full_calls).unique().tolist()) == set(batch["candidates"].unique().tolist())
    # loss chỉ từ tin CHỈ có trong lịch sử (tin vừa trong lịch sử vừa là ứng viên thì chạy mọi tầng):
    # gradient phải tới 2 tầng trên cùng và lớp gộp, không tới các tầng dưới
    only_hist = (batch["history"] != 0) & ~torch.isin(batch["history"], batch["candidates"])
    assert only_hist.any()
    out["hist_vecs"][only_hist].float().pow(2).sum().backward()
    top, low = text.layers[-2:], text.layers[:-2]
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in top.parameters() if p.requires_grad)
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in low.parameters())
    assert text.attn.proj.weight.grad.abs().sum() > 0
    text.encode = encode

    cfg["train"]["epochs"] = 1
    assert train(cfg, tmp_path / "top2")["overall"]["AUC"] > 0.6


def test_llm_embedding_branch(tiny_sets, data, tmp_path, monkeypatch):
    from newsrec import llm_embed
    from newsrec.config import load_config

    cfg = load_config("configs/v4_qwen.yaml", [*tiny_sets, "train.epochs=2"])
    model = build_model(cfg, data)
    text = model.news_encoder.text
    assert isinstance(text, EmbTextEncoder)
    vecs = text.vectors.float()
    assert vecs.shape[0] == data.info["num_news"] and torch.all(vecs[0] == 0)
    assert torch.allclose(vecs[1:].norm(dim=1), torch.ones(len(vecs) - 1), atol=1e-2)  # đã chuẩn hoá L2
    assert (vecs[1:] - vecs[1]).abs().max() > 0  # vector khác nhau giữa các tin (không phải một hằng số)
    # lần sau dùng lại file đã lưu, không tính lại
    monkeypatch.setattr(llm_embed, "compute", lambda *a, **k: pytest.fail("không được tính lại"))
    build_model(cfg, data)
    assert train(cfg, tmp_path / "qwen")["overall"]["AUC"] > 0.6


def test_train_on_train_plus_dev(cfg, data, tmp_path):
    merged = concat_behaviors(data.split("train"), data.split("dev"))
    tr, dv = data.split("train"), data.split("dev")
    assert len(merged) == len(tr) + len(dv) and merged.cand_ptr[-1] == len(merged.cand)
    last = len(merged) - 1
    assert np.array_equal(merged.candidates(last), dv.candidates(len(dv) - 1))
    assert np.array_equal(merged.history(last), dv.history(len(dv) - 1))
    n_train = len(TrainDataset(tr, 6, "sampled", 4, 10))
    n_both = len(TrainDataset(merged, 6, "sampled", 4, 10))
    assert n_both > n_train

    cfg["train"].update(epochs=1, include_dev=True, eval_every=2)
    run = tmp_path / "runs" / "full_x_seed42"
    train(cfg, run)
    m = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert m["dev_in_sample"] is True and m["train_history"] == []  # không chọn checkpoint trên dev
    assert (run / "best.pt").exists()
    assert all(r["name"] != m["name"] for r in results_table(tmp_path / "runs"))  # không vào bảng kết quả


# ----------------------------------------------------------------------------- tầng LightGBM
def brute_features(data, beh, imp):
    """Đặc trưng độ khớp lịch sử và hiển thị, tính lại bằng vòng lặp đơn giản để đối chiếu."""
    news = data.news
    hist = beh.history(imp)
    t = int(beh.time[imp])
    _, shows = data.popularity
    cands = beh.candidates(imp)
    shows_6h = [shows[c, max(t - 6, 0):t].sum() for c in cands]
    out = []
    for j, c in enumerate(cands):
        ents = [e for e in news["entities"][c] if e != 0]
        hist_ents = {e for h in hist for e in news["entities"][h] if e != 0}
        out.append({
            "cat_frac": sum(news["category"][h] == news["category"][c] for h in hist) / max(len(hist), 1),
            "sub_frac": sum(news["subcategory"][h] == news["subcategory"][c] for h in hist) / max(len(hist), 1),
            "ent_common": sum(e in hist_ents for e in ents),
            "in_history": float(c in set(hist.tolist())),
            # tỉ lệ ứng viên khác có số lần hiển thị 6 giờ qua nhỏ hơn hẳn
            "pct_shows_6h": sum(v < shows_6h[j] for v in shows_6h) / max(len(cands) - 1, 1),
            "never_shown": float(not shows[c, :t].any()),
        })
    return out


def test_rerank_features_match_brute_force_and_ignore_labels(data):
    from newsrec import rerank

    dev = data.split("dev")
    rng = np.random.default_rng(0)
    members = [rerank.zscore(rng.normal(size=len(dev.cand)).astype(np.float32), dev.cand_ptr)]
    feats = rerank.Features(data)
    names = feats.names(1)
    imps = np.arange(len(dev))
    X, y, lptr = feats.build(dev, members, imps)
    assert X.shape == (len(dev.cand), len(names)) and np.isfinite(X).all()
    assert np.array_equal(y, dev.label)
    for imp in range(0, len(dev), 7):
        for j, row in enumerate(brute_features(data, dev, imp)):
            for k, v in row.items():
                assert X[lptr[imp] + j, names.index(k)] == pytest.approx(v, abs=1e-5), (imp, j, k)

    # đặc trưng không phụ thuộc nhãn hay số click (tập test không có cả hai)
    clicks, shows = data.popularity
    other = MindData(data.dir)
    other.__dict__["popularity"] = (np.zeros_like(clicks), shows)
    other_dev = other.split("dev")
    other_dev.label = rng.permutation(other_dev.label)
    X2, _, _ = rerank.Features(other).build(other_dev, members, imps)
    assert np.array_equal(X, X2)


def test_zscore_and_rank_pct(data):
    from newsrec import rerank

    dev = data.split("dev")
    s = np.random.default_rng(1).normal(size=len(dev.cand)).astype(np.float32)
    assert np.allclose(rerank.zscore(s, dev.cand_ptr), standardize(s, dev.cand_ptr), atol=1e-4)
    pct = rerank.rank_pct(s, dev.cand_ptr)
    a, b = dev.cand_ptr[3], dev.cand_ptr[4]
    assert pct[a:b][np.argmax(s[a:b])] == 1 and pct[a:b][np.argmin(s[a:b])] == 0
    tied = rerank.rank_pct(np.array([5, 1, 5, 3, 0, 0], np.float32), np.array([0, 4, 6]))
    assert tied.tolist() == pytest.approx([2 / 3, 0, 2 / 3, 1 / 3, 0, 0])  # bằng nhau thì cùng thứ hạng


def test_rerank_end_to_end(data, data_dir, tmp_path, monkeypatch):
    from newsrec import rerank

    dev, test = data.split("dev"), data.split("test")
    rng = np.random.default_rng(0)
    good, noise = tmp_path / "good_seed1", tmp_path / "noise_seed1"
    for d in (good, noise):
        d.mkdir()
        np.save(d / "test_scores.npy", rng.normal(size=len(test.cand)).astype(np.float32))
    np.save(good / "dev_scores.npy", (dev.label + rng.normal(scale=0.8, size=len(dev.cand))).astype(np.float32))
    np.save(noise / "dev_scores.npy", rng.normal(size=len(dev.cand)).astype(np.float32))
    monkeypatch.setitem(rerank.PARAMS, "min_data_in_leaf", 5)  # dữ liệu giả lập rất nhỏ

    members = [rerank.parse_member(f"{good}"), rerank.parse_member(f"{noise}@{noise}")]
    meta = rerank.rerank(members, data_dir, "rank", runs_dir=tmp_path, test=True)
    assert meta["alpha"] in rerank.ALPHAS and meta["best_iteration"] >= 1
    assert {"overall", "overlap", "unseen", "select", "baseline"} <= set(meta)
    sel, rep = split_dev(dev)
    assert meta["num_impressions"] == len(rep)  # độ đo báo cáo chỉ trên nửa sau dev
    assert meta["overall"]["AUC"] > 0.7
    out = tmp_path / "rank"
    assert len(np.load(out / "test_scores.npy")) == len(test.cand)
    with zipfile.ZipFile(out / "prediction.zip") as z:
        lines = z.read("prediction.txt").decode().splitlines()
    assert len(lines) == len(test)
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert saved["members"][0]["test"] == [str(good)]  # không ghi @ thì test dùng chính run đó


def test_rerank_drop_feature_groups(data, data_dir, tmp_path, monkeypatch):
    from newsrec import rerank

    feats = rerank.Features(data, clicks=True)
    names = feats.names(2)
    groups = {rerank.group_of(n) for n in names}
    assert groups == {"member", *rerank.GROUPS}  # mọi đặc trưng thuộc đúng một nhóm đã biết
    assert "click" not in {rerank.group_of(n) for n in rerank.Features(data).names(2)}  # mặc định: không có click
    feats = rerank.Features(data)
    assert rerank.group_of("m1_pct") == "member_rank" and rerank.group_of("pct_shows_6h") == "pop"
    dev = data.split("dev")
    rng = np.random.default_rng(0)
    d = tmp_path / "m_seed1"
    d.mkdir()
    np.save(d / "dev_scores.npy", (dev.label + rng.normal(scale=0.8, size=len(dev.cand))).astype(np.float32))
    monkeypatch.setitem(rerank.PARAMS, "min_data_in_leaf", 5)
    meta = rerank.rerank([([str(d)], [str(d)])], data_dir, "rank_nopop", runs_dir=tmp_path, drop=["pop", "match"])
    assert meta["drop"] == ["pop", "match"] and "bỏ" in meta["method"]
    kept = set(meta["feature_gain"])
    assert not any(rerank.group_of(n) in ("pop", "match") for n in kept) and "z_mean" in kept
    with pytest.raises(ValueError):
        rerank.rerank([([str(d)], [str(d)])], data_dir, "x", runs_dir=tmp_path, drop=["khong_co"])


def test_ablation_table(data, data_dir, tmp_path):
    from newsrec.analysis import ablation_table
    from newsrec.evaluate import dev_report, save_run

    dev = data.split("dev")
    rng = np.random.default_rng(0)
    for name, quality in [("ref", 2.0), ("weak", 0.5)]:
        s = (dev.label * quality + rng.normal(size=len(dev.cand))).astype(np.float32)
        save_run(tmp_path / name, name, f"mô hình {name}", dev_report(dev, s), s)
    text = ablation_table(tmp_path / "ref", [tmp_path / "ref", tmp_path / "weak"], data_dir, n=200)
    lines = text.splitlines()
    assert "(đầy đủ)" in lines[2] and "mô hình weak" in lines[3]
    contribution = float(lines[3].split("|")[5])
    assert contribution > 0  # bỏ đi thì kém hơn: thành phần có ích


def test_click_features_only_use_past_hours(data, data_dir, tmp_path):
    """Chế độ hệ thống thực tế: đặc trưng click của một impression lúc giờ t chỉ được phụ thuộc click của các giờ
    TRƯỚC t. Đổi click của mọi giờ >= h thì đặc trưng của các impression trước giờ h không được đổi."""
    from newsrec import rerank

    dev = data.split("dev")
    members = [rerank.zscore(np.random.default_rng(0).normal(size=len(dev.cand)).astype(np.float32), dev.cand_ptr)]
    imps = np.arange(len(dev))
    X, _, lptr = rerank.Features(data, clicks=True).build(dev, members, imps)
    clicks, shows = data.popularity
    h = int(np.median(dev.time))
    future = clicks.copy()
    future[:, h:] = np.random.default_rng(1).integers(0, 50, future[:, h:].shape)
    other = MindData(data.dir)
    other.__dict__["popularity"] = (future, shows)
    X2, _, _ = rerank.Features(other, clicks=True).build(other.split("dev"), members, imps)
    before = np.repeat(dev.time[imps] <= h, np.diff(lptr))
    assert before.any() and (~before).any()
    assert np.array_equal(X[before], X2[before])        # quá khứ: không đổi
    assert not np.array_equal(X[~before], X2[~before])  # sau h: click mới được dùng (đặc trưng có tác dụng)

    d = tmp_path / "m"
    d.mkdir()
    np.save(d / "dev_scores.npy", np.random.default_rng(2).normal(size=len(dev.cand)).astype(np.float32))
    with pytest.raises(ValueError):  # tập test không có click
        rerank.rerank([([str(d)], [str(d)])], data_dir, "rt", runs_dir=tmp_path, test=True, clicks=True)


def test_aspects_report(data, data_dir, tmp_path):
    from newsrec import aspects
    from newsrec.evaluate import dev_report, save_run

    dev = data.split("dev")
    rng = np.random.default_rng(0)
    for name, quality in [("good_seed1", 2.0), ("good_seed2", 2.0), ("weak_seed1", 0.3)]:
        s = (dev.label * quality + rng.normal(size=len(dev.cand))).astype(np.float32)
        save_run(tmp_path / name, name, name, dev_report(dev, s), s, {"params": 10, "timing": {"train_seconds": 7200}})
    out = tmp_path / "aspects.md"
    res = aspects.report([("Tốt", [str(tmp_path / "good_seed1"), str(tmp_path / "good_seed2")]),
                          ("Yếu", [str(tmp_path / "weak_seed1")])], data_dir, out)
    text = out.read_text(encoding="utf-8")
    for section in ("nhóm người dùng", "tuổi của tin được click", "Ngoài độ chính xác", "Chi phí"):
        assert section in text, section
    good = res["Tốt"][0]["nhóm người dùng"]["tất cả"]["AUC"]
    weak = res["Yếu"][0]["nhóm người dùng"]["tất cả"]["AUC"]
    assert good > weak
    ctx = aspects.Context(data_dir)
    assert set(ctx.rep) <= set(range(len(dev))) and len(ctx.rows) == ctx.lptr[-1]
    top = aspects.top_k(ctx, ctx.scores(tmp_path / "good_seed1"), k=2)
    s = ctx.scores(tmp_path / "good_seed1")
    for r in top[:5]:  # 2 tin đầu đúng là 2 tin điểm cao nhất của lượt đó
        i = ctx.local[r[0]]
        a, b = ctx.lptr[i], ctx.lptr[i + 1]
        assert set(r.tolist()) == set((a + np.argsort(-s[a:b])[:2]).tolist())
    assert "± " in text  # 2 seed: có độ lệch
