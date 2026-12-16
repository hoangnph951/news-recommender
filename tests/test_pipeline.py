import json

import numpy as np
import pytest
import torch

from newsrec.analysis import bootstrap, ensemble, fast_auc, results_table
from newsrec.baselines import BASELINES
from newsrec.config import load_config, save_config
from newsrec.data import TrainDataset, collate
from newsrec.evaluate import dev_report, metrics_report, save_run, split_dev
from newsrec.metrics import per_impression
from newsrec.losses import augment, contrastive_loss, ranking_loss
from newsrec.model import Popularity, build_model
from newsrec.train import train


def test_preprocess(data):
    info = data.info
    assert info["num_news"] == 31 and set(info["splits"]) == {"train", "dev", "test"}
    assert data.news["title"].shape == (31, 8) and (data.news["title"][0] == 0).all()
    assert (data.news["entities"][1:, 0] > 0).all()  # mỗi tin có 1 entity
    train = data.split("train")
    assert len(train) == 240 and train.cand_ptr[-1] == len(train.cand) == 240 * 5
    assert (np.bincount(train.impression_of_candidate[train.label == 1]) == 1).all()
    assert data.split("test").label.min() == -1 and not data.split("test").has_labels
    clicks, shows = data.popularity
    assert clicks.sum() == 240 + 60 and shows.sum() == (240 + 60 + 30) * 5  # test chỉ góp số lần hiển thị
    assert train.time.min() == 0 and data.split("dev").time.min() == 24


def test_datasets(data):
    beh = data.split("train")
    sampled = TrainDataset(beh, max_history=6, loss="sampled", npratio=4)
    assert len(sampled) == 240
    item = sampled[0]
    assert item["target"][0] == 1 and len(item["candidates"]) == 5
    assert beh.label[sampled.samples[0]] == 1
    listwise = TrainDataset(beh, max_history=6, loss="listwise", max_candidates=3)
    item = listwise[0]
    assert len(item["candidates"]) == 3 and item["target"].sum() == pytest.approx(1)
    batch = collate([listwise[i] for i in range(4)])
    assert batch["candidates"].shape == (4, 3) and batch["cand_mask"].all()


def test_popularity_has_no_future_leakage(data):
    clicks, shows = data.popularity
    pop = Popularity(clicks, shows)
    news = int(np.argmax(clicks.sum(1)))
    hour = int(np.nonzero(clicks[news])[0][-1])  # giờ cuối cùng tin này có click
    ids, t = torch.tensor([[news]]), torch.tensor([hour])
    feats = pop.features(ids, t)[0, 0]
    expected = clicks[news, max(hour - 24, 0) : hour].sum()  # cửa sổ 24h, không gồm giờ hiện tại
    assert torch.expm1(feats[6]).round().item() == expected


def test_augment_keeps_valid_history():
    vecs = torch.randn(3, 6, 4)
    ids = torch.tensor([[0, 0, 1, 2, 3, 4], [0, 0, 0, 0, 0, 5], [6, 7, 8, 9, 10, 11]])
    for kind, ratio in [("mask", 0.5), ("crop", 0.5), ("reorder", 0.5)]:
        v, new_ids = augment(vecs, ids, kind, ratio)
        assert ((new_ids != 0) <= (ids != 0)).all()  # không tạo ra tin từ vị trí padding
        assert (new_ids != 0).sum(1).min() >= 1
        if kind == "reorder":
            assert sorted(new_ids[2].tolist()) == sorted(ids[2].tolist())


@pytest.mark.parametrize("sets", [
    [],
    ["model.user_encoder=attn"],
    ["model.user_encoder=cand"],
    ["model.plm.cache_device=mmap"],
    ["model.user.recency=none"],
    ["model.cf=false"],
    ["model.recent_sim=0"],
    ["model.popularity_source=shows"],
    ["model.max_history=100", "model.plm.max_len=32"],
    ["model.plm.grad_checkpoint=true", "model.plm.finetune_layers=2"],
    ["model.plm.finetune_layers=all", "model.plm.grad_checkpoint=true"],
    ["model.user_encoder=mean", "model.popularity=false"],
    ["train.loss=listwise"],
    ["model.text_encoder=glove", "model.views=[text]"],
    ["model.plm.finetune_layers=0", "model.plm.fields=title"],
])
def test_variants_forward_backward(cfg, data, sets, tmp_path):
    save_config(cfg, tmp_path / "c.yaml")
    cfg = load_config(tmp_path / "c.yaml", sets)
    model = build_model(cfg, data)
    ds = TrainDataset(data.split("train"), cfg["model"]["max_history"], cfg["train"]["loss"], 4, 10)
    batch = collate([ds[i] for i in range(8)])
    out = model(batch)
    loss = ranking_loss(out["scores"], batch["target"], batch["cand_mask"])
    loss = loss + 0.1 * contrastive_loss(model.user_encoder, out["hist_vecs"], batch["history"], ["mask", "crop", "reorder"], 0.2)
    loss.backward()
    assert torch.isfinite(loss)
    grads = {n: p.grad for n, p in model.named_parameters() if p.requires_grad}
    assert all(g is not None for n, g in grads.items() if n.startswith("news_encoder.text.")), "text encoder không nhận gradient"


def test_train_full_model_and_resume(cfg, data, tmp_path):
    run = tmp_path / "full"
    cfg["train"]["time_limit_hours"] = 1e-9  # dừng ngay sau bước đầu tiên
    assert train(cfg, run) is None and (run / "INCOMPLETE").exists()
    cfg["train"]["time_limit_hours"] = None
    report = train(cfg, run, resume=True)
    assert report["overall"]["AUC"] > 0.8, report
    assert not (run / "INCOMPLETE").exists()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    # độ đo báo cáo chỉ tính trên nửa sau (theo thời gian) của dev; dev_scores vẫn phủ toàn bộ dev
    assert metrics["num_impressions"] == 30 and set(metrics) >= {"overall", "overlap", "unseen", "select", "dev_full"}
    assert np.load(run / "dev_scores.npy").shape == (60 * 5,)
    assert np.load(run / "news_vecs.npy").shape == (31, 32)
    timing = metrics["timing"]  # dùng để ước lượng CU: cộng dồn qua lần bị ngắt và lần chạy tiếp
    assert timing["steps"] > 1 and timing["train_seconds"] > 0 and timing["sec_per_step"] > 0
    assert timing["final_eval_seconds"] >= 0


def test_glove_baseline_trains(cfg, data, tmp_path):
    cfg["model"].update(text_encoder="glove", views=["text"], popularity=False)
    cfg["train"]["contrastive"]["weight"] = 0
    assert train(cfg, tmp_path / "glove")["overall"]["AUC"] > 0.8


def test_baselines_and_analysis(data, data_dir, tmp_path):
    dev = data.split("dev")
    for name, (method, fn) in BASELINES.items():
        scores = fn(data, dev)
        assert scores.shape == dev.cand.shape
        save_run(tmp_path / name, name, method, metrics_report(dev, scores), scores)
    # mỗi user giả lập chỉ thích một chủ đề nên TF-IDF phải gần như hoàn hảo
    assert json.loads((tmp_path / "tfidf" / "metrics.json").read_text(encoding="utf-8"))["overall"]["AUC"] > 0.9
    ens = ensemble([tmp_path / "tfidf", tmp_path / "recent_pop"], data_dir, "ens", runs_dir=tmp_path)
    assert ens["overall"]["AUC"] > 0.5
    rows = results_table(tmp_path)
    assert {r["name"] for r in rows} == {"popularity", "recent_pop", "tfidf", "ens"}
    test = bootstrap(tmp_path / "tfidf", tmp_path / "popularity", data_dir, n=200)
    assert test["AUC"]["diff"] > 0 and test["AUC"]["p_value"] < 0.05


def test_every_experiment_config_builds(tiny_sets, data):
    from newsrec.experiments import EXPERIMENTS, resolve

    for _, items in EXPERIMENTS.values():
        for name, config, sets, _ in items:
            build_model(load_config(resolve(config), [*sets, *tiny_sets]), data)


def test_miner_interests_and_regularizer(cfg, data):
    model = build_model(cfg, data)
    assert model.user_encoder.kind == "miner"
    ds = TrainDataset(data.split("train"), cfg["model"]["max_history"])
    batch = collate([ds[i] for i in range(8)])
    out = model(batch)
    # lúc khởi tạo các vector sở thích gần như trùng nhau nên cosine ~1, có thể vượt 1 một chút do sai số làm tròn
    assert out["reg"].ndim == 0 and -1 - 1e-4 <= out["reg"].item() <= 1 + 1e-4
    hist = out["hist_vecs"]
    interests, weights = model.user_encoder.interests(hist, batch["history"] != 0)
    assert interests.shape == (8, cfg["model"]["user"]["interests"], cfg["model"]["news_dim"])
    assert torch.allclose(weights.sum(-1), torch.ones(8, interests.shape[1]), atol=1e-4)


def test_fast_auc_matches_reference(data):
    dev = data.split("dev")
    scores = np.random.default_rng(0).normal(size=len(dev.cand))
    reference = np.nanmean(per_impression(dev.label, scores, dev.cand_ptr)[:, 0])
    assert fast_auc(dev.label, scores, dev.impression_of_candidate, len(dev)) == pytest.approx(reference)


def test_tuned_ensemble(data, data_dir, tmp_path):
    dev = data.split("dev")
    for name, (method, fn) in BASELINES.items():
        scores = fn(data, dev)
        save_run(tmp_path / name, name, method, metrics_report(dev, scores), scores)
    report = ensemble([tmp_path / n for n in BASELINES], data_dir, "ens", tune=True, runs_dir=tmp_path)
    metrics = json.loads((tmp_path / "ens" / "metrics.json").read_text(encoding="utf-8"))
    # trọng số chọn trên phần chọn của dev phải dồn về TF-IDF, baseline tốt nhất trên dữ liệu giả lập
    weights = dict(zip(BASELINES, metrics["weights"]))
    assert weights["tfidf"] == max(weights.values())
    assert report["overall"]["AUC"] > 0.9


def test_select_writes_best_configuration(tmp_path, monkeypatch, tiny_sets, data):
    import shutil
    from newsrec import experiments

    shutil.copytree("configs", tmp_path / "configs")
    monkeypatch.setattr(experiments, "SELECTED", str(tmp_path / "configs" / "selected.yaml"))
    for name, auc in [("plm_bge-base-en-v1.5", 0.70), ("plm_bert-base-uncased", 0.72), ("plm_roberta-base", 0.71)]:
        (tmp_path / "runs" / f"{name}_seed42").mkdir(parents=True)
        (tmp_path / "runs" / f"{name}_seed42" / "metrics.json").write_text(json.dumps({"overall": {"AUC": auc}}))
    assert experiments.select("small_plm", tmp_path / "runs") == "plm_bert-base-uncased"
    cfg = load_config(tmp_path / "configs" / "selected.yaml")
    assert cfg["model"]["plm"]["name"] == "bert-base-uncased"
    assert cfg["data"]["dir"] == "data/processed/mind_large"  # không mang data.dir của MIND-small sang


def test_position_embedding_marks_most_recent_click(cfg, data):
    """Với lịch sử pad trái, tin mới nhất luôn nhận embedding của vị trí cuối, bất kể độ dài lịch sử."""
    model = build_model(cfg, data)
    enc = model.user_encoder
    assert enc.recency == "position"
    H, D = cfg["model"]["max_history"], cfg["model"]["news_dim"]
    hist = torch.zeros(2, H, D)
    ids = torch.zeros(2, H, dtype=torch.long)
    ids[0, -2:] = torch.tensor([3, 4])     # user đọc 2 tin
    ids[1, -5:] = torch.tensor([1, 2, 5, 6, 7])  # user đọc 5 tin
    out = enc.add_position(hist, ids != 0)
    assert torch.allclose(out[0, -1], enc.position[-1]) and torch.allclose(out[1, -1], enc.position[-1])
    assert torch.all(out[0, :-2] == 0)  # vị trí padding không nhận embedding


def test_dev_split_is_by_time(data):
    dev = data.split("dev")
    select, report = split_dev(dev)
    assert len(select) + len(report) == len(dev) and not set(select) & set(report)
    assert dev.time[select].max() <= dev.time[report].min()  # phần chọn đứng trước phần báo cáo
    scores = np.random.default_rng(0).normal(size=len(dev.cand)).astype(np.float32)
    report_ = dev_report(dev, scores)
    assert report_["num_impressions"] == len(report)
    assert report_["dev_full"] == metrics_report(dev, scores)["overall"]


def test_full_finetune_runs_from_tokens_without_cache(cfg, data):
    from newsrec.plm_cache import cache_dir

    cfg["model"]["plm"].update(finetune_layers="all", grad_checkpoint=True)
    model = build_model(cfg, data)
    text = model.news_encoder.text
    assert text.cache is None and text.embeddings is not None
    assert not (cache_dir(data.dir, cfg["model"]["plm"]) / "meta.json").exists()  # không dựng cache PLM
    assert not any(p.requires_grad for p in text.embeddings.parameters())  # lớp embedding giữ cố định
    from newsrec.plm_cache import load_plm
    assert all(p.requires_grad for p in text.layers.parameters())
    assert len(text.layers) == load_plm(cfg["model"]["plm"]["name"]).config.num_hidden_layers  # mọi tầng
    assert not any(k.startswith("news_encoder.text.tok_") for k in model.state_dict())  # token không vào checkpoint
    vecs = model.news_encoder(torch.arange(5))
    assert vecs.shape == (5, cfg["model"]["news_dim"]) and torch.isfinite(vecs).all()


def test_deferred_final_eval_progress_and_oom_skip(cfg, data, tmp_path, monkeypatch):
    from newsrec.model import NewsRecModel

    run = tmp_path / "v3"
    cfg["train"].update(epochs=1, final_eval_hours=1e6, save_every_minutes=1e-9)
    cfg["eval"]["predict_test"] = True
    forward, calls = NewsRecModel.forward, {"n": 0}

    def flaky(self, batch):  # batch đầu tiên giả lập tràn VRAM
        calls["n"] += 1
        if calls["n"] == 1:
            raise torch.cuda.OutOfMemoryError("giả lập")
        return forward(self, batch)

    monkeypatch.setattr(NewsRecModel, "forward", flaky)
    assert train(cfg, run) is None  # train xong nhưng không đủ "thời gian" cho đánh giá cuối
    assert "đánh giá cuối" in (run / "INCOMPLETE").read_text(encoding="utf-8")
    progress = json.loads((run / "progress.json").read_text(encoding="utf-8"))
    assert progress["global_step"] == progress["total_steps"] > 1
    cfg["train"]["final_eval_hours"] = 0
    report = train(cfg, run, resume=True)  # lần sau chỉ còn đánh giá cuối
    assert report is not None and not (run / "INCOMPLETE").exists()
    metrics = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["oom_skipped"] == 1
    assert (run / "prediction.zip").exists() and (run / "test_scores.npy").exists()
    assert not list(run.glob("*.tmp"))


def test_history_cache_only_candidates_go_through_plm(cfg, data, tmp_path):
    cfg["model"]["plm"].update(finetune_layers="all", history_cache_refresh=3)
    model = build_model(cfg, data)
    text = model.history_cache()
    assert text is not None and text.vec_cache is None
    text.refresh_cache()
    assert text.vec_cache.shape == (data.info["num_news"], cfg["model"]["news_dim"])
    ds = TrainDataset(data.split("train"), cfg["model"]["max_history"], "sampled", 4, 10)
    batch = collate([ds[i] for i in range(8)])
    calls = []
    encode = text.encode
    text.encode = lambda ids: calls.append(ids.clone()) or encode(ids)
    model.train()
    out = model(batch)
    encoded = torch.cat(calls).unique()
    assert set(encoded.tolist()) == set(batch["candidates"].unique().tolist())  # chỉ ứng viên chạy qua PLM
    out["scores"].sum().backward()
    assert all(p.grad is not None for p in text.layers.parameters())
    calls.clear()
    model.eval()
    with torch.no_grad():
        model(batch)
    assert set(torch.cat(calls).unique().tolist()) >= set(batch["history"].unique().tolist()) - {0}  # eval: tính mới hết
    run = tmp_path / "cached"
    cfg["train"]["epochs"] = 1
    assert train(cfg, run)["overall"]["AUC"] > 0.6


def test_behavior_chunks_match_whole_file(raw_dirs, data):
    """Đọc behaviors theo khúc nhỏ (để vừa RAM với MIND-large) phải ra đúng các mảng đã lưu."""
    import pandas as pd
    from newsrec.preprocess import behavior_arrays

    meta = data.meta
    base = pd.Timestamp(data.info["base_time"])
    user_index = {u: i for i, u in enumerate(meta["users"]) if u}
    for split in ("train", "test"):
        arr = behavior_arrays(raw_dirs[split] / "behaviors.tsv", meta["news_index"], user_index, base, chunksize=7)
        saved = data.split(split)
        for k, v in arr.items():
            assert np.array_equal(v, getattr(saved, k)), (split, k)


def test_plm_path_uses_local_copy_when_offline(tmp_path, monkeypatch):
    from newsrec.plm_cache import plm_path

    (tmp_path / "BAAI--bge-base-en-v1.5").mkdir()
    monkeypatch.delenv("NEWSREC_PLM_DIR", raising=False)  # notebook Kaggle không Internet có đặt sẵn biến này
    assert plm_path("BAAI/bge-base-en-v1.5") == "BAAI/bge-base-en-v1.5"  # chưa đặt biến môi trường
    monkeypatch.setenv("NEWSREC_PLM_DIR", str(tmp_path))
    assert plm_path("BAAI/bge-base-en-v1.5") == str(tmp_path / "BAAI--bge-base-en-v1.5")
    assert plm_path("intfloat/e5-base-v2") == "intfloat/e5-base-v2"  # không có bản tải sẵn thì giữ tên
    assert plm_path(str(tmp_path / "BAAI--bge-base-en-v1.5")) == str(tmp_path / "BAAI--bge-base-en-v1.5")
