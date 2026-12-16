"""Huấn luyện một cấu hình mô hình, đánh giá trên dev và lưu kết quả vào thư mục run.

Chạy:
    python -m newsrec.train --config configs/full.yaml
    python -m newsrec.train --config configs/full.yaml --set train.seed=2 --name full_seed2
    python -m newsrec.train --config configs/full.yaml --resume      # chạy tiếp sau khi bị ngắt

Mỗi phiên Kaggle/Colab có giới hạn thời gian: khi chạm train.time_limit_hours, script lưu last.pt rồi
dừng. Chạy lại cùng lệnh với --resume để huấn luyện tiếp từ đúng vị trí đó. Nếu train xong mà thời gian còn lại
không đủ cho đánh giá cuối (train.final_eval_hours), việc đánh giá được để sang lần chạy sau.
Trong lúc train, progress.json ghi số bước đã chạy và tốc độ để ước lượng thời gian còn lại.
"""
import argparse
import json
import random
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from newsrec.config import load_config, save_config
from newsrec.data import MindData, ResumableSampler, TrainDataset, collate, concat_behaviors
from newsrec.evaluate import (SELECT_FRAC, dev_report, metrics_report, news_vectors, predict_test, print_report, save_run,
                              score_impressions, split_dev)
from newsrec.losses import contrastive_loss, ranking_loss
from newsrec.metrics import format_metrics
from newsrec.model import build_model


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(model, cfg):
    plm, rest = [], []
    for name, p in model.named_parameters():
        if p.requires_grad:
            (plm if ".text.layers." in name else rest).append(p)
    groups = [{"params": rest, "lr": cfg["lr"]}]
    if plm:
        groups.append({"params": plm, "lr": cfg["plm_lr"]})
    return torch.optim.AdamW(groups, weight_decay=cfg.get("weight_decay", 0.0))


def evaluate_split(model, data, cfg, split, impressions, device):
    beh = data.split(split)
    vecs = news_vectors(model, data.info["num_news"], cfg["eval"].get("news_batch_size", 1024), device)
    scores = score_impressions(model, beh, vecs, impressions, cfg["model"]["max_history"], cfg["eval"]["batch_size"])
    return scores, vecs


def train(cfg, out_dir, device="cpu", resume=False):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    t_cfg = cfg["train"]
    seed_everything(t_cfg["seed"])
    data = MindData(cfg["data"]["dir"])
    dev = data.split("dev")
    # include_dev: bản cuối train trên train + dev (mọi dữ liệu có nhãn trước tuần test). Khi đó dev không còn dùng
    # để chọn checkpoint (mô hình đã thấy nó): giữ checkpoint cuối, độ đo trên dev chỉ để tham khảo (in-sample).
    include_dev = bool(t_cfg.get("include_dev"))
    select_frac = cfg["eval"].get("select_frac", SELECT_FRAC)
    dev_select, _ = split_dev(dev, select_frac)
    beh = concat_behaviors(data.split("train"), dev) if include_dev else data.split("train")
    in_sample = include_dev  # không chọn checkpoint trên dữ liệu đã train
    dataset = TrainDataset(beh, cfg["model"]["max_history"], t_cfg["loss"], t_cfg["npratio"],
                           t_cfg["max_candidates"], t_cfg.get("max_train_samples"), t_cfg["seed"])
    # Chọn checkpoint chỉ trên phần "chọn" của dev (nửa đầu theo thời gian); phần báo cáo không được nhìn thấy
    rng = np.random.default_rng(0)  # tập con cố định để chọn checkpoint trong lúc huấn luyện
    n_sub = t_cfg.get("eval_subset") or len(dev_select)
    dev_subset = np.sort(rng.choice(dev_select, min(n_sub, len(dev_select)), replace=False))

    model = build_model(cfg, data).to(device)
    optimizer = make_optimizer(model, t_cfg)
    steps_per_epoch = -(-len(dataset) // t_cfg["batch_size"])
    total_steps = steps_per_epoch * t_cfg["epochs"]
    warmup = int(total_steps * t_cfg.get("warmup_ratio", 0.0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: min((s + 1) / max(warmup, 1), max(0.0, (total_steps - s) / max(total_steps - warmup, 1))))
    use_amp = t_cfg.get("amp", True) and str(device).startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "best_auc": -1.0, "history": []}
    if resume and (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        scaler.load_state_dict(ckpt["scaler"])
        state = ckpt["state"]
        random.setstate(ckpt["py_rng"])
        torch.set_rng_state(ckpt["torch_rng"])
        print(f"Tiếp tục từ epoch {state['epoch'] + 1}, bước {state['step_in_epoch']}")

    def atomic_save(obj, path):
        # ghi ra file tạm rồi đổi tên: phiên bị ngắt (hoặc đang đồng bộ lên kho lưu trữ) giữa lúc ghi thì file cũ
        # vẫn còn nguyên
        tmp = path.with_name(path.name + ".tmp")
        torch.save(obj, tmp)
        tmp.replace(path)

    def write_progress():
        info = {"global_step": state["global_step"], "total_steps": total_steps, "epoch": state["epoch"],
                "sec_per_step": round(state.get("session_seconds", 0.0) / max(state.get("session_steps", 0), 1), 4),
                "best_auc": state["best_auc"], "updated": time.strftime("%Y-%m-%d %H:%M:%S")}
        info["eta_hours"] = round((total_steps - state["global_step"]) * info["sec_per_step"] / 3600, 2)
        (out / "progress.json").write_text(json.dumps(info, indent=1), encoding="utf-8")

    def save_last():
        atomic_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                     "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(), "state": state,
                     "py_rng": random.getstate(), "torch_rng": torch.get_rng_state()}, out / "last.pt")
        write_progress()

    def validate():
        if in_sample:  # dev nằm trong dữ liệu train: không chọn checkpoint trên nó, giữ bản mới nhất
            atomic_save({"model": model.state_dict()}, out / "best.pt")
            return
        scores, _ = evaluate_split(model, data, cfg, "dev", dev_subset, device)
        report = metrics_report(dev, scores, dev_subset)
        state["history"].append({"step": state["global_step"], **report["overall"]})
        print(f"[bước {state['global_step']}] dev-subset: {format_metrics(report['overall'])}")
        if report["overall"]["AUC"] > state["best_auc"]:
            state["best_auc"] = report["overall"]["AUC"]
            atomic_save({"model": model.state_dict()}, out / "best.pt")
            print("  -> lưu best.pt")
        model.train()

    cl = t_cfg.get("contrastive") or {}
    started, limit = time.time(), t_cfg.get("time_limit_hours") or float("inf")
    eval_every = t_cfg.get("eval_every") or 0
    save_every = t_cfg.get("save_every") or 0  # lưu last.pt mỗi N bước, phòng phiên bị ngắt đột ngột (Colab)
    save_minutes = t_cfg.get("save_every_minutes") or 0  # hoặc mỗi N phút (không phụ thuộc tốc độ GPU)
    last_saved = time.time()
    state["session_seconds"], state["session_steps"] = 0.0, 0  # tốc độ đo trong phiên này
    history_cache = model.history_cache()  # cache vector lịch sử (fine-tune mọi tầng PLM nhanh hơn nhiều lần)
    if history_cache is not None and state["epoch"] < t_cfg["epochs"]:
        history_cache.refresh_cache()
    num_workers = t_cfg.get("num_workers", 0)
    while state["epoch"] < t_cfg["epochs"]:
        sampler = ResumableSampler(len(dataset), t_cfg["seed"], state["epoch"], state["step_in_epoch"] * t_cfg["batch_size"])
        loader = DataLoader(dataset, batch_size=t_cfg["batch_size"], sampler=sampler, collate_fn=collate,
                            num_workers=num_workers, pin_memory=use_amp, persistent_workers=False)
        model.train()
        bar = tqdm(loader, desc=f"epoch {state['epoch'] + 1}/{t_cfg['epochs']}", initial=state["step_in_epoch"],
                   total=steps_per_epoch, mininterval=10)
        running = None
        tick = time.time()  # đo thời gian train thuần (gồm nạp batch, không gồm đánh giá và lưu checkpoint)
        for batch in bar:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            try:
                with torch.autocast("cuda", enabled=use_amp):
                    out_ = model(batch)
                    loss = ranking_loss(out_["scores"], batch["target"], batch["cand_mask"])
                    if cl.get("weight", 0) > 0:
                        loss = loss + cl["weight"] * contrastive_loss(model.user_encoder, out_["hist_vecs"], batch["history"],
                                                                      cl.get("augment", ["mask", "crop", "reorder"]),
                                                                      cl.get("temperature", 0.2))
                    if "reg" in out_:  # MINER: giữ các vector sở thích khác nhau
                        loss = loss + cfg["model"]["user"].get("reg_weight", 0.1) * out_["reg"]
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                oom = False
            except torch.cuda.OutOfMemoryError:
                oom = True  # xử lý ngoài khối except để bộ nhớ của batch lỗi được giải phóng hẳn
            if oom:
                # Hiếm khi một batch có quá nhiều tin khác nhau (lịch sử dài) làm tràn VRAM: bỏ qua batch đó thay vì
                # dừng cả run. Số batch bị bỏ được ghi lại; nếu nhiều thì giảm train.batch_size.
                out_ = loss = None
                optimizer.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                state["oom_skipped"] = state.get("oom_skipped", 0) + 1
                print(f"[bước {state['global_step']}] hết VRAM, bỏ qua batch (tổng {state['oom_skipped']})")
                if state["oom_skipped"] > max(50, 0.01 * total_steps):
                    raise RuntimeError("Quá nhiều batch tràn VRAM: giảm train.batch_size hoặc model.plm.max_len")
                state["step_in_epoch"] += 1
                state["global_step"] += 1
                scheduler.step()
                tick = time.time()
                continue
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), t_cfg.get("grad_clip", 1.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            state["step_in_epoch"] += 1
            state["global_step"] += 1
            running = loss.item() if running is None else 0.98 * running + 0.02 * loss.item()
            bar.set_postfix(loss=f"{running:.4f}", refresh=False)
            state["train_seconds"] = state.get("train_seconds", 0.0) + time.time() - tick
            state["session_seconds"] += time.time() - tick
            state["session_steps"] += 1
            if history_cache is not None and state["global_step"] % history_cache.refresh_every == 0:
                history_cache.refresh_cache()
            if state["session_steps"] % 200 == 0:
                write_progress()
            if eval_every and state["global_step"] % eval_every == 0 and not in_sample:
                validate()
            due = save_minutes and time.time() - last_saved > save_minutes * 60
            if due or (save_every and state["global_step"] % save_every == 0):
                save_last()
                last_saved = time.time()
            if (time.time() - started) / 3600 > limit:
                save_last()
                (out / "INCOMPLETE").write_text("chạy lại với --resume", encoding="utf-8")
                print(f"Hết thời gian cho phép, đã lưu {out / 'last.pt'}. Chạy lại với --resume.")
                return None
            tick = time.time()
        state["epoch"] += 1
        state["step_in_epoch"] = 0
        validate()
        save_last()

    # ---- đánh giá đầy đủ với checkpoint tốt nhất (dev và test); không đủ thời gian thì để lần chạy sau
    if (time.time() - started) / 3600 + t_cfg.get("final_eval_hours", 0) > limit:
        (out / "INCOMPLETE").write_text("đã train xong, còn đánh giá cuối: chạy lại với --resume", encoding="utf-8")
        print("Đã train xong nhưng không đủ thời gian cho đánh giá cuối. Chạy lại với --resume để đánh giá.")
        return None
    eval_started = time.time()
    model.load_state_dict(torch.load(out / "best.pt", map_location=device)["model"])
    vecs = news_vectors(model, data.info["num_news"], cfg["eval"].get("news_batch_size", 1024), device)
    scores, eta = score_impressions(model, dev, vecs, np.arange(len(dev)), cfg["model"]["max_history"],
                                    cfg["eval"]["batch_size"], return_eta=True)
    report = dev_report(dev, scores, select_frac)
    print_report("dev (phần báo cáo)", report)
    extra = {"seed": t_cfg["seed"], "train_history": state["history"], "oom_skipped": state.get("oom_skipped", 0),
             "params": sum(p.numel() for p in model.parameters() if p.requires_grad),
             # thời gian để ước lượng chi phí: giây cho mỗi bước train (cộng dồn qua các phiên)
             "timing": {"steps": state["global_step"], "train_seconds": round(state.get("train_seconds", 0.0), 1),
                        "sec_per_step": round(state.get("train_seconds", 0.0) / max(state["global_step"], 1), 4)}}
    if include_dev:  # độ đo dev của run này là in-sample: không đưa vào bảng kết quả hay bước chọn mô hình
        extra["dev_in_sample"] = True

    if model.recent_sim is not None:  # dấu của hệ số cho biết tin giống tin vừa đọc được cộng hay trừ điểm
        extra["recent_sim_weight"] = round(model.recent_sim.weight.item(), 4)
    save_run(out, cfg["name"], cfg.get("method", cfg["name"]), report, scores, extra)
    np.save(out / "news_vecs.npy", vecs.cpu().numpy().astype(np.float16))  # demo web dùng trực tiếp
    if eta is not None:
        np.save(out / "dev_eta.npy", eta)  # cổng η theo từng impression: phân tích ai dựa vào độ phổ biến
    if data.has_split("test") and cfg["eval"].get("predict_test", False):
        predict_test(model, data, vecs, cfg, out)
    timing = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    timing["timing"]["final_eval_seconds"] = round(time.time() - eval_started, 1)  # đánh giá dev đầy đủ (+ test)
    (out / "metrics.json").write_text(json.dumps(timing, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "INCOMPLETE").unlink(missing_ok=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--set", nargs="*", default=[], help="ghi đè config, ví dụ model.popularity=false")
    parser.add_argument("--name", help="tên run (mặc định: <name trong config>_seed<seed>)")
    parser.add_argument("--runs-dir", default="runs")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set)
    run_name = args.name or f"{cfg['name']}_seed{cfg['train']['seed']}"
    cfg["name"] = re.sub(r"_seed\d+$", "", run_name)  # các seed của cùng cấu hình được gộp trong bảng kết quả
    report = train(cfg, Path(args.runs_dir) / run_name, args.device, args.resume)
    if report:
        print(json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
