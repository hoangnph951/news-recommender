"""Toàn bộ thực nghiệm của đồ án và trình chạy tuần tự.

Quy trình (mỗi bước một lệnh, chạy lại nhiều lần là an toàn: run đã xong được bỏ qua,
run đang dở được chạy tiếp):

  1. Chọn cấu hình trên MIND-small (rẻ hơn khoảng 10 lần):
       python -m newsrec.experiments small_plm   && python -m newsrec.experiments select small_plm
       python -m newsrec.experiments small_user  && python -m newsrec.experiments select small_user
       python -m newsrec.experiments small_train && python -m newsrec.experiments select small_train
     Mỗi lần `select` lấy cấu hình có AUC dev cao nhất của nhóm và ghi vào configs/selected.yaml.
  2. Ablation trên MIND-small với cấu hình đã chọn:  python -m newsrec.experiments small_ablation
  3. Kết quả chính trên MIND-large, 3 seed:          python -m newsrec.experiments main --seeds 42 43 44
  4. Ensemble nhiều loại mô hình:                     python -m newsrec.analysis ensemble ...
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import yaml

from newsrec.config import load_config
from newsrec.train import train

SMALL = "data.dir=data/processed/mind_small"
SELECTED = "configs/selected.yaml"  # tạo ra bởi lệnh select; chưa có thì dùng configs/full.yaml
PLMS = ["BAAI/bge-base-en-v1.5", "bert-base-uncased", "roberta-base"]
V3 = "configs/v3.yaml"  # cấu hình cuối, bản đầy đủ nhất (lý do ghi trong file)

# nhóm -> (thư mục run, [(tên, config, ghi đè, mô tả)])
EXPERIMENTS = {
    "small_plm": ("runs_small", [
        (f"plm_{name.split('/')[-1]}", SELECTED, [SMALL, f"model.plm.name={name}"], f"PLM {name}") for name in PLMS
    ]),
    "small_user": ("runs_small", [
        ("user_miner", SELECTED, [SMALL, "model.user_encoder=miner"], "User encoder MINER (đa sở thích)"),
        ("user_attn", SELECTED, [SMALL, "model.user_encoder=attn"], "User encoder self-attention (NRMS)"),
        ("user_cand", SELECTED, [SMALL, "model.user_encoder=cand"], "User encoder candidate-aware"),
        ("user_mean", SELECTED, [SMALL, "model.user_encoder=mean"], "User encoder trung bình"),
    ]),
    "small_train": ("runs_small", [
        ("train_sampled_top2", SELECTED, [SMALL, "train.loss=sampled", "model.plm.finetune_layers=2"], "Loss 1+4, fine-tune 2 tầng"),
        ("train_sampled_top4", SELECTED, [SMALL, "train.loss=sampled", "model.plm.finetune_layers=4"], "Loss 1+4, fine-tune 4 tầng"),
        ("train_listwise_top2", SELECTED, [SMALL, "train.loss=listwise", "train.batch_size=16", "model.plm.finetune_layers=2"],
         "Loss listwise, fine-tune 2 tầng"),
    ]),
    "small_ablation": ("runs_small", [
        ("abl_reference", SELECTED, [SMALL], "Đầy đủ (cấu hình đã chọn)"),
        ("abl_nrms_glove", "configs/nrms_glove.yaml", [SMALL], "NRMS (GloVe, tái lập)"),
        ("abl_no_views", SELECTED, [SMALL, "model.views=[text]"], "Bỏ chuyên mục và entity"),
        ("abl_no_entity", SELECTED, [SMALL, "model.views=[text,category,subcategory]"], "Bỏ entity, giữ chuyên mục"),
        ("abl_title_only", SELECTED, [SMALL, "model.plm.fields=title", "model.plm.max_len=32"], "Chỉ dùng tiêu đề"),
        ("abl_no_pop", SELECTED, [SMALL, "model.popularity=false"], "Bỏ popularity"),
        ("abl_no_recency", SELECTED, [SMALL, "model.user.recency=none"], "Bỏ embedding vị trí (sở thích ngắn hạn)"),
        ("abl_no_cf", SELECTED, [SMALL, "model.cf=false"], "Bỏ lọc cộng tác (đồ thị đồng-click)"),
        ("abl_no_recent_sim", SELECTED, [SMALL, "model.recent_sim=0"], "Bỏ độ giống với các tin vừa đọc"),
        ("abl_no_cl", SELECTED, [SMALL, "train.contrastive.weight=0"], "Bỏ học tương phản"),
        ("abl_frozen_plm", SELECTED, [SMALL, "model.plm.freeze=true"], "PLM đóng băng"),
        ("abl_plm_only", SELECTED, [SMALL, "model.views=[text]", "model.user_encoder=attn", "model.popularity=false",
                                    "model.cf=false", "train.contrastive.weight=0", "model.user.recency=none",
                                    "model.recent_sim=0"],
         "Chỉ thay GloVe bằng PLM"),
    ]),
    "main": ("runs", [
        ("nrms_glove", "configs/nrms_glove.yaml", [], "NRMS (GloVe, tái lập)"),
        ("full", SELECTED, [], "Đề xuất đầy đủ"),
    ]),
    "ensemble_members": ("runs", [  # thành viên khác loại cho ensemble (1 seed là đủ)
        ("full_attn", SELECTED, ["model.user_encoder=attn"], "Đề xuất, user encoder self-attention"),
        ("full_roberta", SELECTED, ["model.plm.name=roberta-base"], "Đề xuất, PLM roberta-base"),
    ]),
    # ---- Bản cuối v3 (notebooks/kaggle_v3.ipynb): fine-tune mọi tầng PLM, mỗi run kèm điểm tập test.
    # Các run được gộp thành ensemble (trọng số chọn trên phần chọn của dev). Gộp mô hình khác PLM (bge, E5)
    # tăng nhiều hơn gộp nhiều seed của cùng một mô hình; thêm seed tăng thêm một chút.
    "v3": ("runs", [
        ("v3_bge", V3, [], "Đề xuất v3: bge-base fine-tune mọi tầng"),
        ("v3_e5", V3, ["model.plm.name=intfloat/e5-base-v2"], "Đề xuất v3: E5-base-v2 fine-tune mọi tầng"),
    ]),
}


def resolve(config):
    if config == SELECTED and not Path(SELECTED).exists():
        return "configs/full.yaml"
    return config


def select_auc(path):
    """AUC dùng để chọn: phần "chọn" của dev nếu run có (giao thức v2), không thì AUC tổng thể."""
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    return (m.get("select") or m["overall"])["AUC"]


def run_group(group, seeds, extra_sets, device, only=None, runs_dir=None):
    default_dir, items = EXPERIMENTS[group]
    for name, config, sets, desc in items:
        if only and name not in only:
            continue
        for seed in seeds:
            run = Path(runs_dir or default_dir) / f"{name}_seed{seed}"
            if (run / "metrics.json").exists() and not (run / "INCOMPLETE").exists():
                print(f"[bỏ qua] {run} đã xong")
                continue
            cfg = load_config(resolve(config), [*sets, f"train.seed={seed}", *extra_sets])
            cfg["name"], cfg["method"] = name, desc
            cfg["experiment"] = {"group": group, "sets": sets}
            print(f"\n===== {run} : {desc} =====")
            if train(cfg, run, device, resume=True) is None:
                print("Dừng do hết thời gian của phiên. Chạy lại lệnh này để tiếp tục.")
                return False
    return True


def select(group, runs_dir=None):
    """Chọn cấu hình có AUC dev trung bình (qua các seed) cao nhất trong nhóm, ghi vào configs/selected.yaml."""
    default_dir, items = EXPERIMENTS[group]
    scores = defaultdict(list)
    for name, _, sets, _ in items:
        for path in Path(runs_dir or default_dir).glob(f"{name}_seed*/metrics.json"):
            scores[name].append(select_auc(path))
    if not scores:
        raise SystemExit(f"Chưa có run nào của nhóm {group}")
    for name in sorted(scores, key=lambda n: -np.mean(scores[n])):
        print(f"  {name:<24} AUC {100 * np.mean(scores[name]):.2f}  ({len(scores[name])} seed)")
    best = max(scores, key=lambda n: np.mean(scores[n]))
    best_sets = [s for n, _, sets, _ in items if n == best for s in sets if s != SMALL]

    current = yaml.safe_load(Path(SELECTED).read_text(encoding="utf-8")) if Path(SELECTED).exists() else {}
    overrides = [o for o in current.get("overrides", []) if o.split("=")[0] not in {s.split("=")[0] for s in best_sets}]
    selected = {"base": "full.yaml", "overrides": overrides + best_sets,
                "selected_from": {**current.get("selected_from", {}), group: best}}
    Path(SELECTED).write_text("# Tạo tự động bởi `python -m newsrec.experiments select <nhóm>`\n"
                              + yaml.safe_dump(selected, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Chọn {best} -> {SELECTED}: {selected['overrides']}")
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("group", nargs="?", help="tên nhóm thực nghiệm, hoặc 'select'")
    parser.add_argument("select_group", nargs="?", help="với 'select': nhóm cần chọn cấu hình")
    parser.add_argument("--seeds", nargs="*", type=int, default=[42])
    parser.add_argument("--only", nargs="*", help="chỉ chạy các thực nghiệm có tên này")
    parser.add_argument("--set", nargs="*", default=[], help="ghi đè thêm cho mọi thực nghiệm")
    parser.add_argument("--runs-dir", help="mặc định: runs_small cho nhóm small_*, runs cho nhóm còn lại")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    if args.group == "select":
        select(args.select_group, args.runs_dir)
    elif args.group in EXPERIMENTS:
        run_group(args.group, args.seeds, args.set, args.device, args.only, args.runs_dir)
    else:
        for group, (runs_dir, items) in EXPERIMENTS.items():
            print(f"{group}  (-> {runs_dir}/)")
            for name, config, sets, desc in items:
                print(f"  {name:<22} {desc:<40} {config} {' '.join(s for s in sets if s != SMALL)}")


if __name__ == "__main__":
    main()
