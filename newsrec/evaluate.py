"""Chấm điểm toàn bộ ứng viên của mọi impression và tính độ đo.

Mọi lần chạy (baseline hay mô hình) đều ghi ra cùng một định dạng trong thư mục run:
  metrics.json     độ đo trên tập dev: tổng thể, user đã có trong train (overlap), user mới (unseen)
  dev_scores.npy   điểm của từng ứng viên, thẳng hàng với mảng cand của behaviors_dev
nhờ đó các bước ensemble, kiểm định thống kê và bảng kết quả dùng chung cho mọi phương pháp.

Chạy lại đánh giá cho một run đã huấn luyện:
    python -m newsrec.evaluate --run runs/full_seed42
"""
import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from newsrec.data import pad_history
from newsrec.metrics import format_metrics, per_impression, summarize


@torch.no_grad()
def news_vectors(model, num_news, batch_size=1024, device="cpu"):
    model.eval()
    out = []
    for start in tqdm(range(0, num_news, batch_size), desc="news vectors", leave=False):
        ids = torch.arange(start, min(start + batch_size, num_news), device=device)
        out.append(model.news_encoder(ids).float())
    return torch.cat(out)


@torch.no_grad()
def score_impressions(model, beh, vecs, impressions, max_history, batch_size=256, return_eta=False):
    """Điểm của mọi ứng viên trong các impression đã chọn (trả về mảng phẳng theo thứ tự đó).
    return_eta: trả thêm cổng η của từng impression (mức dựa vào độ phổ biến), nếu mô hình có."""
    model.eval()
    device = vecs.device
    out, etas = [], []
    for start in tqdm(range(0, len(impressions), batch_size), desc="scoring", leave=False):
        imps = impressions[start : start + batch_size]
        hist = torch.from_numpy(np.stack([pad_history(beh.history(i), max_history) for i in imps])).to(device)
        lengths = [int(beh.cand_ptr[i + 1] - beh.cand_ptr[i]) for i in imps]
        cands = torch.zeros(len(imps), max(lengths), dtype=torch.long)
        for b, i in enumerate(imps):
            cands[b, : lengths[b]] = torch.from_numpy(beh.candidates(i).astype(np.int64))
        cands = cands.to(device)
        time = torch.from_numpy(beh.time[imps].astype(np.int64)).to(device)
        res = model.score_vectors(vecs[hist], hist, vecs[cands], cands, time)
        scores = res["scores"].cpu().numpy()
        out.extend(scores[b, : lengths[b]] for b in range(len(imps)))
        if return_eta and "eta" in res:
            etas.append(res["eta"].float().cpu().numpy())
    flat = np.concatenate(out).astype(np.float32) if out else np.zeros(0, np.float32)
    if return_eta:
        return flat, (np.concatenate(etas).astype(np.float32) if etas else None)
    return flat


def subset_ptr(beh, impressions):
    lengths = beh.cand_ptr[impressions + 1] - beh.cand_ptr[impressions]
    return np.concatenate([[0], np.cumsum(lengths)])


def subset_labels(beh, impressions):
    return np.concatenate([beh.labels(i) for i in impressions])


SELECT_FRAC = 0.5  # phần đầu (theo thời gian) của dev dùng để chọn checkpoint/cấu hình, phần còn lại để báo cáo


def split_dev(beh, select_frac=SELECT_FRAC):
    """Chia dev theo thời gian: (impression để chọn, impression để báo cáo).

    Dev của MIND là một ngày. Nửa đầu ngày dùng để chọn checkpoint, chọn cấu hình và chọn trọng số ensemble;
    độ đo báo cáo chỉ tính trên nửa sau, nên con số báo cáo không bị "chọn trên chính tập đánh giá" và
    mô phỏng việc dự đoán tương lai.
    """
    order = np.lexsort((np.arange(len(beh)), beh.time))  # theo giờ, cùng giờ thì theo thứ tự trong file
    cut = int(round(len(beh) * select_frac))
    return np.sort(order[:cut]), np.sort(order[cut:])


def take_scores(beh, scores, impressions):
    """Cắt điểm của các impression đã chọn từ mảng điểm phẳng của toàn bộ split."""
    return np.concatenate([scores[beh.cand_ptr[i] : beh.cand_ptr[i + 1]] for i in impressions])


def dev_report(dev, scores, select_frac=SELECT_FRAC):
    """Độ đo để báo cáo từ điểm trên TOÀN BỘ dev: overall/overlap/unseen tính trên phần báo cáo (nửa sau),
    kèm độ đo tổng thể trên phần chọn (`select`, dùng cho mọi bước chọn) và trên cả dev (`dev_full`)."""
    sel, rep = split_dev(dev, select_frac)
    report = metrics_report(dev, take_scores(dev, scores, rep), rep)
    report["select"] = metrics_report(dev, take_scores(dev, scores, sel), sel)["overall"]
    report["dev_full"] = metrics_report(dev, scores)["overall"]
    report["protocol"] = f"dev chia theo thời gian: {select_frac:.0%} đầu để chọn, phần sau để báo cáo"
    return report


def metrics_report(beh, scores, impressions=None):
    """Độ đo tổng thể và theo nhóm user (giống bảng L9: overlap / unseen users)."""
    if impressions is None:
        rows = per_impression(beh.label, scores, beh.cand_ptr)
        users = beh.user
    else:
        rows = per_impression(subset_labels(beh, impressions), scores, subset_ptr(beh, impressions))
        users = beh.user[impressions]
    return {
        "overall": summarize(rows),
        "overlap": summarize(rows, users > 0),
        "unseen": summarize(rows, users == 0),
        "num_impressions": int(len(rows)),
    }


def write_prediction(beh, scores, path):
    """File nộp leaderboard MIND: mỗi dòng 'impression_id [thứ hạng của từng ứng viên]'."""
    path = Path(path)
    with open(path.with_suffix(".txt"), "w") as f:
        for i in range(len(beh)):
            s = scores[beh.cand_ptr[i] : beh.cand_ptr[i + 1]]
            ranks = np.empty(len(s), dtype=np.int64)
            ranks[np.argsort(-s, kind="stable")] = np.arange(1, len(s) + 1)
            f.write(f"{beh.impression_id[i]} [{','.join(map(str, ranks))}]\n")
    with zipfile.ZipFile(path.with_suffix(".zip"), "w", zipfile.ZIP_DEFLATED) as z:
        z.write(path.with_suffix(".txt"), arcname="prediction.txt")


def save_run(run_dir, name, method, metrics, dev_scores, extra=None):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    np.save(run_dir / "dev_scores.npy", dev_scores.astype(np.float32))
    (run_dir / "metrics.json").write_text(json.dumps({"name": name, "method": method, **metrics, **(extra or {})},
                                                     indent=2, ensure_ascii=False), encoding="utf-8")


def print_report(title, report):
    print(f"{title}  [{report['num_impressions']} impression]")
    for group in ("overall", "overlap", "unseen"):
        print(f"  {group:<8} {format_metrics(report[group])}")
    for group in ("select", "dev_full"):
        if group in report:
            print(f"  {group:<8} {format_metrics(report[group])}")


def main():
    from newsrec.config import load_config
    from newsrec.data import MindData
    from newsrec.model import build_model

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True)
    parser.add_argument("--checkpoint", default="best.pt")
    parser.add_argument("--test", action="store_true", help="ghi thêm prediction.zip cho tập test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    run = Path(args.run)
    cfg = load_config(run / "config.yaml")
    data = MindData(cfg["data"]["dir"])
    model = build_model(cfg, data).to(args.device)
    model.load_state_dict(torch.load(run / args.checkpoint, map_location=args.device)["model"])
    vecs = news_vectors(model, data.info["num_news"], device=args.device)
    dev = data.split("dev")
    scores, eta = score_impressions(model, dev, vecs, np.arange(len(dev)), cfg["model"]["max_history"],
                                    cfg["eval"]["batch_size"], return_eta=True)
    report = dev_report(dev, scores)
    print_report("dev (phần báo cáo)", report)
    old = json.loads((run / "metrics.json").read_text(encoding="utf-8")) if (run / "metrics.json").exists() else {}
    keep = {k: v for k, v in old.items() if k not in report and k not in ("name", "method")}
    save_run(run, cfg["name"], cfg.get("method", cfg["name"]), report, scores, keep)
    if eta is not None:
        np.save(run / "dev_eta.npy", eta)
    if args.test and data.has_split("test"):
        predict_test(model, data, vecs, cfg, run)


def predict_test(model, data, vecs, cfg, run):
    """Điểm tập test (test_scores.npy, để ensemble) và file nộp leaderboard prediction.zip."""
    test = data.split("test")
    scores = score_impressions(model, test, vecs, np.arange(len(test)), cfg["model"]["max_history"], cfg["eval"]["batch_size"])
    np.save(Path(run) / "test_scores.npy", scores.astype(np.float32))
    write_prediction(test, scores, Path(run) / "prediction")


if __name__ == "__main__":
    main()
