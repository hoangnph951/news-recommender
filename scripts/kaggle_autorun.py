"""Tự chạy notebook Kaggle qua nhiều phiên cho tới khi train xong (dùng Kaggle CLI).

Mỗi lần kiểm tra (mặc định 10 phút):
  * phiên đang chạy  -> ghi tiến độ (đọc từ log của phiên) vào <state>/status.md
  * phiên đã kết thúc -> đọc log:
      - đủ mọi run "xong"          -> tải prediction_best.zip, results_v3.zip rồi dừng (mã 0)
      - chưa có dữ liệu đã xử lý   -> chạy phiên CPU (không tốn quota GPU) để chuẩn bị dữ liệu
      - còn run chưa xong          -> chạy phiên mới với GPU T4 x2
      - phiên lỗi                  -> thử lại 1 lần; lỗi liên tiếp thì dừng (mã 2) để người xem log
      - hết quota GPU              -> chờ rồi thử lại

Cần: Kaggle API token (~/.kaggle/kaggle.json) và notebook đã tạo sẵn trên Kaggle (có Input dataset code, Internet,
secret HF_TOKEN). Chạy:
    python scripts/kaggle_autorun.py --kernel <tài khoản>/<tên-notebook>
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

RUNS = ["v3_bge_seed42", "v3_e5_seed42", "v3_bge_seed43", "v3_e5_seed43"]
GPU = "NvidiaTeslaT4"  # GPU T4 x2
DATA_READY = re.compile(r"\{'train': 2232748, 'dev': 376471, 'test': 2370727\}")
QUOTA = re.compile(r"quota|exceeded your|weekly limit", re.I)


def run(cmd, timeout=600):
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


class Kaggle:
    def __init__(self, exe, kernel):
        self.exe, self.kernel = exe, kernel

    def status(self):
        code, out = run([self.exe, "kernels", "status", self.kernel])
        if code != 0:
            raise RuntimeError(f"kaggle kernels status lỗi: {out.strip()[-500:]}")
        low = out.lower()
        for key in ("running", "queued", "complete", "error", "cancel"):
            if key in low:
                return key
        return "unknown:" + out.strip()[-200:]

    def logs(self):
        code, out = run([self.exe, "kernels", "logs", self.kernel], timeout=900)
        return readable_log(out) if code == 0 else ""

    def pull_metadata(self, folder):
        code, out = run([self.exe, "kernels", "pull", self.kernel, "-p", str(folder), "-m"], timeout=900)
        if code != 0:
            raise RuntimeError(f"kaggle kernels pull lỗi: {out.strip()[-500:]}")

    def push(self, folder, gpu):
        cmd = [self.exe, "kernels", "push", "-p", str(folder)] + (["--accelerator", GPU] if gpu else [])
        return run(cmd, timeout=1800)

    def output(self, folder, pattern):
        return run([self.exe, "kernels", "output", self.kernel, "-p", str(folder), "--file-pattern", pattern, "-o"],
                   timeout=3600)


def readable_log(text):
    """Log của Kaggle có thể là JSON [{"data": ...}, ...]; trả về văn bản thường."""
    s = text.strip()
    if s.startswith("["):
        try:
            return "".join(item.get("data", "") for item in json.loads(s) if isinstance(item, dict))
        except ValueError:
            pass
    return text


def analyse(log):
    """Tình trạng sau một phiên: dữ liệu đã có chưa, run nào xong, tiến độ mới nhất, lỗi."""
    done = {r for r in RUNS if re.search(rf"{r}\s+(xong|XONG)", log)}
    steps = {}
    for r in RUNS:
        found = re.findall(rf"{r}\s+bước (\d+)/(\d+)", log) + re.findall(rf"{r}: bước (\d+)/(\d+)", log)
        if found:
            steps[r] = max((int(a), int(b)) for a, b in found)
    errors = re.findall(r"(\w*Error[^\n]{0,200}|LỖI \(mã[^\n]{0,200})", log)
    return {"data_ready": bool(DATA_READY.search(log)) or "lấy từ HuggingFace" in log or bool(steps) or bool(done),
            "done": sorted(done), "steps": steps, "errors": errors[-5:], "quota": bool(QUOTA.search(log))}


def write_status(state_dir, lines):
    (state_dir / "status.md").write_text("\n".join([time.strftime("%Y-%m-%d %H:%M"), *lines]) + "\n", encoding="utf-8")
    print(f"[{time.strftime('%m-%d %H:%M')}] " + " | ".join(lines), flush=True)


def prepare_push_folder(kg, state_dir, notebook):
    folder = state_dir / "kernel"
    if not (folder / "kernel-metadata.json").exists():
        folder.mkdir(parents=True, exist_ok=True)
        kg.pull_metadata(folder)
    meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
    code_file = meta.get("code_file") or "kaggle_v3.ipynb"
    shutil.copy(notebook, folder / code_file)  # luôn đẩy bản notebook mới nhất trong repo
    meta.update(code_file=code_file, kernel_type="notebook", language="python", enable_internet=True)
    return folder, meta


def push(kg, folder, meta, gpu):
    meta["enable_gpu"] = gpu
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return kg.push(folder, gpu)


def main(argv=None, kg=None, sleep=time.sleep):
    for stream in (sys.stdout, sys.stderr):  # console Windows (cp1252) không in được tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel", required=True, help="<tài khoản>/<tên-notebook> trên Kaggle")
    parser.add_argument("--notebook", default="notebooks/kaggle_v3.ipynb")
    parser.add_argument("--state", default="kaggle_autorun")
    parser.add_argument("--poll-min", type=float, default=10)
    parser.add_argument("--quota-wait-h", type=float, default=6)
    parser.add_argument("--max-failures", type=int, default=2)
    local_cli = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    parser.add_argument("--kaggle", default=str(local_cli) if local_cli.exists() else (shutil.which("kaggle") or "kaggle"))
    args = parser.parse_args(argv)

    state_dir = Path(args.state)
    state_dir.mkdir(parents=True, exist_ok=True)
    kg = kg or Kaggle(args.kaggle, args.kernel)
    folder, meta = prepare_push_folder(kg, state_dir, args.notebook)
    failures, sessions = 0, 0
    while True:
        status = kg.status()
        if status in ("running", "queued"):
            info = analyse(kg.logs())
            prog = ", ".join(f"{r}: {a}/{b}" for r, (a, b) in info["steps"].items()) or "đang khởi động"
            write_status(state_dir, [f"phiên đang chạy ({status})", prog, f"xong: {info['done'] or 'chưa có'}"])
            sleep(args.poll_min * 60)
            continue

        log = kg.logs()
        (state_dir / f"log_{time.strftime('%Y%m%d_%H%M')}.txt").write_text(log, encoding="utf-8")
        info = analyse(log)
        if len(info["done"]) == len(RUNS):
            kg.output(state_dir / "output", r"prediction_best\.(zip|txt)|results_v3\.zip")
            write_status(state_dir, ["HOÀN TẤT: mọi run đã xong", f"kết quả: {state_dir / 'output'}"])
            return 0
        # Chỉ coi là lỗi khi Kaggle báo phiên lỗi hoặc notebook báo run lỗi (log luôn có vài dòng ERROR vô hại của pip)
        if status == "error" or "Run lỗi:" in log:
            if info["quota"]:
                write_status(state_dir, ["hết quota GPU, chờ rồi thử lại", *info["errors"][-2:]])
                sleep(args.quota_wait_h * 3600)
                failures = 0
            else:
                failures += 1
                write_status(state_dir, [f"phiên lỗi ({failures}/{args.max_failures})", *info["errors"][-3:]])
                if failures >= args.max_failures:
                    write_status(state_dir, ["DỪNG: lỗi lặp lại, xem log trong " + str(state_dir), *info["errors"][-3:]])
                    return 2
        else:
            failures = 0
        gpu = info["data_ready"]
        code, out = push(kg, folder, meta, gpu)
        sessions += 1
        if code != 0:
            quota = bool(QUOTA.search(out))
            write_status(state_dir, ["không bắt đầu được phiên mới" + (" (hết quota GPU)" if quota else ""),
                                     out.strip()[-300:]])
            if not quota:
                failures += 1
                if failures >= args.max_failures:
                    return 2
            sleep((args.quota_wait_h * 3600) if quota else args.poll_min * 60)
            continue
        done = ", ".join(info["done"]) or "chưa có"
        write_status(state_dir, [f"đã bắt đầu phiên {'GPU T4 x2' if gpu else 'CPU (chuẩn bị dữ liệu)'} (lần {sessions})",
                                 f"run xong: {done}"])
        sleep(args.poll_min * 60)


if __name__ == "__main__":
    sys.exit(main())
