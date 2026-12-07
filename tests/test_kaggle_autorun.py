import importlib.util
import json
from pathlib import Path

spec = importlib.util.spec_from_file_location("kaggle_autorun", Path(__file__).parents[1] / "scripts" / "kaggle_autorun.py")
autorun = importlib.util.module_from_spec(spec)
spec.loader.exec_module(autorun)

DATA = "{'train': 2232748, 'dev': 376471, 'test': 2370727} 130379 tin\n"


def session_log(steps, done=()):
    lines = [DATA, "ERROR: pip's dependency resolver ...\n"]
    for r in autorun.RUNS:
        lines.append(f"  {r:<16} xong\n" if r in done else f"  {r:<16} bước {steps.get(r, 0)}/52870\n")
    return "".join(lines)


class FakeKaggle:
    """Kịch bản: phiên CPU cũ lỗi -> phiên CPU chuẩn bị dữ liệu -> 3 phiên GPU -> xong."""

    def __init__(self, script):
        self.script, self.pushes, self.outputs, self.current = list(script), [], [], None

    def pull_metadata(self, folder):
        Path(folder, "kernel-metadata.json").write_text(json.dumps({"id": "me/nb", "code_file": "nb.ipynb",
                                                                    "dataset_sources": ["me/code"]}))

    def status(self):
        if self.current and self.current["running"] > 0:
            self.current["running"] -= 1
            return "running"
        return self.current["status"] if self.current else "error"

    def logs(self):
        return self.current["log"] if self.current else "RuntimeError: Lệnh lỗi (mã 137)"

    def push(self, folder, gpu):
        meta = json.loads(Path(folder, "kernel-metadata.json").read_text())
        assert meta["enable_gpu"] == gpu and meta["enable_internet"] and Path(folder, "nb.ipynb").exists()
        self.pushes.append(gpu)
        self.current = self.script.pop(0)
        return 0, "ok"

    def output(self, folder, pattern):
        self.outputs.append(pattern)
        return 0, ""


def test_autorun_until_done(tmp_path):
    nb = tmp_path / "kaggle_v3.ipynb"
    nb.write_text("{}")
    kg = FakeKaggle([
        {"running": 2, "status": "complete", "log": DATA + "ĐÃ CHUẨN BỊ XONG DỮ LIỆU\n"},
        {"running": 3, "status": "complete", "log": session_log({r: 30000 for r in autorun.RUNS[:2]})},
        {"running": 3, "status": "complete", "log": session_log({"v3_bge_seed43": 31000, "v3_e5_seed43": 30000},
                                                               done=autorun.RUNS[:2])},
        {"running": 3, "status": "complete", "log": session_log({}, done=autorun.RUNS)},
    ])
    code = autorun.main(["--kernel", "me/nb", "--notebook", str(nb), "--state", str(tmp_path / "st")], kg=kg,
                        sleep=lambda s: None)
    assert code == 0
    assert kg.pushes == [False, True, True, True]  # CPU chuẩn bị dữ liệu, rồi GPU
    assert kg.outputs and "HOÀN TẤT" in (tmp_path / "st" / "status.md").read_text(encoding="utf-8")


def test_autorun_stops_on_repeated_errors(tmp_path):
    nb = tmp_path / "kaggle_v3.ipynb"
    nb.write_text("{}")
    fail = {"running": 1, "status": "error", "log": DATA + "ValueError: hỏng\n"}
    kg = FakeKaggle([dict(fail), dict(fail), dict(fail)])
    code = autorun.main(["--kernel", "me/nb", "--notebook", str(nb), "--state", str(tmp_path / "st")], kg=kg,
                        sleep=lambda s: None)
    assert code == 2 and len(kg.pushes) == 1  # phiên cũ lỗi (1), chạy lại, lại lỗi (2) -> dừng
    assert "DỪNG" in (tmp_path / "st" / "status.md").read_text(encoding="utf-8")


def test_analyse_progress():
    info = autorun.analyse(session_log({"v3_bge_seed42": 1200}, done=["v3_e5_seed42"]))
    assert info["data_ready"] and info["done"] == ["v3_e5_seed42"] and info["steps"]["v3_bge_seed42"] == (1200, 52870)
