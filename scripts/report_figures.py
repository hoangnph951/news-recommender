"""Vẽ các hình của báo cáo bằng matplotlib, ghi vào docs/figures/.

Cần: data/processed/mind_large (dữ liệu đã tiền xử lý), runs/aspects_main.json (python -m newsrec.aspects trên 3 seed
của hệ thống chính) và runs_small/aspects_ablation.json (ablation trên MIND-small).

    python scripts/report_figures.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path("docs/figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
DIVERGING = LinearSegmentedColormap.from_list("blue_red", ["#ec4647", "#f7b7b7", "#efefef", "#b6d5f8", "#1b64be"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.dpi": 200, "savefig.bbox": "tight",
})

HIST_KEYS = ["lịch sử 0 tin", "lịch sử 1-4", "lịch sử 5-9", "lịch sử 10-19", "lịch sử 20-49", "lịch sử >= 50"]
HIST_LABELS = ["0", "1–4", "5–9", "10–19", "20–49", "≥ 50"]


def vn(x, nd=2):
    return f"{x:.{nd}f}".replace(".", ",")


def seeds(path, method):
    return json.loads(Path(path).read_text(encoding="utf-8"))[method]


def stat(per_seed, *path, scale=100):
    vals = []
    for r in per_seed:
        for k in path:
            r = r[k]
        vals.append(scale * r)
    return float(np.mean(vals)), float(np.std(vals))


# ----------------------------------------------------------------------------- mục 2: dữ liệu
def fig_data():
    """Ba đặc điểm của MIND, mỗi hình một đặc điểm; tiêu đề hình là nhận định mà hình chứng minh."""
    from newsrec.data import MindData

    data = MindData("data/processed/mind_large")
    dev, train = data.split("dev"), data.split("train")

    # (a) tuổi của tin được click, tính từ lần hiển thị đầu tiên
    _, shows = data.popularity
    seen = shows > 0
    first = np.where(seen.any(1), seen.argmax(1), shows.shape[1])
    lens = np.diff(dev.cand_ptr)
    imp = np.repeat(np.arange(len(lens)), lens)
    clicked = dev.label == 1
    age = np.maximum(dev.time[imp[clicked]].astype(np.int64) - first[dev.cand[clicked].astype(np.int64)], 0)
    days = [str(d + 1) for d in range(7)]
    per_day = [100 * ((age >= 24 * d) & (age < 24 * (d + 1))).mean() for d in range(7)]

    # (b) click dồn vào ít tin: % click luỹ kế theo % tin (tin được hiển thị trong train, xếp theo số click)
    n = int(max(train.cand.max(), dev.cand.max())) + 1
    clicks = np.bincount(train.cand[train.label == 1].astype(np.int64), minlength=n)
    shown = np.bincount(train.cand.astype(np.int64), minlength=n) > 0
    sorted_clicks = np.sort(clicks[shown])[::-1]

    # (c) độ dài lịch sử đọc
    hist_len = np.diff(dev.hist_ptr)
    edges = [(0, 0), (1, 4), (5, 9), (10, 19), (20, 49), (50, 10**9)]
    labels = ["0", "1–4", "5–9", "10–19", "20–49", "≥ 50"]
    share = [100 * ((hist_len >= a) & (hist_len <= b)).mean() for a, b in edges]
    short = 100 * (hist_len <= 4).mean()

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"wspace": 0.3})
    bars = a.bar(days, per_day, color=[BLUE] + [TEXT2] * 6, width=0.7)
    for r, v in zip(bars, per_day):
        a.text(r.get_x() + r.get_width() / 2, v + 1, vn(v, 1) + "%", ha="center", va="bottom", color=TEXT, fontsize=9)
    a.set_ylim(0, 85)
    a.grid(axis="x", visible=False)
    a.set_xlabel("Tin được click vào ngày thứ mấy của nó")
    a.set_ylabel("% số click của dev")
    a.set_title(f"(a) {vn(per_day[0], 0)}% click vào tin trong ngày đầu", loc="left", color=TEXT)

    cuts = [0, 1, 5, 20, 100]
    names = ["1% tin\nnhiều click nhất", "1–5%", "5–20%", "80% tin\ncòn lại"]
    idx = [int(round(len(sorted_clicks) * x / 100)) for x in cuts]
    group_share = [100 * sorted_clicks[i:j].sum() / sorted_clicks.sum() for i, j in zip(idx[:-1], idx[1:])]
    bars = b.bar(names, group_share, color=[BLUE, BLUE, TEXT2, TEXT2], width=0.7)
    for r, v in zip(bars, group_share):
        b.text(r.get_x() + r.get_width() / 2, v + 1, vn(v, 1) + "%", ha="center", va="bottom", color=TEXT, fontsize=9)
    b.set_ylim(0, 70)
    b.grid(axis="x", visible=False)
    b.set_xlabel("Nhóm tin (xếp theo số click, nhiều nhất trước)")
    b.set_ylabel("% số click của train")
    b.set_title(f"(b) 5% số tin nhận {vn(sum(group_share[:2]), 0)}% số click", loc="left", color=TEXT)

    colors = [ORANGE if lab in ("0", "1–4") else BLUE for lab in labels]
    bars = c.bar(labels, share, color=colors, width=0.7)
    for r, v in zip(bars, share):
        c.text(r.get_x() + r.get_width() / 2, v + 0.6, vn(v, 1) + "%", ha="center", va="bottom", color=TEXT, fontsize=9)
    c.set_xlabel("Số tin trong lịch sử đọc")
    c.set_ylabel("% lượt hiển thị của dev")
    c.set_title(f"(c) {vn(short, 0)}% lượt có lịch sử ≤ 4 tin", loc="left", color=TEXT)
    c.grid(axis="x", visible=False)
    c.set_ylim(0, max(share) * 1.18)
    fig.savefig(OUT / "hinh_2_1_du_lieu.png")
    plt.close(fig)


def fig_short_term():
    """Hình 5.3 từ runs/short_term.json (scripts/short_term.py)."""
    path = Path("runs/short_term.json")
    if not path.exists():
        print("bỏ qua Hình 5.3: chưa có", path)
        return
    r = json.loads(path.read_text(encoding="utf-8"))
    att = {k: 100 * np.array(v) for k, v in r["attention_by_distance"].items()}
    cos_auc = np.array(r["cos_auc_by_distance"])
    d = np.arange(1, len(cos_auc) + 1)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"wspace": 0.28})
    a.axhline(100 / len(d), color=TEXT2, lw=1, ls="--")
    a.text(len(d), 100 / len(d) + 0.15, "chia đều (2%)", ha="right", va="bottom", color=TEXT2, fontsize=9)
    a.plot(d, att["pos"], color=BLUE, lw=2, label="mô hình đã học")
    a.plot(d, att["nopos"], color=ORANGE, lw=2, label="cùng mô hình, đặt embedding vị trí = 0")
    a.annotate(f"tin đọc gần nhất: {vn(att['pos'][0], 1)}%", (1, att["pos"][0]), xytext=(10, -2),
               textcoords="offset points", color=TEXT, fontsize=9, va="center")
    a.legend(loc="upper right", frameon=False, fontsize=9)
    a.set_xlim(0.5, len(d))
    a.set_ylim(0, max(att["pos"].max(), att["nopos"].max()) * 1.35)
    a.set_xlabel("Vị trí trong lịch sử, tính từ tin đọc gần nhất")
    a.set_ylabel("% attention (trung bình)")
    a.set_title("(a) Embedding vị trí dồn attention vào tin cuối", loc="left", color=TEXT)

    groups = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 35), (36, 50)]
    names = [str(x) if x == y else f"{x}–{y}" for x, y in groups]
    vals = [cos_auc[x - 1:y].mean() for x, y in groups]
    bars = b.bar(names, vals, color=[ORANGE] + [BLUE] * (len(vals) - 1), width=0.7)
    for r, v in zip(bars, vals):
        b.text(r.get_x() + r.get_width() / 2, v + 0.05, vn(v, 1), ha="center", va="bottom", color=TEXT, fontsize=9)
    b.set_ylim(50, max(vals) + 1)
    b.tick_params(axis="x", labelsize=8.5)
    b.axhline(50, color=TEXT2, lw=1)
    b.grid(axis="x", visible=False)
    b.set_xlabel("Vị trí trong lịch sử, tính từ tin đọc gần nhất")
    b.set_ylabel("AUC khi chỉ dùng độ giống\nvới tin ở vị trí đó")
    b.set_title("(b) Tin cuối lịch sử dự báo click kém nhất", loc="left", color=TEXT)
    fig.savefig(OUT / "hinh_5_3_so_thich_ngan_han.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- sơ đồ
def box(ax, x, y, w, h, text, fc="#ffffff", ec=TEXT2, fs=9, bold=False, color=TEXT):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=color,
            fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, p, q, color=TEXT2, style="-|>", ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=12, color=color, lw=1.2, linestyle=ls,
                                 shrinkA=2, shrinkB=2))


def group(ax, x, y, w, h, title, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15", fc=color + "14",
                                ec=color, lw=1.4))
    ax.text(x + 0.12, y + h - 0.18, title, ha="left", va="top", fontsize=10.5, fontweight="bold", color=color)


def path_arrow(ax, pts, color=TEXT2, ls="-"):
    """Đường gấp khúc qua các điểm, mũi tên ở điểm cuối."""
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color, lw=1.2, ls=ls, solid_capstyle="round")
    arrow(ax, pts[-2], pts[-1], color=color, ls=ls)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(13, 7.2))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 7.2)
    ax.axis("off")
    light_blue, light_orange, light_aqua = "#e8f1fc", "#fdeee6", "#e3f7f2"
    green = "#00876c"

    # News encoder
    group(ax, 0.1, 0.1, 4.0, 7.0, "News Encoder (mục 3.3)", BLUE)
    box(ax, 0.3, 5.8, 2.2, 0.6, "Tiêu đề + tóm tắt\n(48 token)")
    box(ax, 0.3, 4.55, 2.2, 0.95, "bge-base (12 tầng)\n10 tầng dưới: tính sẵn\n2 tầng trên: fine-tune",
        fc=light_blue, fs=8.5)
    box(ax, 0.3, 3.65, 2.2, 0.6, "Word-level attention\n(3.1)", fc=light_blue, fs=8.5)
    box(ax, 2.7, 5.8, 1.25, 0.6, "Chuyên mục,\nchuyên mục con", fs=8)
    box(ax, 2.7, 4.7, 1.25, 0.6, "Thực thể\n(TransE)", fs=8.5)
    box(ax, 0.3, 2.7, 3.65, 0.6, "View-level attention (3.2)", fc=light_blue)
    box(ax, 0.75, 1.55, 2.75, 0.65, "Vector tin n  (256 chiều)", fc=BLUE, color="white", bold=True, ec=BLUE)
    ax.text(2.1, 0.55, "Tính sẵn một lần cho mỗi tin;\ntin mới đăng có vector ngay", ha="center", fontsize=8.5,
            color=TEXT2)
    arrow(ax, (1.4, 5.8), (1.4, 5.5))
    arrow(ax, (1.4, 4.55), (1.4, 4.25))
    arrow(ax, (1.4, 3.65), (1.4, 3.3))
    arrow(ax, (3.32, 5.8), (3.32, 5.3))
    arrow(ax, (3.32, 4.7), (3.32, 3.3))
    arrow(ax, (2.12, 2.7), (2.12, 2.2))

    # User encoder
    group(ax, 4.45, 0.1, 3.95, 7.0, "User Encoder (mục 3.4)", ORANGE)
    box(ax, 4.7, 5.8, 3.45, 0.6, "Lịch sử đọc: n₁, n₂, …, n_N\n(tối đa 50 tin gần nhất)", fs=8.5)
    box(ax, 4.7, 4.75, 3.45, 0.6, "+ Embedding vị trí p_j  (3.3)", fc=light_orange)
    box(ax, 4.7, 3.65, 3.45, 0.75, "32 truy vấn sở thích c_k\n→ 32 vector sở thích u_k  (3.4)", fc=light_orange,
        fs=8.5)
    box(ax, 4.7, 2.55, 3.45, 0.75, "Chọn sở thích theo tin ứng viên\nβ_ck → u_c  (3.5)", fc=light_orange, fs=8.5)
    box(ax, 5.15, 1.55, 2.55, 0.65, "Vector người dùng u_c", fc=ORANGE, color="white", bold=True, ec=ORANGE)
    ax.text(6.42, 0.55, "Không dùng ID người dùng: ai có\nvài tin đã đọc là có biểu diễn ngay", ha="center",
            fontsize=8.5, color=TEXT2)
    arrow(ax, (6.42, 5.8), (6.42, 5.35))
    arrow(ax, (6.42, 4.75), (6.42, 4.4))
    arrow(ax, (6.42, 3.65), (6.42, 3.3))
    arrow(ax, (6.42, 2.55), (6.42, 2.2))
    # vector tin đi vào User Encoder (tin đã đọc, tin ứng viên) theo một đường dọc ở khe giữa hai khối
    bus = 4.28
    ax.plot([3.5, bus, bus], [1.88, 1.88, 6.1], color=BLUE, lw=1.2, ls="--")
    arrow(ax, (bus, 6.1), (4.7, 6.1), color=BLUE, ls="--")
    arrow(ax, (bus, 2.92), (4.7, 2.92), color=BLUE, ls="--")
    ax.text(3.9, 1.98, "n", color=BLUE, fontsize=10, ha="center", fontweight="bold")

    # Click predictor
    group(ax, 8.75, 0.1, 4.15, 7.0, "Click Predictor (mục 3.5)", green)
    ax.add_patch(FancyBboxPatch((8.95, 4.15), 1.95, 2.4, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="none", ec=green, lw=1, ls="--"))
    box(ax, 9.05, 5.8, 1.75, 0.6, "Nội dung\nu_cᵀ n_c", fc=light_aqua, fs=8.5)
    box(ax, 9.05, 5.05, 1.75, 0.6, "Lọc cộng tác\nf_cf  (3.6)", fc=light_aqua, fs=8.5)
    box(ax, 9.05, 4.3, 1.75, 0.6, "Giống tin đọc gần\nnhất f_recent (3.7)", fc=light_aqua, fs=8)
    box(ax, 11.1, 5.8, 1.6, 0.6, "Số click, số lần\nhiển thị 1–72 giờ", fs=8)
    box(ax, 11.1, 5.05, 1.6, 0.6, "MLP độ phổ biến\nf_pop  (3.8)", fc=light_aqua, fs=8)
    box(ax, 11.1, 4.15, 1.6, 0.7, "Cổng η\nσ(w·[ū; log(1+|H|)])", fc=light_aqua, fs=8)
    box(ax, 8.95, 2.5, 3.75, 0.85, "ŷ = (1 − η)·(u_cᵀn_c + f_cf + f_recent)\n+ η·f_pop   (3.9)", fc=light_aqua,
        fs=9)
    box(ax, 9.6, 1.4, 2.45, 0.6, "Điểm ŷ → xếp hạng", fc=green, color="white", bold=True, ec=green)
    ax.text(10.82, 0.5, "Huấn luyện chung toàn mạng với\nL = L_rank + 0,1·L_cl + 0,1·L_dis", ha="center",
            fontsize=8.5, color=TEXT2)
    arrow(ax, (11.9, 5.8), (11.9, 5.65))
    path_arrow(ax, [(12.7, 5.35), (12.8, 5.35), (12.8, 2.92), (12.7, 2.92)])
    arrow(ax, (11.9, 4.15), (11.9, 3.35))
    arrow(ax, (9.92, 4.15), (9.92, 3.35))
    arrow(ax, (10.82, 2.5), (10.82, 2.0))
    # u_c đi vào phần nội dung
    bus2 = 8.6
    ax.plot([7.7, bus2, bus2], [1.88, 1.88, 6.1], color=ORANGE, lw=1.2, ls="--")
    arrow(ax, (bus2, 6.1), (9.05, 6.1), color=ORANGE, ls="--")
    ax.text(8.15, 1.98, "u_c", color=ORANGE, fontsize=10, ha="center", fontweight="bold")
    fig.savefig(OUT / "hinh_3_1_kien_truc.png")
    plt.close(fig)


def fig_pipeline():
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    xs = [0.35 + i * 2.5 for i in range(5)]
    group(ax, 0.1, 3.0, 12.8, 2.3, "Offline: chạy định kỳ trên GPU", BLUE)
    steps = ["Log MIND\n(behaviors, news)", "Tiền xử lý: mảng số,\nbộ đếm click theo giờ,\nđồ thị đồng-click",
             "Tính sẵn 10 tầng\ndưới của PLM", "Huấn luyện\nL_rank + L_cl + L_dis",
             "Mã hoá mọi tin;\nđóng gói trọng số\n+ vector tin"]
    for i, (x, t) in enumerate(zip(xs, steps)):
        box(ax, x, 3.25, 2.05, 1.35, t, fc="#ffffff" if i == 0 else "#e8f1fc")
    for x in xs[:-1]:
        arrow(ax, (x + 2.05, 3.92), (x + 2.5, 3.92))

    group(ax, 0.1, 0.1, 12.8, 2.3, "Online: mỗi yêu cầu gợi ý, chạy trên CPU", ORANGE)
    on = ["Yêu cầu: người dùng,\nthời điểm, lịch sử đọc\n(gồm lượt đọc\ntrong demo)",
          "Lọc: bỏ tin đã đọc,\nràng buộc chuyên mục,\nđộ mới",
          "Chọn ứng viên:\n4 nguồn trên tin\ncòn sống 72 giờ",
          "Mô hình xếp hạng:\n32 vector sở thích,\nđiểm ŷ, cổng η",
          "Quy tắc sau mô hình:\nbỏ tin trùng nhau\nvà tin trùng với\ntin vừa đọc",
          "Dành cho bạn: 10 tin\n+ điểm + lý do;\nKhám phá 5 tin;\nlọc cộng tác 5 tin"]
    xo = [0.3 + i * 2.1 for i in range(6)]
    for i, (x, t) in enumerate(zip(xo, on)):
        box(ax, x, 0.35, 1.8, 1.4, t, fc="#ffffff" if i == 0 else "#fdeee6", fs=7.8)
    for x in xo[:-1]:
        arrow(ax, (x + 1.8, 1.05), (x + 2.1, 1.05))
    path_arrow(ax, [(xs[4] + 1.02, 3.25), (xs[4] + 1.02, 2.7), (xo[3] + 0.9, 2.7), (xo[3] + 0.9, 1.75)],
               color=BLUE, ls="--")
    ax.text((xo[3] + xs[4]) / 2 + 1.0, 2.76, "trọng số + vector tin", fontsize=8.5, color=BLUE, ha="center",
            va="bottom")
    ax.text(0.35, 2.7, "Bộ đếm click cập nhật liên tục; bài mới từ RSS được mã hoá khi lên trang",
            fontsize=8.5, color=TEXT2, ha="left", va="center")
    fig.savefig(OUT / "hinh_3_2_quy_trinh.png")
    plt.close(fig)


# ----------------------------------------------------------------------------- mục 4, 5: kết quả
def line_by_history(per_seed, key, ylabel, out, fmt, ylim):
    auc = key == "nhóm người dùng"
    vals = [stat(per_seed, key, k, *(["AUC"] if auc else []), scale=100 if auc else 1) for k in HIST_KEYS]
    m = [v[0] for v in vals]
    s = [v[1] for v in vals]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    x = np.arange(len(HIST_LABELS))
    ax.errorbar(x, m, yerr=s, color=BLUE, lw=2, marker="o", ms=7, mec=SURFACE, mew=2, capsize=3)
    for xi, v in zip(x, m):
        ax.annotate(fmt(v), (xi, v), xytext=(0, 9), textcoords="offset points", ha="center", color=TEXT, fontsize=9)
    ax.set_xticks(x, HIST_LABELS)
    ax.set_xlabel("Số tin trong lịch sử đọc")
    ax.set_ylabel(ylabel)
    ax.set_ylim(*ylim)
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / out)
    plt.close(fig)


def fig_ablation_groups():
    data = json.loads(Path("runs_small/aspects_ablation.json").read_text(encoding="utf-8"))
    ref = data["Hệ thống đầy đủ"]
    rows = [("Bỏ độ phổ biến (không click, không hiển thị)", "Bỏ độ phổ biến"),
            ("Độ phổ biến chỉ từ số lần hiển thị (không click)", "Độ phổ biến chỉ từ số lần hiển thị"),
            ("Chỉ PLM + NRMS (bỏ mọi thành phần)", "Chỉ PLM + NRMS"),
            ("Bỏ học tương phản", "Bỏ học tương phản"),
            ("Một vector sở thích (NRMS) thay cho MINER", "Một vector sở thích (NRMS)"),
            ("Bỏ embedding vị trí (sở thích ngắn hạn)", "Bỏ embedding vị trí"),
            ("Chỉ dùng tiêu đề", "Chỉ dùng tiêu đề"),
            ("Bỏ lọc cộng tác", "Bỏ lọc cộng tác"),
            ("Bỏ độ giống với các tin vừa đọc", "Bỏ độ giống với các tin đọc gần nhất"),
            ("PLM đóng băng", "PLM đóng băng"),
            ("Bỏ chuyên mục và thực thể", "Bỏ chuyên mục và thực thể")]
    cols = [(("nhóm người dùng", "tất cả"), "Tất cả"), (("nhóm người dùng", "lịch sử 0 tin"), "Lịch sử\n0 tin"),
            (("nhóm người dùng", "lịch sử 1-4"), "Lịch sử\n1–4 tin"),
            (("nhóm người dùng", "lịch sử >= 50"), "Lịch sử\n≥ 50 tin"),
            (("thời gian", "giờ có đợt tin mới"), "Giờ có đợt\ntin mới"),
            (("tuổi tin được click", "<= 3 giờ"), "Tin\n≤ 3 giờ"), (("tuổi tin được click", "> 1 ngày"), "Tin\n> 1 ngày")]
    ref_m = {c: stat(ref, *c, "AUC")[0] for c, _ in cols}
    mat = np.array([[stat(data[k], *c, "AUC")[0] - ref_m[c] for c, _ in cols] for k, _ in rows])
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    lim = 5.0
    im = ax.imshow(np.clip(mat, -lim, lim), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax.text(j, i, ("+" if v > 0.005 else "") + vn(v), ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 3.2 else TEXT)
    ax.set_xticks(range(len(cols)), [c[1] for c in cols])
    ax.set_yticks(range(len(rows)), [r[1] for r in rows])
    ax.tick_params(length=0)
    ax.xaxis.tick_top()
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows)), minor=True)
    ax.grid(which="minor", color=SURFACE, lw=2)
    ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("Chênh lệch AUC so với hệ thống đầy đủ (điểm)")
    cb.outline.set_visible(False)
    fig.savefig(OUT / "hinh_4_2_ablation_theo_nhom.png")
    plt.close(fig)


def fig_hourly(per_seed, ctx_hours):
    hours = sorted(per_seed[0]["theo giờ"].keys())
    auc = [stat(per_seed, "theo giờ", h, "AUC") for h in hours]
    labels = [h.split()[0] for h in hours]
    fresh = [ctx_hours[h] for h in hours]
    fig, (a, b) = plt.subplots(2, 1, figsize=(8.4, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 2],
                                                                                    "hspace": 0.12})
    x = np.arange(len(hours))
    churn = [i for i, f in enumerate(fresh) if f >= 5]
    for ax_ in (a, b):
        ax_.axvspan(min(churn) - 0.5, max(churn) + 0.5, color="#f2f2f2", zorder=0)
    a.errorbar(x, [m for m, _ in auc], yerr=[s for _, s in auc], color=BLUE, lw=2, marker="o", ms=6, mec=SURFACE,
               mew=1.5, capsize=3)
    a.set_ylabel("AUC (phần báo cáo)")
    a.text(np.mean(churn), a.get_ylim()[0] + 0.1, "giờ có đợt tin mới", ha="center", va="bottom", color=TEXT2,
           fontsize=9)
    a.grid(axis="x", visible=False)
    b.bar(x, fresh, color=ORANGE, width=0.7)
    b.set_ylabel("% click vào tin\n≤ 3 giờ tuổi")
    b.set_xticks(x, labels)
    b.set_xlabel("Giờ trong ngày 15/11/2019 (nửa sau dev)")
    b.grid(axis="x", visible=False)
    fig.savefig(OUT / "hinh_5_1_theo_gio.png")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    main3 = seeds("runs/aspects_main.json", "Hệ thống")
    fig_data()
    fig_architecture()
    fig_pipeline()
    line_by_history(main3, "nhóm người dùng", "AUC (phần báo cáo)", "hinh_4_1_auc_theo_lich_su.png",
                    lambda v: vn(v), (58, 77))
    line_by_history(main3, "cổng η", "Cổng η trung bình", "hinh_5_2_cong_eta.png", lambda v: vn(v), (0.4, 1.0))
    fig_ablation_groups()
    md = Path("runs/aspects_main.md").read_text(encoding="utf-8")
    fresh = {}
    for line in md.splitlines():
        if line.startswith("| ") and " giờ |" in line[:12]:
            parts = [p.strip() for p in line.strip("|").split("|")]
            fresh[parts[0]] = float(parts[1])
    fig_hourly(main3, fresh)
    fig_short_term()
    print("Đã ghi", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
