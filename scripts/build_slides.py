"""Dựng slide thuyết trình cuối kỳ từ một BẢN SAO của deck đề xuất v2 (giữ khuôn Bách khoa, layout, logo).

Không sửa docs/de-xuat-bai-tap-lon*.pptx. Kết quả ghi vào docs/thuyet-trinh-bai-tap-lon.pptx.

CẢNH BÁO: script này chỉ dựng bản đầu tiên (16/12/2026). Sau đó deck được sửa tại chỗ (thêm nhận xét từ báo cáo, slide
"Tin mới và tin chưa có click", ảnh demo mới, bỏ slide luồng tin trong ngày), nên chạy lại sẽ GHI ĐÈ các chỉnh sửa này.
Cần python-pptx và các hình trong docs/figures (scripts/report_figures.py, scripts/demo_screenshots.py).

    python scripts/build_slides.py
"""
import copy
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_TICK_LABEL_POSITION
from pptx.oxml.ns import qn
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

SRC = Path("docs/de-xuat-bai-tap-lon-v2.pptx")
OUT = Path("docs/thuyet-trinh-bai-tap-lon.pptx")
FIG = Path("docs/figures")

RED, RED2, TEXT, MUTED = "C00000", "C02034", "262626", "595959"
PINK, GREY, BORDER, CREAM, ORANGE = "FBEBED", "F3F3F3", "BFBFBF", "FDF3E0", "E59C0A"
FONT = "Arial"

prs = Presentation(SRC)
orig = list(prs.slides)                     # 18 slide của deck đề xuất, theo thứ tự
CONTENT, SECTION = orig[3], orig[2]         # slide mẫu: nội dung (thanh tiêu đề đỏ) và trang phân đoạn


def rgb(h):
    return RGBColor.from_string(h)


# ----------------------------------------------------------------------------- tạo slide
def _blank(layout):
    s = prs.slides.add_slide(layout)
    for ph in list(s.placeholders):
        ph._element.getparent().remove(ph._element)
    return s


def _copy(src_shape, dst):
    dst.shapes._spTree.append(copy.deepcopy(src_shape._element))
    return dst.shapes[-1]


def content(title, notes=""):
    s = _blank(CONTENT.slide_layout)
    for sh in CONTENT.shapes:
        if sh.is_placeholder:                  # tiêu đề và số trang, giữ nguyên định dạng
            new = _copy(sh, s)
            if sh.placeholder_format.type == 1:  # title
                new.text_frame.paragraphs[0].runs[0].text = title
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def section(num, name, desc, notes=""):
    s = _blank(SECTION.slide_layout)
    for sh in SECTION.shapes:
        _copy(sh, s)
    for sh, text in zip(s.shapes, (num, name, desc)):
        sh.text_frame.paragraphs[0].runs[0].text = text
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    return s


def set_text(shape, text):
    """Đổi chữ nhưng giữ định dạng của run đầu tiên."""
    p = shape.text_frame.paragraphs[0]
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)


# ----------------------------------------------------------------------------- hình khối
def tb(s, x, y, w, h, runs, size=16, color=TEXT, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
       italic=False, name=None):
    """runs: chuỗi, hoặc danh sách đoạn; mỗi đoạn là chuỗi hoặc danh sách (chữ, {tuỳ chọn})."""
    box = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        box.name = name
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    paras = runs if isinstance(runs, list) else [runs]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if i:
            p.space_before = Pt(6)
        for piece in (para if isinstance(para, list) else [(para, {})]):
            text, opt = piece if isinstance(piece, tuple) else (piece, {})
            r = p.add_run()
            r.text = text
            f = r.font
            f.name = FONT
            f.size = Pt(opt.get("size", size))
            f.bold = opt.get("bold", bold)
            f.italic = opt.get("italic", italic)
            f.color.rgb = rgb(opt.get("color", color))
    return box


def card(s, x, y, w, h, fill=GREY, line=None, radius=0.06, name=None):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.adjustments[0] = radius
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(1.25)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def badge(s, x, y, text, d=0.42, fill=RED2, size=14):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid()
    c.fill.fore_color.rgb = rgb(fill)
    c.line.fill.background()
    c.shadow.inherit = False
    tf = c.text_frame
    for side in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, side, 0)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.name, r.font.size, r.font.bold = FONT, Pt(size), True
    r.font.color.rgb = rgb("FFFFFF")
    return c


def arrow(s, x1, y1, x2, y2, color=MUTED):
    ln = s.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = rgb(color)
    ln.line.width = Pt(1.5)
    end = ln.line._get_or_add_ln()
    tail = end.makeelement("{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd", {"type": "triangle"})
    end.append(tail)
    return ln


def picture(s, name, x, y, w, h, alt=""):
    """Ảnh vừa khung (x, y, w, h), giữ tỉ lệ, căn giữa."""
    path = FIG / name
    iw, ih = Image.open(path).size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    pic = s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))
    pic.name = name
    if alt:
        pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def stat(s, x, y, w, value, label, value_size=30, fill=PINK, h=1.35):
    card(s, x, y, w, h, fill=fill)
    tb(s, x + 0.2, y + 0.15, w - 0.4, 0.6, value, size=value_size, bold=True, color=RED)
    tb(s, x + 0.2, y + 0.15 + value_size / 72 + 0.12, w - 0.4, h - 0.5, label, size=13, color=MUTED)


def bar_chart(s, x, y, w, h, cats, vals, labels, colors, title, max_v=None, min_v=None):
    data = CategoryChartData()
    data.categories = cats
    data.add_series("AUC", vals)
    gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), data)
    ch = gf.chart
    ch.has_legend = False
    ch.has_title = True
    ch.chart_title.text_frame.text = title
    tp = ch.chart_title.text_frame.paragraphs[0]
    tp.runs[0].font.size, tp.runs[0].font.bold = Pt(13), True
    tp.runs[0].font.color.rgb, tp.runs[0].font.name = rgb(TEXT), FONT
    cat = ch.category_axis
    cat.reverse_order = True
    cat.tick_label_position = XL_TICK_LABEL_POSITION.LOW   # nhãn luôn ở mép trái, kể cả khi cột âm
    cat.tick_labels.font.size, cat.tick_labels.font.name = Pt(12), FONT
    cat.tick_labels.font.color.rgb = rgb(TEXT)
    cat.format.line.color.rgb = rgb(BORDER)
    cat.has_major_gridlines = False
    val = ch.value_axis
    val.visible = False
    val.has_major_gridlines = False
    if max_v is not None:
        val.maximum_scale = max_v
    if min_v is not None:
        val.minimum_scale = min_v
    plot = ch.plots[0]
    plot.gap_width = 45
    plot.vary_by_categories = False
    ser = plot.series[0]
    ser.invert_if_negative = False
    for i, (lab, col) in enumerate(zip(labels, colors)):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(col)
        dpt = pt.format._element                      # c:dPt: không đảo màu cột âm
        if dpt.find(qn("c:invertIfNegative")) is None:
            inv = dpt.makeelement(qn("c:invertIfNegative"), {"val": "0"})
            dpt.find(qn("c:idx")).addnext(inv)
        dl = pt.data_label
        dl.has_text_frame = True
        dl.text_frame.text = lab
        r = dl.text_frame.paragraphs[0].runs[0]
        r.font.size, r.font.bold, r.font.name = Pt(12), True, FONT
        r.font.color.rgb = rgb(TEXT)
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    return gf


# ----------------------------------------------------------------------------- sửa các slide giữ lại
title_slide = orig[0]
for sh in title_slide.shapes:
    if sh.has_text_frame and "ĐỀ XUẤT BÀI TẬP LỚN" in sh.text_frame.text:
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                r.text = r.text.replace("ĐỀ XUẤT BÀI TẬP LỚN", "BÁO CÁO BÀI TẬP LỚN")
title_slide.notes_slide.notes_text_frame.text = (
    "Nhóm 9 báo cáo kết quả bài tập lớn: hệ gợi ý tin tức cá nhân hoá trên bộ dữ liệu MIND, "
    "kèm một ứng dụng web gợi ý trên bài báo mới.")

# mục lục: 5 phần
agenda = orig[1]
items = [("01", "Bài toán", "Vấn đề, mục tiêu, đầu vào và đầu ra"),
         ("02", "Dữ liệu", "Bộ dữ liệu MIND và ba đặc điểm chính"),
         ("03", "Phương pháp", "Mô hình, huấn luyện và cách đánh giá"),
         ("04", "Kết quả", "Kết quả chính, ablation, phân tích theo thách thức"),
         ("05", "Hệ thống và demo", "Gợi ý trên bài báo mới lấy từ RSS")]
tpl = {k: next(sh for sh in agenda.shapes if sh.name == f"Mục lục 01 {k}") for k in ("số", "tên", "mô tả")}
for sh in list(agenda.shapes):
    if sh.name.startswith("Mục lục"):
        sh._element.getparent().remove(sh._element)
top, step = 1.05, 1.18
for i, (num, name, desc) in enumerate(items):
    y = top + i * step
    for key, text, dy in (("số", num, -0.02), ("tên", name, 0.0), ("mô tả", desc, 0.46)):
        new = _copy(tpl[key], agenda)
        new.name = f"Mục lục {num} {key}"
        new.top = Inches(y + dy)
        if key == "số":
            new.height = Inches(0.9)
        elif key == "mô tả":
            new.height = Inches(0.45)
        set_text(new, text)
agenda.notes_slide.notes_text_frame.text = (
    "Bài trình bày gồm 5 phần: bài toán, dữ liệu, phương pháp, kết quả, và hệ thống cùng demo.")

# dữ liệu: MIND-small giờ dùng cho ablation
for sh in orig[6].shapes:
    if sh.has_table:
        for row in sh.table.rows:
            for c in row.cells:
                for p in c.text_frame.paragraphs:
                    for r in p.runs:
                        if r.text == "chọn cấu hình":
                            r.text = "ablation"
# news encoder: chỉ tinh chỉnh 2 tầng
for sh in orig[10].shapes:
    if sh.has_text_frame:
        for p in sh.text_frame.paragraphs:
            for r in p.runs:
                r.text = r.text.replace("2–4 tầng", "2 tầng")
# huấn luyện: cấu hình cuối cùng
for sh in orig[13].shapes:
    if sh.has_text_frame and sh.text_frame.text.startswith("chọn trên MIND-small"):
        set_text(sh, "MIND-large, 3 seed; ablation trên MIND-small, 2 seed")
orig[13].notes_slide.notes_text_frame.text = (
    "Mỗi mẫu gồm tin được click và 4 tin không click trong cùng lượt hiển thị. Loss gồm loss xếp hạng, "
    "học tương phản và phân biệt sở thích. Hệ thống chính huấn luyện trên MIND-large với 3 seed; "
    "ablation chạy trên MIND-small với 2 seed.")

# ----------------------------------------------------------------------------- slide mới
new = {}

# Dữ liệu: ba đặc điểm
s = content("Ba đặc điểm của dữ liệu",
            "Ba đặc điểm của MIND quyết định thiết kế mô hình. Tin sống rất ngắn nên độ phổ biến phải đo theo vài giờ "
            "gần nhất. Click dồn vào ít tin nên độ phổ biến là tín hiệu mạnh, và tin phải được biểu diễn từ nội dung. "
            "Nhiều lượt có rất ít lịch sử nên người dùng được biểu diễn từ lịch sử đọc, có cổng η dựa vào độ phổ biến.")
picture(s, "hinh_2_1_du_lieu.png", 0.4, 0.95, 9.2, 3.2, "Ba đặc điểm của MIND")
cols = [("Tin sống rất ngắn", "Độ phổ biến đo trong cửa sổ 1 đến 72 giờ, không cộng dồn"),
        ("Click dồn vào ít tin", "Thành phần độ phổ biến; tin biểu diễn từ nội dung, không theo mã tin"),
        ("Lịch sử thường ngắn", "Sở thích tính từ tin đã đọc, không theo mã người dùng; cổng η")]
for i, (head, body) in enumerate(cols):
    x = 0.5 + i * 3.05
    card(s, x, 4.45, 2.85, 1.7, fill=PINK)
    tb(s, x + 0.2, 4.6, 2.45, 0.35, head, size=15, bold=True, color=RED)
    tb(s, x + 0.2, 5.05, 2.45, 1.25, [[("Hệ quả: ", {"bold": True, "color": TEXT}), (body, {})]], size=13, color=MUTED)
new["data"] = s

# Giao thức đánh giá
s = content("Giao thức đánh giá",
            "Dev là một ngày, được chia theo thời gian. Nửa đầu dùng để chọn checkpoint, nửa sau chỉ dùng để báo cáo, "
            "nên số liệu báo cáo không bị chọn trên chính tập đánh giá. Mỗi cấu hình chạy 3 seed, và so sánh hai mô "
            "hình bằng paired bootstrap.")
tb(s, 0.5, 1.0, 9.0, 0.35, "TẬP DEV NGÀY 15/11/2019, CHIA THEO THỜI GIAN", size=12, bold=True, color=RED)
card(s, 0.5, 1.45, 4.4, 1.3, fill=GREY)
tb(s, 0.7, 1.6, 4.0, 0.4, "Phần chọn (nửa đầu)", size=16, bold=True)
tb(s, 0.7, 2.05, 4.0, 0.6, "chọn checkpoint và cấu hình", size=14, color=MUTED)
card(s, 5.1, 1.45, 4.4, 1.3, fill=PINK)
tb(s, 5.3, 1.6, 4.0, 0.4, "Phần báo cáo (nửa sau)", size=16, bold=True, color=RED)
tb(s, 5.3, 2.05, 4.0, 0.6, "188.235 lượt, chỉ dùng để tính số liệu", size=14, color=MUTED)
arrow(s, 4.9, 2.1, 5.1, 2.1)
blocks = [("4 độ đo xếp hạng", "AUC, MRR, nDCG@5, nDCG@10 trên toàn bộ tin ứng viên của mỗi lượt"),
          ("3 seed", "hệ thống chính trên MIND-large; báo cáo trung bình ± độ lệch chuẩn"),
          ("Ablation", "12 biến thể × 2 seed trên MIND-small, khoảng tin cậy 95% bằng paired bootstrap")]
for i, (head, body) in enumerate(blocks):
    y = 3.15 + i * 1.12
    badge(s, 0.6, y + 0.12, str(i + 1))
    tb(s, 1.25, y + 0.1, 2.6, 0.45, head, size=16, bold=True)
    tb(s, 3.9, y + 0.1, 5.6, 0.85, body, size=14, color=MUTED)
new["protocol"] = s

# Kết quả chính
s = content("Kết quả chính",
            "Trên phần báo cáo của dev, hệ thống đạt AUC 71,71 với độ lệch giữa 3 seed chỉ 0,02. Tập test của MIND giấu "
            "nhãn, nên chỉ cấu hình không dùng click được nộp lên bảng xếp hạng: 70,15, cao hơn NRMS 2,39 điểm.")
card(s, 0.5, 1.05, 3.6, 2.35, fill=PINK)
tb(s, 0.7, 1.2, 3.2, 0.3, "AUC, PHẦN BÁO CÁO CỦA DEV", size=11, bold=True, color=RED)
tb(s, 0.7, 1.55, 3.2, 0.9, "71,71", size=54, bold=True, color=RED)
tb(s, 0.7, 2.5, 3.2, 0.8, "± 0,02 qua 3 seed\nngười dùng cũ 72,01 · mới 69,80", size=13, color=MUTED)
for i, (v, lab) in enumerate((("35,66", "MRR"), ("39,63", "nDCG@5"), ("45,77", "nDCG@10"))):
    y = 3.6 + i * 0.95
    card(s, 0.5, y, 3.6, 0.8, fill=GREY)
    tb(s, 0.7, y + 0.17, 1.6, 0.45, v, size=22, bold=True)
    tb(s, 2.3, y + 0.25, 1.7, 0.4, lab, size=14, color=MUTED)
names = ["LibFM", "DKN", "NPA", "NAML", "LSTUR", "NRMS", "Đề xuất (không click)"]
vals = [59.93, 64.60, 66.69, 66.86, 67.73, 67.76, 70.15]
bar_chart(s, 4.35, 1.0, 5.25, 4.55, names, vals, [f"{v:.2f}".replace(".", ",") for v in vals],
          [BORDER] * 6 + [RED2], "AUC trên tập test của MIND", max_v=74, min_v=50)
tb(s, 4.45, 5.65, 5.1, 0.7, "Mốc so sánh từ slide bài giảng L9. Bản có click chỉ đánh giá được trên dev vì test giấu nhãn.",
   size=11, color=MUTED, italic=True)
new["main"] = s

# Người dùng mới
s = content("Người dùng ít lịch sử",
            "AUC tăng nhanh theo độ dài lịch sử trong khoảng 20 tin đầu rồi gần như không đổi. Cổng η tự học được quy "
            "luật: người càng ít lịch sử thì điểm càng dựa vào độ phổ biến. Không ai đặt tay quy luật này.")
for i, (img, head, body) in enumerate((
        ("hinh_4_1_auc_theo_lich_su.png", "62,20 → 73,87", "AUC khi lịch sử rỗng so với khi có từ 50 tin"),
        ("hinh_5_2_cong_eta.png", "η: 0,92 → 0,54", "người ít lịch sử dựa vào độ phổ biến nhiều hơn"))):
    x = 0.45 + i * 4.65
    picture(s, img, x, 1.0, 4.45, 3.45)
    card(s, x, 4.7, 4.45, 1.55, fill=PINK)
    tb(s, x + 0.2, 4.85, 4.05, 0.5, head, size=24, bold=True, color=RED)
    tb(s, x + 0.2, 5.45, 4.05, 0.7, body, size=14, color=MUTED)
new["cold"] = s

# Ablation
s = content("Ablation: thành phần nào có ích",
            "Bỏ từng thành phần và huấn luyện lại trên MIND-small. Số click là tín hiệu quan trọng nhất: bỏ đi mất "
            "gần 4 điểm. Học tương phản và đa sở thích có ích, chủ yếu với người có lịch sử ngắn. Các thành phần còn "
            "lại không tạo khác biệt có ý nghĩa thống kê.")
abl = [("Chỉ dùng số lần hiển thị", -3.88), ("Bỏ độ phổ biến", -3.87), ("Chỉ PLM + NRMS", -3.45),
       ("Bỏ học tương phản", -0.58), ("Một vector sở thích", -0.38), ("Chỉ dùng tiêu đề", -0.13),
       ("Bỏ độ giống tin vừa đọc", 0.00), ("Bỏ lọc cộng tác", 0.10), ("Bỏ embedding vị trí", 0.10),
       ("PLM đóng băng", 0.14), ("Bỏ chuyên mục, thực thể", 0.26)]
lab = [("+" if v > 0 else "") + f"{v:.2f}".replace(".", ",").replace("-", "−") for _, v in abl]
bar_chart(s, 0.35, 0.95, 5.85, 5.6, [n for n, _ in abl], [v for _, v in abl], lab,
          [RED2 if v <= -0.3 else BORDER for _, v in abl], "Chênh lệch AUC khi bỏ thành phần (MIND-small)",
          max_v=1.2, min_v=-4.6)
pts = [("Số click quan trọng nhất", "bỏ đi mất 3,9 điểm; với tin ≤ 3 giờ tuổi mất 7,6 điểm"),
       ("Học tương phản, đa sở thích", "có ý nghĩa thống kê, giúp chủ yếu người có 1 đến 4 tin lịch sử"),
       ("Phần còn lại", "nằm trong sai số giữa các seed")]
for i, (head, body) in enumerate(pts):
    y = 1.1 + i * 1.75
    card(s, 6.4, y, 3.2, 1.55, fill=PINK if i < 2 else GREY)
    tb(s, 6.6, y + 0.15, 2.8, 0.5, head, size=14, bold=True, color=RED if i < 2 else TEXT)
    tb(s, 6.6, y + 0.7, 2.8, 0.8, body, size=13, color=MUTED)
new["ablation"] = s

# Tin mới, theo giờ
s = content("Tin mới và luồng tin trong ngày",
            "Từ 16 đến 19 giờ có đợt tin mới, tới 22% số click rơi vào tin chưa quá 3 giờ tuổi. AUC không giảm trong "
            "các giờ này. Tin vừa xuất hiện được xếp hạng tốt nhờ số click của vài giờ gần nhất: bỏ số click thì AUC "
            "với nhóm tin này giảm 7,62 điểm.")
picture(s, "hinh_5_1_theo_gio.png", 0.45, 1.0, 5.6, 3.6)
tb(s, 0.5, 4.85, 5.5, 1.4, "Từ 16 đến 19 giờ, tới 22% số click rơi vào tin chưa quá 3 giờ tuổi, nhưng AUC trong các giờ này không giảm.", size=14, color=MUTED)
stat(s, 6.3, 1.0, 3.25, "74,62", "AUC với tin được click chưa quá 3 giờ tuổi")
stat(s, 6.3, 2.6, 3.25, "−7,62", "AUC với tin ≤ 3 giờ khi bỏ số click (ablation)")
stat(s, 6.3, 4.15, 3.25, "72,09 / 71,67", "AUC giờ có đợt tin mới / giờ bình thường", value_size=24)
new["fresh"] = s

# Sở thích ngắn hạn
s = content("Sở thích ngắn hạn trên MIND",
            "Embedding vị trí làm đúng việc của nó: tin đọc gần nhất nhận 6,4% attention thay vì 2%. Nhưng trên MIND, "
            "tin cuối của lịch sử lại dự báo click kém nhất, vì trường History là ảnh chụp từ các tuần trước và không "
            "được cập nhật trong tuần. Vì vậy embedding vị trí không cải thiện kết quả.")
picture(s, "hinh_5_3_so_thich_ngan_han.png", 0.4, 1.0, 9.2, 3.4)
for i, (head, body) in enumerate((
        ("Cơ chế đúng", "embedding vị trí nâng attention của tin đọc gần nhất từ 2,0% lên 6,4%"),
        ("Dữ liệu không ủng hộ", "tin cuối lịch sử dự báo click kém nhất (AUC 55,2); bỏ embedding vị trí không làm AUC giảm"))):
    x = 0.5 + i * 4.6
    card(s, x, 4.65, 4.4, 1.75, fill=PINK if i == 0 else GREY)
    tb(s, x + 0.2, 4.8, 4.0, 0.4, head, size=15, bold=True, color=RED if i == 0 else TEXT)
    tb(s, x + 0.2, 5.25, 4.0, 1.1, body, size=13, color=MUTED)
new["short"] = s

# Ngoài độ chính xác
s = content("Ngoài độ chính xác và chi phí",
            "Ngoài AUC, nhóm đo cả danh sách 5 tin đầu. Hai người cùng giờ chỉ trùng khoảng 8% danh sách. Độ phổ biến "
            "của tin được gợi ý gần bằng tin người đọc thật sự click, nên danh sách không lệch về tin hot. Mỗi lượt "
            "gợi ý mất khoảng 1 ms trên CPU.")
tiles = [("0,92", "mức cá nhân hoá: hai người cùng giờ chỉ trùng 8% danh sách"),
         ("9,38 / 9,51", "độ phổ biến của tin được gợi ý / tin thật sự được click"),
         ("≈ 3 / 5", "số chuyên mục khác nhau trong 5 tin đầu"),
         ("1,03 ms", "mỗi lượt gợi ý trên CPU; mã hoá một tin mới 92,7 ms")]
for i, (v, labl) in enumerate(tiles):
    x = 0.5 + (i % 2) * 4.6
    y = 1.1 + (i // 2) * 2.55
    card(s, x, y, 4.4, 2.25, fill=PINK if i != 2 else GREY)
    tb(s, x + 0.3, y + 0.3, 3.8, 0.8, v, size=36, bold=True, color=RED if i != 2 else TEXT)
    tb(s, x + 0.3, y + 1.25, 3.8, 0.85, labl, size=14, color=MUTED)
new["beyond"] = s

# Luồng xử lý demo
s = content("Luồng xử lý một yêu cầu gợi ý",
            "Demo gợi ý trên bài báo mới lấy từ RSS của 13 nguồn. Mỗi yêu cầu: chọn khoảng 1.500 ứng viên từ các tin "
            "còn sống, mô hình chấm điểm, bỏ tin trùng, rồi trả về ba mục. Bài mới chưa có người đọc thật, nên lượt "
            "đọc dùng log mô phỏng của 2.000 người dùng MIND.")
steps = [("Kho tin mới", "RSS 13 nguồn,\ntin ≤ 72 giờ"), ("Chọn ứng viên", "4 nguồn,\n~1.500 tin"),
         ("Mô hình", "chấm điểm\ntừng tin"), ("Lọc tin trùng", "cosine > 0,96")]
for i, (head, body) in enumerate(steps):
    x = 0.45 + i * 2.35
    card(s, x, 1.15, 2.0, 1.6, fill=PINK if i == 2 else GREY, line=RED2 if i == 2 else None)
    tb(s, x + 0.12, 1.3, 1.76, 0.4, head, size=15, bold=True, color=RED if i == 2 else TEXT, align=PP_ALIGN.CENTER)
    tb(s, x + 0.12, 1.8, 1.76, 0.85, body, size=13, color=MUTED, align=PP_ALIGN.CENTER)
    if i < 3:
        arrow(s, x + 2.0, 1.95, x + 2.35, 1.95)
tb(s, 0.5, 3.05, 9.0, 0.35, "BA MỤC GỢI Ý", size=12, bold=True, color=RED)
outs = [("Dành cho bạn", "10 tin theo điểm mô hình, kèm điểm và lý do “Vì bạn đã đọc”"),
        ("Khám phá", "5 tin được đọc nhiều nhất trong 24 giờ"),
        ("Từ người đọc giống bạn", "5 tin từ lọc cộng tác theo người dùng (50 người giống nhất)")]
for i, (head, body) in enumerate(outs):
    x = 0.5 + i * 3.05
    card(s, x, 3.45, 2.85, 1.9, fill=PINK if i == 0 else GREY)
    badge(s, x + 0.2, 3.62, str(i + 1))
    tb(s, x + 0.75, 3.66, 2.0, 0.4, head, size=14, bold=True)
    tb(s, x + 0.2, 4.2, 2.45, 1.05, body, size=13, color=MUTED)
tb(s, 0.5, 5.6, 9.0, 0.7, [[("Mô phỏng: ", {"bold": True, "color": TEXT}),
                            ("lượt đọc bài mới sinh từ 2.000 người dùng MIND thật (tỉ lệ click 4,07%); "
                             "mô hình xếp hạng không dùng số liệu mô phỏng.", {})]], size=13, color=MUTED)
new["pipeline"] = s


def demo_slide(title, img, callouts, notes):
    s = content(title, notes)
    picture(s, img, 0.4, 0.95, 6.35, 5.55)
    for i, (head, body) in enumerate(callouts):
        y = 1.0 + i * 1.4
        card(s, 6.95, y, 2.65, 1.25, fill=PINK if i == 0 else GREY)
        tb(s, 7.1, y + 0.1, 2.35, 0.35, head, size=13, bold=True, color=RED if i == 0 else TEXT)
        tb(s, 7.1, y + 0.47, 2.35, 0.75, body, size=12, color=MUTED)
    return s


new["demo1"] = demo_slide(
    "Demo: mục Dành cho bạn", "hinh_6_2_doc_tin.png",
    [("Sở thích hình thành ngay", "sau 5 tin NBA, các tin đầu đều là tin NBA"),
     ("Điểm của mô hình", "tin đầu được 2,10 điểm; ▲ là tin vừa lên hạng"),
     ("Lý do gợi ý", "“Vì bạn đã đọc”: tin trong lịch sử có attention cao nhất"),
     ("Nguồn ứng viên", "hợp sở thích, đang nổi, đọc cùng, mới nhất")],
    "Người dùng mới đọc 5 tin NBA. Ngay sau đó mục Dành cho bạn toàn tin NBA, mỗi tin có điểm của mô hình, "
    "lý do là tin đã đọc có attention cao nhất, và nguồn ứng viên đã đưa tin vào danh sách.")
new["demo2"] = demo_slide(
    "Demo: Khám phá và lọc cộng tác", "hinh_6_3_kham_pha_loc_cong_tac.png",
    [("Khám phá", "tin được đọc nhiều nhất 24 giờ, giống nhau với mọi người"),
     ("Lọc cộng tác", "tin mà người đọc giống bạn đã đọc"),
     ("Ra ngoài sở thích", "fan NBA được gợi ý tin xe, bóng đá nữ: 5 đến 6 trong 50 người giống nhất đã đọc"),
     ("Gắn nhãn mô phỏng", "mọi số liệu lượt đọc mô phỏng đều được ghi rõ")],
    "Với hồ sơ fan NBA, mục Khám phá giống mọi người. Mục lọc cộng tác đưa ra tin ngoài bóng rổ như tin xe và bóng "
    "đá nữ, vì nhiều người đọc giống đã đọc chúng. Lọc cộng tác không cần tin được gợi ý giống tin đã đọc.")

# Kết luận
s = content("Kết luận",
            "Hệ thống đạt AUC 71,71, số click thời gian thực là tín hiệu quan trọng nhất, và có đủ các tầng của một hệ "
            "gợi ý thật. Hạn chế lớn nhất nằm ở dữ liệu: MIND chỉ có một tuần, History không cập nhật trong tuần, và "
            "demo chưa có người dùng thật.")
tb(s, 0.5, 1.0, 4.3, 0.35, "ĐẠT ĐƯỢC", size=12, bold=True, color=RED)
done = ["AUC 71,71 ± 0,02 trên dev; bản không click 70,15 trên test, hơn NRMS 2,39 điểm",
        "Số click học trong mạng qua cổng η: tín hiệu quan trọng nhất",
        "Tin mới xếp hạng tốt (AUC 74,62 với tin ≤ 3 giờ)",
        "Đủ tầng: chọn ứng viên, xếp hạng, lọc tin trùng, demo trên bài báo mới"]
for i, t in enumerate(done):
    y = 1.45 + i * 1.22
    card(s, 0.5, y, 4.3, 1.08, fill=PINK)
    tb(s, 0.7, y + 0.14, 3.9, 0.85, t, size=13)
tb(s, 5.2, 1.0, 4.3, 0.35, "HẠN CHẾ VÀ HƯỚNG PHÁT TRIỂN", size=12, bold=True, color=RED)
todo = ["MIND chỉ một tuần; History không cập nhật nên chưa kiểm chứng được sở thích ngắn hạn",
        "Lọc cộng tác hầu như không kích hoạt; 32 sở thích được trộn gần như đều",
        "Demo dùng lượt đọc mô phỏng; cần log thật và thử nghiệm A/B",
        "Hướng tiếp: huấn luyện lại định kỳ, bandit cho tin mới, giảm điểm tin đã bỏ qua"]
for i, t in enumerate(todo):
    y = 1.45 + i * 1.22
    card(s, 5.2, y, 4.3, 1.08, fill=GREY)
    tb(s, 5.4, y + 0.14, 3.9, 0.85, t, size=13)
new["end"] = s

# phân đoạn
sec = {
    "s4": section("04", "KẾT QUẢ", "Đánh giá offline trên MIND", "Phần 4: kết quả đánh giá offline."),
    "s5": section("05", "HỆ THỐNG VÀ DEMO", "Gợi ý trên bài báo mới lấy từ RSS", "Phần 5: hệ thống phục vụ và demo."),
}

# ----------------------------------------------------------------------------- thứ tự cuối
order = (orig[0:8] + [new["data"]] + orig[8:15] + [new["protocol"], sec["s4"], new["main"], new["cold"],
         new["ablation"], new["fresh"], new["short"], new["beyond"], sec["s5"], new["pipeline"], new["demo1"],
         new["demo2"], new["end"], orig[16], orig[17]])
sld_list = prs.slides._sldIdLst
ids = {id(sl): el for sl, el in zip(prs.slides, list(sld_list))}
keep = [ids[id(sl)] for sl in order]
for el in list(sld_list):
    sld_list.remove(el)
    if el not in keep:
        prs.part.drop_rel(el.rId)              # slide "Đánh giá và sản phẩm" của đề xuất
for el in keep:
    sld_list.append(el)

prs.save(OUT)
print("đã ghi", OUT, "—", len(keep), "slide")
