"""Chuyển báo cáo (markdown xuất từ Claude Doc) sang dự án LaTeX cho Overleaf (XeLaTeX)."""
import html
import re
import sys
from pathlib import Path

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])

FIGS = {
    "2.1": "hinh_2_1_du_lieu", "3.1": "hinh_3_1_kien_truc", "3.2": "hinh_3_2_quy_trinh",
    "4.1": "hinh_4_1_auc_theo_lich_su", "4.2": "hinh_4_2_ablation_theo_nhom", "5.1": "hinh_5_1_theo_gio",
    "5.2": "hinh_5_2_cong_eta", "5.3": "hinh_5_3_so_thich_ngan_han", "6.1": "hinh_6_1_nguoi_dung_moi",
    "6.2": "hinh_6_2_doc_tin", "6.3": "hinh_6_3_kham_pha_loc_cong_tac", "6.4": "hinh_6_4_nguoi_dung_mind",
}
# hình chụp màn hình demo cao, thu nhỏ để không chiếm cả trang
FIG_WIDTH = {"6.1": 0.8, "6.2": 0.8, "6.3": 0.8, "6.4": 0.8, "5.2": 0.7, "4.1": 0.7}

SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}",
           "^": r"\textasciicircum{}", "\\": r"\textbackslash{}", "_": r"\_"}


# ký hiệu ngoài bảng mã tiếng Việt: viết bằng lệnh toán để chạy được cả pdfLaTeX lẫn XeLaTeX
SYMBOLS = {"η": r"\eta", "λ": r"\lambda", "β": r"\beta", "α": r"\alpha", "σ": r"\sigma", "τ": r"\tau",
           "∈": r"\in", "√": r"\surd", "±": r"\pm", "−": "-", "·": r"\cdot", "ᵀ": r"^{\top}", "₁": "_1",
           "₂": "_2", "⁺": "^{+}", "⁻": "^{-}", "′": "'", "″": "''", "𝟙": r"\mathbf{1}", "▲": r"\blacktriangle",
           "ŷ": r"\hat{y}", "ū": r"\bar{u}", "≤": r"\le", "≥": r"\ge", "×": r"\times", "→": r"\to"}


def symbols(text):
    return "".join(r"\ensuremath{" + SYMBOLS[ch] + "}" if ch in SYMBOLS else ch for ch in text)


def latex_escape(s):
    return "".join(SPECIAL.get(ch, ch) for ch in s)


def inline(text):
    text = html.unescape(text).replace("\u200b", "")
    keep = []

    def protect(latex):
        keep.append(latex)
        return f"\x00{len(keep) - 1}\x00"

    # ký hiệu toán ngắn trong câu: u\_c, N\_20, s\_cf ... và R^d
    text = re.sub(r"\bR\^d\b", lambda m: protect(r"$\mathbb{R}^d$"), text)
    text = re.sub(r"(?<![A-Za-z0-9\\])([A-Za-z]{1,2})\\?_(\{?[A-Za-z0-9]{1,7}\}?)(?![A-Za-z0-9_]|\.[A-Za-z])",
                  lambda m: protect(f"${m.group(1)}_{{{m.group(2).strip('{}')}}}$"), text)
    text = re.sub(r"\\([\[\]_*`#|\\-])", r"\1", text)  # bỏ escape của markdown
    text = re.sub(r"`([^`]+)`", lambda m: protect(r"\texttt{" + latex_escape(m.group(1)) + "}"), text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)",
                  lambda m: protect(r"\href{" + m.group(2).replace("%", r"\%").replace("#", r"\#") + "}{"
                                    + latex_escape(m.group(1)) + "}"), text)
    text = symbols(latex_escape(text))
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\textit{\1}", text)
    text = re.sub(r'"([^"]+)"', "“\\1”", text)
    return re.sub(r"\x00(\d+)\x00", lambda m: keep[int(m.group(1))], text)


def table(rows):
    cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    head, body = cells[0], [r for r in cells[2:]]
    n = len(head)
    # độ rộng cột theo độ dài chữ trung bình, tối thiểu 0,5 lần cột trung bình
    lens = [max(4, sum(len(r[i]) if i < len(r) else 0 for r in cells) / len(cells)) for i in range(n)]
    total = sum(lens)
    w = [min(2.4, max(0.7, n * x / total)) for x in lens]
    w = [x * n / sum(w) for x in w]
    spec = "".join(f">{{\\hsize={x:.2f}\\hsize\\raggedright\\arraybackslash}}X" for x in w)
    out = [r"\begin{center}\small", rf"\begin{{tabularx}}{{\linewidth}}{{{spec}}}", r"\toprule"]
    out.append(" & ".join(r"\textbf{" + inline(c) + "}" for c in head) + r" \\")
    out.append(r"\midrule")
    for r in body:
        r = r + [""] * (n - len(r))
        out.append(" & ".join(inline(c) for c in r[:n]) + r" \\")
    out += [r"\bottomrule", r"\end{tabularx}", r"\end{center}"]
    return "\n".join(out)


def equation(lines):
    body = "\n".join(lines).strip()
    body = body.replace(r"\mathbb{1}", r"\mathbf{1}")
    m = re.search(r"\\qquad\s*\((\d+\.\d+)\)\s*$", body)
    if m:
        body = body[: m.start()].rstrip() + rf" \tag{{{m.group(1)}}}"
    return "\\begin{equation*}\n" + body + "\n\\end{equation*}"


def convert(md):
    lines = md.splitlines()
    out, i, in_refs = [], 0, False
    para = []

    def flush():
        if para:
            out.append(inline(" ".join(para)))
            out.append("")
            para.clear()

    while i < len(lines):
        line = lines[i].rstrip()
        if line.startswith("# "):  # tiêu đề tài liệu: đã có trang bìa
            i += 1
            continue
        if line.startswith("Học phần: Hệ gợi ý (IT4613)"):
            i += 1
            continue
        if line.startswith("```"):
            flush()
            j = i + 1
            while not lines[j].startswith("```"):
                j += 1
            out.append(equation(lines[i + 1:j]))
            out.append("")
            i = j + 1
            continue
        m = re.match(r"^(#{2,4}) (.*)$", line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            num = re.match(r"^([A-Z]|\d+(\.\d+)*)\s+(.*)$", title)
            name = num.group(3) if num and not title.startswith(("Siêu",)) else title
            if level == 2:
                if num:
                    out.append(r"\chapter{" + inline(name) + "}")
                elif title == "Phụ lục":
                    out.append(r"\appendix" + "\n" + r"\chapter{Phụ lục}")
                elif title == "Tài liệu tham khảo":
                    in_refs = True
                    out.append(r"\chapter*{Tài liệu tham khảo}" + "\n"
                               + r"\addcontentsline{toc}{chapter}{Tài liệu tham khảo}")
                else:
                    out.append(r"\chapter*{" + inline(title) + "}\n"
                               + r"\addcontentsline{toc}{chapter}{" + inline(title) + "}")
            elif level == 3:
                out.append(r"\section{" + inline(name) + "}")
            else:
                out.append(r"\subsection{" + inline(name) + "}")
            if level == 2 and title.startswith(("Siêu", "Phụ lục")) is False and not num:
                pass
            out.append("")
            i += 1
            continue
        if line.startswith("&#91;image:") or line.startswith("[image:"):
            flush()
            key = re.search(r"Hình (\d+\.\d+)", line).group(1)
            j = i + 1
            while not lines[j].strip():
                j += 1
            cap = lines[j].strip().strip("*")
            cap = re.sub(r"^Hình \d+\.\d+:\s*", "", cap)
            width = FIG_WIDTH.get(key, 1.0)
            out.append("\\begin{figure}[H]\n\\centering\n"
                       f"\\includegraphics[width={width}\\linewidth]{{figures/{FIGS[key]}}}\n"
                       f"\\caption{{{inline(cap)}}}\n\\label{{fig:{key}}}\n\\end{{figure}}")
            out.append("")
            i = j + 1
            continue
        if line.startswith("|"):
            flush()
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out.append(table(lines[i:j]))
            out.append("")
            i = j
            continue
        if re.match(r"^(- |\d+\. )", line):
            flush()
            ordered = not line.startswith("- ")
            env = "enumerate" if ordered else "itemize"
            opt = "[label={[\\arabic*]}, leftmargin=*]" if in_refs else ""
            items, j = [], i
            while j < len(lines) and re.match(r"^(- |\d+\. )", lines[j]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[j]))
                j += 1
            out.append(f"\\begin{{{env}}}{opt}")
            out += [r"\item " + inline(t) for t in items]
            out.append(f"\\end{{{env}}}")
            out.append("")
            i = j
            continue
        if not line.strip():
            flush()
            i += 1
            continue
        para.append(line.strip())
        i += 1
    flush()
    return "\n".join(out)


body = convert(SRC.read_text(encoding="utf-8"))
(OUT / "noi-dung.tex").write_text(body + "\n", encoding="utf-8")
print("ok", len(body))
