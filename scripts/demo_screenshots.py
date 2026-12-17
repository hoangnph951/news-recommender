"""Chụp các hình 6.1 đến 6.5 của báo cáo trên một server demo đang chạy.

Cần playwright (pip install playwright) và trình duyệt Edge có sẵn trên Windows (hoặc đổi CHANNEL thành "chrome").
Nên chạy server với file lượt đọc tạm để không ghi vào data/feedback.db, và chỉ rõ thư mục kho tin RSS và kho tin tập test
(mặc định chúng nằm cạnh file lượt đọc), ví dụ (PowerShell):

    $env:NEWSREC_FEEDBACK = "$env:TEMP\\demo\\feedback.db"; $env:NEWSREC_CRAWL = "data\\crawled"
    $env:NEWSREC_TEST = "data\\test_store"
    uvicorn app.main:app --port 8765
    python scripts/demo_screenshots.py --url http://127.0.0.1:8765

Hình 6.1: người dùng mới (chưa có gợi ý riêng, mục Khám phá). Hình 6.2: người dùng mới sau khi đọc 5 tin NBA.
Hình 6.3: hồ sơ mẫu "Fan bóng rổ NBA", hai mục Khám phá và lọc cộng tác. Hình 6.4: người dùng MIND có lịch sử dài.
Hình 6.5: trang kết quả thực nghiệm.
"""
import argparse
import json
import urllib.request
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright

CHANNEL = "msedge"
WIDTH, HEIGHT = 1440, 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--out", default="docs/figures")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    # 5 tin bóng rổ (NBA) còn sống mà mô hình xếp cao nhất cho hồ sơ mẫu NBA: người dùng mới sẽ "đọc" các tin này
    suggested = json.loads(urllib.request.urlopen(args.url + "/api/recommend?user_id=demo:nba&k=30", timeout=120).read())
    nba = [i["news_id"] for i in suggested["items"] if i["subcategory"] == "basketball_nba"][:5]
    if len(nba) < 5:
        raise SystemExit(f"chỉ tìm được {len(nba)} tin bóng rổ trong gợi ý của hồ sơ NBA")

    with sync_playwright() as p:
        browser = p.chromium.launch(channel=CHANNEL, headless=True)
        page = browser.new_context(viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=1.25).new_page()

        def settle(ms=1500):
            page.wait_for_load_state("networkidle")
            page.wait_for_timeout(ms)

        def choose(user):
            page.select_option("#user", user)
            settle()

        def scroll_to(selector=None):
            page.evaluate("(s) => window.scrollTo(0, s ? document.querySelector(s).getBoundingClientRect().top"
                          " + window.scrollY - 84 : 0)", selector)
            page.wait_for_timeout(500)

        def shot(name, clip_height=1250):
            page.add_style_tag(content=".toast{display:none!important}")
            page.screenshot(path=str(out / name), clip={"x": 0, "y": 0, "width": WIDTH, "height": clip_height})
            print("->", out / name)

        page.goto(args.url)
        settle(3000)
        page.request.delete(args.url + "/api/history?user_id=__new__")
        choose("demo:nba")
        choose("__new__")
        scroll_to()
        shot("hinh_6_1_nguoi_dung_moi.png")

        for news_id in nba:  # người dùng mới đọc 5 tin NBA
            page.evaluate("(id) => read(id)", news_id)
            settle(1800)
        scroll_to(".feed-head")
        shot("hinh_6_2_doc_tin.png")

        choose("demo:nba")
        scroll_to(".side-lists")
        shot("hinh_6_3_kham_pha_loc_cong_tac.png", 900)

        page.select_option("#user", index=5)  # người dùng MIND đầu tiên (sau người dùng mới và 4 hồ sơ mẫu)
        settle(2500)
        scroll_to(".feed-head")
        shot("hinh_6_4_nguoi_dung_mind.png")

        page.goto(args.url + "/results")
        settle(2000)
        full = out / "hinh_6_5_ket_qua.png"
        page.screenshot(path=str(full), full_page=True)
        Image.open(full).convert("RGB").crop((300, 80, 1500, 1515)).save(full, optimize=True)
        print("->", full)

        page.request.delete(args.url + "/api/history?user_id=__new__")
        browser.close()


if __name__ == "__main__":
    main()
