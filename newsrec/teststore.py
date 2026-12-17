"""Kho tin của tập test MIND-large cho demo: những tin chỉ xuất hiện trong tuần test (mô hình chưa có vector của chúng).

MIND không ghi giờ đăng của tin. Ở đây dùng lần hiển thị đầu tiên của tin trong tập test làm giờ đăng; chỉ lấy các tin
có lần hiển thị đầu tiên trong HOURS giờ cuối của tuần test, vì ở những ngày đầu của tuần, tin cũ lần đầu xuất hiện
trong test sẽ bị tính nhầm thành tin mới. Tin cũ hơn thế cũng đã hết "sống" (WINDOW giờ) khi demo dịch thời gian về hiện tại.

Mỗi bài có cùng cấu trúc với bài crawl từ RSS (xem newsrec/crawl.py) và thêm "corpus": "mind_test", để demo dịch giờ đăng
của kho này riêng, độc lập với kho RSS. MIND không có ảnh, và link của bài đã không còn mở được nên "url" để trống.

Chạy (cần MINDlarge_test giải nén ra behaviors.tsv và news.tsv; xem scripts/download_mind.py):
    python -m newsrec.teststore --raw data/raw/mind_large/test --out data/test_store
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path

CORPUS = "mind_test"
SOURCE = "MIND test"
HOURS = 96  # bằng simulate.HOURS: khoảng thời gian demo mô phỏng lượt đọc
TIME_FORMAT = "%m/%d/%Y %I:%M:%S %p"


def first_shown(behaviors_path):
    """({news_id: giờ hiển thị đầu tiên (giây, coi giờ trong file là UTC)}, giờ của lượt hiển thị cuối cùng)."""
    first, parsed, last = {}, {}, 0.0
    with open(behaviors_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 5:
                continue
            stamp = parts[2]
            t = parsed.get(stamp)
            if t is None:
                t = parsed[stamp] = datetime.strptime(stamp, TIME_FORMAT).replace(tzinfo=timezone.utc).timestamp()
            last = max(last, t)
            for token in parts[4].split():
                news_id = token.split("-")[0]  # tập test không có nhãn; bản có nhãn ghi "N123-1"
                if t < first.get(news_id, float("inf")):
                    first[news_id] = t
    return first, last


def read_news(news_path):
    with open(news_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 5:
                yield {"news_id": parts[0], "category": parts[1], "subcategory": parts[2], "title": parts[3],
                       "abstract": parts[4]}


def build(raw_dir, known_ids, hours=HOURS):
    """Danh sách bài của kho tin test. known_ids: các tin đã có trong dữ liệu đã xử lý (bỏ ra, vì đã có vector)."""
    raw = Path(raw_dir)
    first, last = first_shown(raw / "behaviors.tsv")
    start = last - hours * 3600
    out = []
    for news in read_news(raw / "news.tsv"):
        t = first.get(news["news_id"])
        if t is None or t < start or news["news_id"] in known_ids or not news["title"]:
            continue
        out.append({**news, "url": "", "published": t, "source": SOURCE, "image": None, "section": [], "tags": [],
                    "corpus": CORPUS})
    return sorted(out, key=lambda a: -a["published"])


def main():
    from newsrec.crawl import save_articles
    from newsrec.data import MindData

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw", default="data/raw/mind_large/test", help="thư mục có behaviors.tsv và news.tsv của tập test")
    parser.add_argument("--data", default="data/processed/mind_large", help="dữ liệu đã xử lý (để biết tin nào đã có vector)")
    parser.add_argument("--out", default="data/test_store")
    parser.add_argument("--hours", type=int, default=HOURS, help="chỉ lấy tin xuất hiện lần đầu trong ngần này giờ cuối của tuần test")
    args = parser.parse_args()
    articles = build(args.raw, MindData(args.data).meta["news_index"], args.hours)
    save_articles(args.out, articles)
    span = (articles[-1]["published"], articles[0]["published"]) if articles else (0, 0)
    fmt = lambda t: datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M")  # noqa: E731
    print(f"{len(articles):,} tin chỉ có trong tập test, giờ đăng từ {fmt(span[0])} đến {fmt(span[1])} -> {args.out}")


if __name__ == "__main__":
    main()
