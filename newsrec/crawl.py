"""Lấy tin mới từ RSS công khai của các báo tiếng Anh, để demo gợi ý trên bài chưa hề có trong MIND.

Bước 1, RSS: tiêu đề, tóm tắt, ảnh đại diện, link, giờ đăng và thẻ <category> của từng bài.
Bước 2, trang bài báo (chỉ đọc phần đầu trang, không lấy nội dung): thẻ meta article:section, article:tag, keywords,
news_keywords và JSON-LD articleSection / keywords mà toà soạn tự gắn; og:description làm tóm tắt khi RSS không có.
Thẻ của trang và của RSS được đổi sang chuyên mục và chuyên mục con theo cách gọi của MIND (news encoder dùng hai thông
tin này); bài không có thẻ nào khớp thì dùng nhãn của nguồn cấp. Một số báo chặn tải trang tự động (BBC, NY Times);
khi đó chỉ còn bước 1. Mô hình huấn luyện trên MIND tiếng Anh nên chỉ lấy báo tiếng Anh.

Chạy (demo cũng có nút "Lấy tin mới" làm việc tương tự):
    python -m newsrec.crawl --out data/crawled
"""
import argparse
import hashlib
import html
import json
import re
import time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# (tên nguồn, địa chỉ RSS, chuyên mục, chuyên mục con)
FEEDS = [
    ("BBC", "https://feeds.bbci.co.uk/news/world/rss.xml", "news", "newsworld"),
    ("BBC", "https://feeds.bbci.co.uk/news/technology/rss.xml", "news", "newsscienceandtechnology"),
    ("NPR", "https://feeds.npr.org/1001/rss.xml", "news", "newsus"),
    ("NPR", "https://feeds.npr.org/1019/rss.xml", "news", "newsscienceandtechnology"),
    ("CBS News", "https://www.cbsnews.com/latest/rss/us", "news", "newsus"),
    ("CBS News", "https://www.cbsnews.com/latest/rss/politics", "news", "newspolitics"),
    ("ABC News", "https://abcnews.go.com/abcnews/usheadlines", "news", "newsus"),
    ("The Guardian", "https://www.theguardian.com/us-news/rss", "news", "newsus"),
    ("ESPN", "https://www.espn.com/espn/rss/nfl/news", "sports", "football_nfl"),
    ("ESPN", "https://www.espn.com/espn/rss/nba/news", "sports", "basketball_nba"),
    ("ESPN", "https://www.espn.com/espn/rss/soccer/news", "sports", "more_sports"),
    ("CBS Sports", "https://www.cbssports.com/rss/headlines/nfl/", "sports", "football_nfl"),
    ("CBS Sports", "https://www.cbssports.com/rss/headlines/nba/", "sports", "basketball_nba"),
    ("BBC Sport", "https://feeds.bbci.co.uk/sport/football/rss.xml", "sports", "more_sports"),
    ("CNBC", "https://www.cnbc.com/id/10001147/device/rss/rss.html", "finance", "finance-companies"),
    ("CNBC", "https://www.cnbc.com/id/10000664/device/rss/rss.html", "finance", "financenews"),
    ("NPR", "https://feeds.npr.org/1128/rss.xml", "health", "health-news"),
    ("NY Times", "https://rss.nytimes.com/services/xml/rss/nyt/Health.xml", "health", "medical"),
    ("The Guardian", "https://www.theguardian.com/travel/rss", "travel", "travelarticle"),
    ("The Guardian", "https://www.theguardian.com/food/rss", "foodanddrink", "newstrends"),
    ("The Guardian", "https://www.theguardian.com/film/rss", "movies", "movienews"),
    ("The Guardian", "https://www.theguardian.com/music/rss", "music", "musicnews"),
    ("The Guardian", "https://www.theguardian.com/tv-and-radio/rss", "tv", "tvnews"),
    ("The Guardian", "https://www.theguardian.com/lifeandstyle/rss", "lifestyle", "lifestylebuzz"),
    ("Variety", "https://variety.com/feed/", "entertainment", "entertainment-celebrity"),
    ("Car and Driver", "https://www.caranddriver.com/rss/all.xml/", "autos", "autosnews"),
    ("Motor1", "https://www.motor1.com/rss/news/all/", "autos", "autosnews"),
]

# Nhãn theo từng bài (thay vì nhãn chung của cả nguồn cấp): thẻ <category> của bài và phần đầu đường dẫn
# (ví dụ /nfl/..., /music/...) được đổi sang chuyên mục và chuyên mục con của MIND. Thứ tự ưu tiên: thẻ cụ thể
# (theo thứ tự trong bài), đường dẫn, thẻ chung chung (WEAK), cuối cùng mới dùng nhãn của nguồn cấp.
POLITICS, WORLD, CRIME = ("news", "newspolitics"), ("news", "newsworld"), ("news", "newscrime")
TECH, OPINION = ("news", "newsscienceandtechnology"), ("news", "newsopinion")
FINANCE, SPORTS = ("finance", "financenews"), ("sports", "more_sports")
HEALTH, MUSIC, FILM = ("health", "health-news"), ("music", "musicnews"), ("movies", "movienews")
TV, TRAVEL, AUTOS = ("tv", "tvnews"), ("travel", "travelarticle"), ("autos", "autosnews")
LIFESTYLE = ("lifestyle", "lifestylebuzz")
TOPICS = {
    **dict.fromkeys(("us politics", "politics", "donald trump", "trump administration", "us congress",
                     "united states politics and government", "politics and government", "elections", "election",
                     "white house", "congress", "supreme court"), POLITICS),
    **dict.fromkeys(("world news", "world", "middle east and north africa", "international", "europe", "asia",
                     "middle east", "africa", "ukraine", "china", "israel"), WORLD),
    **dict.fromkeys(("crime", "crime and criminals", "courts", "law", "shootings"), CRIME),
    **dict.fromkeys(("technology", "tech", "artificial intelligence (ai)", "artificial intelligence", "ai", "science",
                     "space", "climate", "climate crisis", "environment"), TECH),
    **dict.fromkeys(("commentisfree", "opinion"), OPINION),
    "weather": ("weather", "weathertopstories"),
    **dict.fromkeys(("business", "economics", "economy", "money", "banking", "business news"), FINANCE),
    **dict.fromkeys(("markets", "stock markets", "stocks", "investing", "earnings"), ("finance", "markets")),
    **dict.fromkeys(("personal finance", "your money"), ("finance", "personalfinance")),
    **dict.fromkeys(("real estate", "housing", "housing market"), ("finance", "finance-real-estate")),
    **dict.fromkeys(("companies", "retail", "media"), ("finance", "finance-companies")),
    **dict.fromkeys(("sport", "football", "college-sports", "olympics"), SPORTS),
    **dict.fromkeys(("soccer", "premier league", "champions league", "mls"), ("sports", "soccer")),
    "tennis": ("sports", "tennis"), "golf": ("sports", "golf"), "boxing": ("sports", "boxing"),
    **dict.fromkeys(("mma", "ufc"), ("sports", "mma")),
    **dict.fromkeys(("formula one", "formula 1", "f1", "nascar", "motor racing", "racing"), ("sports", "racing")),
    **dict.fromkeys(("college basketball", "ncaab"), ("sports", "basketball_ncaa")),
    **dict.fromkeys(("nfl", "american football"), ("sports", "football_nfl")),
    **dict.fromkeys(("nba", "basketball"), ("sports", "basketball_nba")),
    **dict.fromkeys(("mlb", "baseball"), ("sports", "baseball_mlb")),
    **dict.fromkeys(("nhl", "ice hockey"), ("sports", "icehockey_nhl")),
    **dict.fromkeys(("college-football", "college football", "ncaaf"), ("sports", "football_ncaa")),
    "health": HEALTH, "medicine and health": ("health", "medical"), "nutrition": ("health", "nutrition"),
    **dict.fromkeys(("fitness", "exercise"), ("health", "fitness")), "mental health": ("health", "wellness"),
    **dict.fromkeys(("music", "pop and rock", "classical music", "dance music", "hip-hop"), MUSIC),
    **dict.fromkeys(("film", "movies", "documentary films"), FILM),
    **dict.fromkeys(("television", "television & radio", "tv-and-radio", "tv"), TV),
    "books": ("entertainment", "entertainment-books"), "games": ("entertainment", "gaming"),
    "video games": ("entertainment", "gaming"), "celebrity": ("entertainment", "celebrity"),
    "travel": TRAVEL, "recipes": ("foodanddrink", "recipes"), "food": ("foodanddrink", "newstrends"),
    **dict.fromkeys(("cars", "motoring", "autos", "electric vehicles", "trucks", "suvs"), AUTOS),
    "fashion": ("lifestyle", "lifestylefashion"), "pets": ("lifestyle", "lifestylepets"),
    **dict.fromkeys(("royals", "royal family", "monarchy"), ("lifestyle", "lifestyleroyals")),
    **dict.fromkeys(("parenting", "family"), ("lifestyle", "lifestylefamily")),
    **dict.fromkeys(("restaurants", "drinks", "wine", "beer"), ("foodanddrink", "restaurantsandnews")),
    **dict.fromkeys(("streaming", "television news"), TV),
    **dict.fromkeys(("celebrities", "entertainment"), ("entertainment", "entertainment-celebrity")),
}
WEAK = {"life and style": LIFESTYLE, "lifeandstyle": LIFESTYLE}
NOT_ARTICLES = {"sounds", "iplayer", "bitesize"}  # BBC trộn trang âm thanh, iPlayer vào nguồn tin

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
MAX_BYTES = 8_000_000
PAGE_BYTES = 600_000  # trang bài báo: chỉ cần phần <head> có thẻ meta và JSON-LD
# Một số nguồn cấp trộn bài quảng cáo (mã khuyến mãi cá cược...) vào tin; không đưa vào demo
ADVERT = re.compile(r"promo code|bonus code|coupon|sportsbook promo|\bdeals? of the day\b", re.IGNORECASE)


def fetch_url(url, timeout=15, limit=MAX_BYTES):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(limit)


META_TAG = re.compile(r"<meta\s[^>]*>", re.IGNORECASE)
ATTR = re.compile(r"""([a-zA-Z:_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
LD_JSON = re.compile(r"<script[^>]+application/ld\+json[^>]*>(.*?)</script>", re.IGNORECASE | re.DOTALL)
SECTION_KEYS = ("article:section", "parsely-section", "section")
TAG_KEYS = ("article:tag", "keywords", "news_keywords", "parsely-tags", "sailthru.tags")


def _split(value):
    if isinstance(value, list):
        return [str(v) for v in value]
    return [v for v in re.split(r"[,;|]", str(value or ""))]


def page_info(raw):
    """Thẻ toà soạn gắn trong phần đầu trang bài báo: chuyên mục (section), thẻ (tags) và mô tả."""
    text = raw.decode("utf-8", "ignore") if isinstance(raw, bytes) else raw
    sections, tags, description = [], [], ""
    for tag in META_TAG.findall(text):
        attrs = {k.lower(): (a if a else b) for k, a, b in ATTR.findall(tag)}
        key = (attrs.get("property") or attrs.get("name") or "").lower()
        value = html.unescape(attrs.get("content", ""))
        if key in SECTION_KEYS:
            sections += _split(value)
        elif key in TAG_KEYS:
            tags += _split(value)
        elif key in ("og:description", "description") and not description:
            description = value
    for block in LD_JSON.findall(text):
        try:
            data = json.loads(block.strip())
        except ValueError:
            continue
        stack = data if isinstance(data, list) else [data]
        while stack:
            node = stack.pop()
            if isinstance(node, list):
                stack += node
            elif isinstance(node, dict):
                stack += [v for v in node.values() if isinstance(v, (list, dict))]
                sections += _split(node.get("articleSection", []))
                tags += _split(node.get("keywords", []))
    clean = lambda items: [t for t in dict.fromkeys(clean_text(t, 60) for t in items) if t][:12]  # noqa: E731
    return {"section": clean(sections), "page_tags": clean(tags), "description": clean_text(description)}


def enrich(article, fetch=None):
    """Thêm thẻ của trang bài báo vào bài, gán lại nhãn. Lỗi mạng hay trang chặn thì giữ nguyên thông tin từ RSS."""
    fetch = fetch or (lambda url: fetch_url(url, timeout=8, limit=PAGE_BYTES))
    try:
        info = page_info(fetch(article["url"]))
    except Exception:  # mạng, HTTP 403, trang lạ: bỏ qua, vẫn còn thông tin của RSS
        article["page"] = "lỗi"
        return article
    article["page"] = "ok"
    article["section"] = info["section"]
    article["page_tags"] = info["page_tags"]
    if len(article.get("abstract", "")) < 60 and len(info["description"]) > len(article.get("abstract", "")):
        article["abstract"] = info["description"]
    relabel(article)
    return article


def clean_text(text, limit=320):
    """Bỏ thẻ HTML và khoảng trắng thừa; cắt ở ranh giới từ cho gần độ dài tóm tắt của MIND."""
    text = re.sub(r"<[^>]*>", " ", html.unescape(text or ""))
    text = re.sub(r"\s+", " ", html.unescape(text)).strip()
    text = re.sub(r"\s*(Continue reading\.{3}|The post .{0,200} appeared first on .*)$", "", text)
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"


def web_url(url):
    """Chỉ nhận địa chỉ http(s) (RSS là dữ liệu ngoài, không để lọt javascript: vào trang), bỏ tham số theo dõi."""
    parts = urlsplit((url or "").strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return ""
    query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
             if not k.lower().startswith(("utm_", "at_")) and k.lower() != "cmp"]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), ""))


def section(url):
    """Hai đoạn đầu của đường dẫn bài, bỏ các đoạn là số (năm/tháng/ngày), ví dụ NY Times /2026/12/10/us/politics/x."""
    parts = [p for p in urlsplit(url).path.lower().split("/") if p and not p.isdigit()]
    return parts[:2]


def label_for(default, tags, url, page_sections=(), page_tags=()):
    """Nhãn MIND và nơi lấy nhãn. Ưu tiên: chuyên mục toà soạn ghi trên trang, thẻ RSS, đường dẫn, thẻ của trang,
    thẻ chung chung (WEAK), cuối cùng là nhãn của nguồn cấp."""
    lower = lambda items: [t.strip().lower() for t in items]  # noqa: E731
    groups = [("chuyên mục của trang", lower(page_sections)), ("thẻ RSS", lower(tags)), ("đường dẫn", section(url)),
              ("thẻ của trang", lower(page_tags))]
    for table in (TOPICS, WEAK):
        for origin, keys in groups:
            for key in keys:
                if key in table:
                    return table[key], origin
    return tuple(default), "nguồn cấp"


def relabel(article):
    """Gán lại (category, subcategory) từ thẻ và đường dẫn. Nhãn của nguồn cấp được giữ ở feed_* để chạy lại nhiều lần
    cho cùng kết quả. Trả về True nếu nhãn đổi."""
    article.setdefault("feed_category", article["category"])
    article.setdefault("feed_subcategory", article["subcategory"])
    label, origin = label_for((article["feed_category"], article["feed_subcategory"]), article.get("tags", []),
                              article["url"], article.get("section", []), article.get("page_tags", []))
    changed = label != (article["category"], article["subcategory"])
    article["category"], article["subcategory"] = label
    article["label_from"] = origin
    return changed


def parse_date(text, now):
    text = (text or "").strip()
    if not text:
        return now
    try:
        date = parsedate_to_datetime(text)  # RSS: "Sat, 14 Dec 2024 10:00:00 GMT"
    except (TypeError, ValueError):
        try:
            date = datetime.fromisoformat(text.replace("Z", "+00:00"))  # Atom
        except ValueError:
            return now
    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)
    return min(date.timestamp(), now)


def local(tag):
    return tag.rsplit("}", 1)[-1]


def find_image(item, raw_description):
    """Ảnh lớn nhất trong media:content / media:thumbnail / enclosure, không có thì thẻ <img> trong phần mô tả."""
    found = []
    for node in item.iter():
        name, url = local(node.tag), node.get("url")
        if not url or name not in ("content", "thumbnail", "enclosure"):
            continue
        kind = node.get("type", "") or node.get("medium", "")
        if name != "thumbnail" and kind and "image" not in kind:
            continue
        width = node.get("width", "")
        found.append((int(width) if width.isdigit() else 0, url))
    if found:
        return web_url(max(found, key=lambda f: f[0])[1])
    match = re.search(r"<img[^>]+src=[\"']([^\"']+)", raw_description or "")
    return web_url(html.unescape(match.group(1))) if match else ""


def parse_feed(content, source, category, subcategory, now=None):
    """RSS 2.0 hoặc Atom -> list bài báo."""
    now = time.time() if now is None else now
    if b"<!ENTITY" in content:  # tránh "bom" khai báo entity trong XML lạ
        raise ValueError("feed khai báo entity XML")
    root = ET.fromstring(content.lstrip())
    articles = []
    for item in (n for n in root.iter() if local(n.tag) in ("item", "entry")):
        fields, link, tags = {}, "", []
        for child in item:
            name = local(child.tag)
            if name in ("category", "subject"):  # RSS: nội dung thẻ; Atom: thuộc tính term
                tags.append(clean_text(child.text or child.get("term"), 80))
            elif name == "link":  # RSS: nội dung thẻ; Atom: thuộc tính href
                if child.get("rel", "alternate") == "alternate":
                    link = link or (child.text or "").strip() or child.get("href", "")
            elif child.text and name not in fields:
                fields[name] = child.text
        raw = fields.get("description") or fields.get("summary") or fields.get("encoded") or ""
        title, url = clean_text(fields.get("title"), 200), web_url(link)
        if not title or not url or ADVERT.search(title) or section(url)[:1] and section(url)[0] in NOT_ARTICLES:
            continue
        articles.append(relabeled({
            "news_id": "X" + hashlib.sha1(url.encode()).hexdigest()[:12],
            "title": title, "abstract": clean_text(raw), "url": url, "image": find_image(item, raw),
            "published": parse_date(fields.get("pubDate") or fields.get("published") or fields.get("updated")
                                    or fields.get("date"), now),
            "source": source, "category": category, "subcategory": subcategory,
            "tags": [t for t in dict.fromkeys(tags) if t][:8],
        }))
    return articles


def relabeled(article):
    relabel(article)
    return article


def crawl(feeds=None, per_feed=30, max_age_days=7, fetch=None, now=None, pages=True, existing=()):
    """Tải song song mọi nguồn. Trả về (bài báo mới nhất trước, danh sách lỗi). Một nguồn lỗi không làm hỏng cả lượt.
    pages: tải thêm phần đầu trang của các bài chưa có trong existing để lấy thẻ chuyên mục."""
    now = time.time() if now is None else now
    feeds = FEEDS if feeds is None else feeds
    fetch = fetch or fetch_url

    def one(feed):
        source, url, category, subcategory = feed
        try:
            items = parse_feed(fetch(url), source, category, subcategory, now)
        except Exception as error:  # mạng, HTTP, XML hỏng: ghi lại rồi bỏ qua nguồn này
            return [], f"{source} ({category}): {error}"
        items = [a for a in items if now - a["published"] <= max_age_days * 86400]
        return sorted(items, key=lambda a: -a["published"])[:per_feed], None

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(one, feeds))
    articles = unique(sorted((a for items, _ in results for a in items), key=lambda a: -a["published"]))
    if pages:
        known = {a["news_id"] for a in existing}
        todo = [a for a in articles if a["news_id"] not in known]
        page_fetch = (lambda url: fetch(url)) if fetch is not fetch_url else None
        with ThreadPoolExecutor(8) as pool:
            list(pool.map(lambda a: enrich(a, page_fetch), todo))
    return articles, [error for _, error in results if error]


def unique(articles, existing=()):
    """Bỏ bài trùng link hoặc trùng tiêu đề (cùng một bài thường nằm ở nhiều nguồn cấp)."""
    ids = {a["news_id"] for a in existing}
    titles = {a["title"].casefold() for a in existing}
    out = []
    for a in articles:
        if a["news_id"] not in ids and a["title"].casefold() not in titles:
            out.append(a)
            ids.add(a["news_id"])
            titles.add(a["title"].casefold())
    return out


def load_articles(directory):
    path = Path(directory) / "articles.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def save_articles(directory, articles):
    path = Path(directory) / "articles.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(articles, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default="data/crawled")
    parser.add_argument("--per-feed", type=int, default=30, help="số bài mới nhất lấy từ mỗi nguồn")
    parser.add_argument("--max-age-days", type=float, default=7)
    args = parser.parse_args()

    old = load_articles(args.out)
    articles, errors = crawl(per_feed=args.per_feed, max_age_days=args.max_age_days, existing=old)
    new = unique(articles, old)
    save_articles(args.out, old + new)
    for error in errors:
        print("lỗi:", error)
    print(f"Thêm {len(new)} bài, tổng {len(old) + len(new)} bài trong {args.out}")


if __name__ == "__main__":
    main()
