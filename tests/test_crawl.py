"""Lấy tin mới từ RSS và gợi ý trên tin chưa có trong MIND. Không cần mạng: nguồn cấp là chuỗi XML viết sẵn."""
import time
from email.utils import formatdate

import numpy as np
import pytest

from newsrec import crawl
from newsrec.encode import ArticleEncoder
from newsrec.train import train

WORDS = {"sports": "football match goal team", "finance": "stock market bank price", "tech": "phone apple chip robot"}


def feed(category, n=4, age_hours=1.0):
    items = "".join(
        f"<item><title>{WORDS[category]} {category} {i}</title><link>https://news.example/{category}/{i}?utm_source=rss</link>"
        f"<description>&lt;p&gt;about {WORDS[category]}&lt;/p&gt;</description>"
        f"<pubDate>{formatdate(time.time() - 3600 * (age_hours + i), usegmt=True)}</pubDate></item>" for i in range(n))
    return f"<rss version='2.0'><channel>{items}</channel></rss>".encode()


FEEDS = [("Example", f"https://news.example/{c}.xml", c, f"{c}_sub") for c in WORDS]


def fake_fetch(url):
    return feed(url.rsplit("/", 1)[1].removesuffix(".xml"))


def test_parse_rss_cleans_html_and_rejects_bad_links():
    xml = (b"<rss xmlns:media='http://search.yahoo.com/mrss/'><channel>"
           b"<item><title>A &amp;amp; B</title><link>https://x.test/a?utm_medium=rss&amp;id=7</link>"
           b"<description>&lt;p&gt;Hello &lt;b&gt;world&lt;/b&gt;&lt;/p&gt;</description>"
           b"<media:thumbnail url='https://x.test/small.jpg' width='140'/>"
           b"<media:content url='https://x.test/big.jpg' width='700' medium='image'/></item>"
           b"<item><title>bad</title><link>javascript:alert(1)</link></item>"
           b"<item><title>Get the best promo code today</title><link>https://x.test/ad</link></item>"
           b"</channel></rss>")
    (a,) = crawl.parse_feed(xml, "X", "news", "newsus", now=1000.0)
    assert (a["title"], a["abstract"], a["published"]) == ("A & B", "Hello world", 1000.0)
    assert a["url"] == "https://x.test/a?id=7" and a["image"] == "https://x.test/big.jpg"
    with pytest.raises(ValueError):
        crawl.parse_feed(b"<!DOCTYPE r [<!ENTITY a 'b'>]><rss/>", "X", "news", "newsus")


def item(title, link, *tags):
    cats = "".join(f"<category>{t}</category>" for t in tags)
    return f"<item><title>{title}</title><link>{link}</link>{cats}</item>"


def test_label_comes_from_article_tags_and_url_section_before_feed_default():
    xml = ("<rss><channel>"
           + item("a", "https://x.test/a", "US news", "Music")                      # thẻ cụ thể thắng nhãn của nguồn cấp
           + item("b", "https://x.test/b", "US news", "Donald Trump", "Business")   # thẻ cụ thể đầu tiên (theo thứ tự trong bài)
           + item("c", "https://x.test/nfl/c")                                      # không có thẻ: lấy từ đường dẫn
           + item("d", "https://x.test/2026/12/10/us/politics/d.html")              # bỏ các đoạn ngày, đọc "politics"
           + item("e", "https://x.test/e", "Life and style", "Travel")              # thẻ chung chung chỉ dùng khi không có thẻ cụ thể
           + item("f", "https://x.test/f", "US news", "Culture")                    # toàn thẻ chung: giữ nhãn của nguồn cấp
           + item("g", "https://www.bbc.co.uk/sounds/play/g")                       # không phải bài báo
           + "</channel></rss>").encode()
    labels = {a["title"]: (a["category"], a["subcategory"]) for a in crawl.parse_feed(xml, "X", "news", "newsus")}
    assert labels == {"a": ("music", "musicnews"), "b": ("news", "newspolitics"), "c": ("sports", "football_nfl"),
                      "d": ("news", "newspolitics"), "e": ("travel", "travelarticle"), "f": ("news", "newsus")}


def test_relabel_is_repeatable_and_keeps_the_feed_label():
    old = {"title": "t", "url": "https://x.test/music/t", "category": "news", "subcategory": "newsus"}  # bài lưu từ bản cũ
    assert crawl.relabel(old) and (old["category"], old["subcategory"]) == ("music", "musicnews")
    assert (old["feed_category"], old["feed_subcategory"]) == ("news", "newsus")
    assert not crawl.relabel(old)  # chạy lại không đổi gì
    old["tags"] = ["Film"]
    assert crawl.relabel(old) and old["category"] == "movies"  # có thêm thẻ thì nhãn đổi theo, nhãn nguồn cấp vẫn giữ
    assert old["feed_category"] == "news"


def test_parse_atom():
    xml = (b"<feed xmlns='http://www.w3.org/2005/Atom'><entry><title>T</title>"
           b"<link rel='alternate' href='https://x.test/t'/><summary>S</summary>"
           b"<published>2026-01-02T03:04:05Z</published></entry></feed>")
    (a,) = crawl.parse_feed(xml, "X", "news", "newsus")
    assert a["url"] == "https://x.test/t" and a["abstract"] == "S" and a["published"] == 1767323045.0


def test_crawl_skips_broken_feeds_old_and_duplicate_articles():
    def fetch(url):
        if "finance" in url:
            raise OSError("không kết nối được")
        return feed("sports", n=3, age_hours=24 * 7 - 0.5)  # chỉ bài đầu còn trong 7 ngày

    articles, errors = crawl.crawl(FEEDS, fetch=fetch)  # hai nguồn còn lại trả cùng một nội dung
    assert len(articles) == 1 and len(errors) == 1 and "finance" in errors[0]


def test_article_encoder_matches_training_vectors(cfg, data, tmp_path):
    """Mã hoá lại tin MIND bằng ArticleEncoder (dùng cho bài mới) phải ra đúng vector đã lưu khi huấn luyện."""
    run = tmp_path / "runs" / "full_seed42"
    train(cfg, run)
    m, idx = data.meta, np.arange(1, data.info["num_news"])
    articles = [{k: m[k][i] for k in ("title", "abstract", "category", "subcategory")} for i in idx]
    vecs = ArticleEncoder(cfg, data, run)(articles, entities=data.news["entities"][idx], batch_size=7)
    np.testing.assert_allclose(vecs, np.load(run / "news_vecs.npy")[idx], atol=5e-2)


def test_page_tags_relabel_article_and_failures_keep_rss_info():
    page = (b"<html><head><meta property='article:section' content='Markets'>"
            b"<meta name='keywords' content='stocks, Fed'><meta property='og:description' content='A longer summary "
            b"of the article from the page itself, more than sixty characters.'>"
            b"<script type='application/ld+json'>{\"@graph\": [{\"articleSection\": [\"Business\"], \"keywords\": \"rates\"}]}"
            b"</script></head><body>...</body></html>")
    info = crawl.page_info(page)
    assert info["section"] == ["Markets", "Business"] and info["page_tags"] == ["stocks", "Fed", "rates"]
    art = {"title": "t", "url": "https://x.test/a", "abstract": "", "category": "news", "subcategory": "newsus"}
    crawl.enrich(art, fetch=lambda url: page)
    assert (art["category"], art["subcategory"], art["label_from"]) == ("finance", "markets", "chuyên mục của trang")
    assert art["abstract"].startswith("A longer summary") and art["page"] == "ok"
    broken = {"title": "t", "url": "https://x.test/b", "abstract": "rss", "category": "news", "subcategory": "newsus"}
    crawl.enrich(broken, fetch=lambda url: (_ for _ in ()).throw(OSError("403")))
    assert broken["page"] == "lỗi" and (broken["category"], broken["abstract"]) == ("news", "rss")
