"""Mô phỏng người đọc cho bài báo mới (bài RSS chưa có ai đọc thật), ở mức từng người dùng.

Mỗi lượt click trong log mô phỏng gắn với một người đọc cụ thể đã được hiển thị bài đó, nên mọi số liệu suy ra từ log
(lượt đọc của bài, tin được đọc nhiều, lọc cộng tác) nhất quán với nhau:

  * người đọc mô phỏng là các người dùng MIND thật: mỗi người giữ lịch sử đọc năm 2019 và cơ cấu chuyên mục, chuyên mục
    con trong lịch sử đó; mức hoạt động (số lần mở trang mỗi ngày) khác nhau giữa người, theo phân bố log-normal;
  * mỗi giờ trong HOURS giờ gần nhất, mỗi người mở trang với xác suất theo mức hoạt động của họ; trang cho họ thấy SLATE
    bài đang còn sống (đăng trong WINDOW giờ trước đó), ưu tiên bài mới (trọng số exp(-tuổi / FRESH_TAU));
  * người đọc bấm vào một bài với xác suất BASE_CTR · độ hợp · độ hấp dẫn của bài · exp(-tuổi / 48), trong đó độ hợp là
    tỉ lệ chuyên mục con (70%) và chuyên mục (30%) của bài trong lịch sử của người đó so với trung bình mọi người, còn
    độ hấp dẫn là một hệ số log-normal riêng của từng bài (sinh từ news_id nên chạy lại vẫn ra cùng số).

Demo đưa số lượt hiển thị và click của log này vào nhánh độ phổ biến của mô hình xếp hạng. Log được sinh mà không hỏi
mô hình (không có vòng tròn mô hình tự chấm kết quả của chính nó), nhưng thứ tự gợi ý chịu ảnh hưởng của các giả định trên.
"""
import hashlib

import numpy as np

HOURS = 96            # mô phỏng 4 ngày gần nhất
WINDOW = 72           # bài còn sống: đăng trong ngần này giờ
SLATE = 12            # số bài một lần mở trang
SESSIONS_PER_DAY = 3  # số lần mở trang mỗi ngày, trung bình giữa người đọc
BASE_CTR = 0.05       # cho tỉ lệ click thực tế khoảng 4%, gần MIND (4,1%)
FRESH_TAU = 24.0      # giờ
SEED = 7


def _rng(*parts):
    digest = hashlib.sha1("|".join(map(str, parts)).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def profiles(histories, labels, smooth=0.5):
    """Tỉ lệ từng nhãn (chuyên mục hoặc chuyên mục con) trong lịch sử của mỗi người, làm trơn Laplace: [người, nhãn]."""
    col = {c: j for j, c in enumerate(labels)}
    out = np.full((len(histories), len(labels)), smooth, dtype=np.float64)
    for i, h in enumerate(histories):
        for c in h:
            j = col.get(str(c))
            if j is not None:
                out[i, j] += 1
    return out / out.sum(1, keepdims=True)


class Simulation:
    """Log mô phỏng: mỗi dòng là (người đọc, bài, giờ trước "bây giờ", có bấm không).

    articles: list bài (cần news_id, published (giây), category, subcategory); readers_cat, readers_sub: tỉ lệ chuyên mục
    và chuyên mục con trong lịch sử của từng người đọc; cats, subs: tên các cột tương ứng.
    """

    def __init__(self, articles, readers_cat, cats, readers_sub, subs, now, seed=SEED):
        self.now, n_users = now, readers_cat.shape[0]
        rng = np.random.default_rng(seed)
        self.activity = SESSIONS_PER_DAY * np.exp(0.8 * rng.standard_normal(n_users) - 0.32)  # trung bình khoảng 3
        published = np.array([a["published"] for a in articles], dtype=np.float64)
        quality = np.array([np.exp(0.5 * _rng(seed, a["news_id"]).standard_normal()) for a in articles])
        cat_col = {c: j for j, c in enumerate(cats)}
        sub_col = {c: j for j, c in enumerate(subs)}
        c_idx = np.array([cat_col.get(a["category"], -1) for a in articles], dtype=np.int64)
        s_idx = np.array([sub_col.get(a["subcategory"], -1) for a in articles], dtype=np.int64)
        avg_cat, avg_sub = readers_cat.mean(0), readers_sub.mean(0)
        mean_cat = np.where(c_idx >= 0, avg_cat[np.maximum(c_idx, 0)], 1.0)
        mean_sub = np.where(s_idx >= 0, avg_sub[np.maximum(s_idx, 0)], mean_cat)
        mean_mix = 0.7 * mean_sub + 0.3 * mean_cat

        def lift(u, slate):
            """Độ hợp của người u với các bài trong slate. Tính theo từng lượt hiển thị, không dựng ma trận
            [người, bài]: kho vài chục nghìn bài thì ma trận đó nặng hàng trăm MB."""
            u_cat = np.where(c_idx[slate] >= 0, readers_cat[u, np.maximum(c_idx[slate], 0)], 1.0)
            u_sub = np.where(s_idx[slate] >= 0, readers_sub[u, np.maximum(s_idx[slate], 0)], u_cat)
            return (0.7 * u_sub + 0.3 * u_cat) / mean_mix[slate]

        users, items, hours, clicks = [], [], [], []
        read = [set() for _ in range(n_users)]  # mỗi người bấm một bài tối đa một lần
        for h in range(HOURS - 1, -1, -1):  # h giờ trước "bây giờ", từ cũ đến mới
            t = now - (h + 0.5) * 3600
            age = (t - published) / 3600
            live = np.flatnonzero((age >= 0) & (age <= WINDOW))
            if not len(live):
                continue
            exposure = np.exp(-age[live] / FRESH_TAU)
            exposure /= exposure.sum()
            active = np.flatnonzero(rng.random(n_users) < self.activity / 24)
            size = min(SLATE, len(live))
            for u in active:
                slate = live[rng.choice(len(live), size, replace=False, p=exposure)]
                p = np.clip(BASE_CTR * lift(u, slate) * quality[slate] * np.exp(-age[slate] / 48), 0, 0.9)
                hit = rng.random(size) < p
                for j in np.flatnonzero(hit):
                    if int(slate[j]) in read[u]:
                        hit[j] = False
                    else:
                        read[u].add(int(slate[j]))
                users.append(np.full(size, u))
                items.append(slate)
                hours.append(np.full(size, h))
                clicks.append(hit)
        cat = (lambda parts, dtype: np.concatenate(parts).astype(dtype) if parts else np.zeros(0, dtype))  # noqa: E731
        self.user, self.item = cat(users, np.int32), cat(items, np.int32)
        self.hour, self.click = cat(hours, np.int16), cat(clicks, bool)

    def ctr(self):
        return float(self.click.mean()) if len(self.click) else 0.0

    def reads(self, n_items, hours=24):
        """Số lượt đọc và số lượt hiển thị của từng bài trong `hours` giờ gần nhất."""
        recent = self.hour < hours
        reads = np.bincount(self.item[recent & self.click], minlength=n_items)
        shows = np.bincount(self.item[recent], minlength=n_items)
        return reads, shows

    def clicked_by_user(self, n_users):
        """Các bài mỗi người đọc mô phỏng đã bấm (theo thứ tự thời gian)."""
        out = [[] for _ in range(n_users)]
        order = np.argsort(-self.hour, kind="stable")  # giờ xa trước
        for u, i in zip(self.user[order][self.click[order]], self.item[order][self.click[order]]):
            out[int(u)].append(int(i))
        return out
