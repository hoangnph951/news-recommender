"""Lọc cộng tác dựa trên người dùng (user-based CF) cho mục "Gợi ý từ người đọc giống bạn" của demo.

Mỗi người được biểu diễn bằng tập tin đã đọc (lịch sử MIND và các bài mới đã bấm). Độ giống giữa người dùng u và người
đọc v là cosine trên vector nhị phân của hai tập: |S_u ∩ S_v| / sqrt(|S_u| · |S_v|). Lấy K người giống nhất, điểm của một
bài c là tổng độ giống của những người trong K người đó đã đọc c.
"""
import math
from collections import defaultdict

K_NEIGHBORS = 50


class UserCF:
    def __init__(self, item_sets):
        """item_sets: tập tin đã đọc của từng người đọc (chỉ số tin, cùng không gian với lịch sử người dùng)."""
        self.sets = [set(s) for s in item_sets]
        self.postings = defaultdict(list)
        for v, items in enumerate(self.sets):
            for i in items:
                self.postings[i].append(v)

    def neighbors(self, items, k=K_NEIGHBORS, exclude=None):
        """K người đọc giống nhất với tập tin `items`: list (người đọc, độ giống)."""
        items = set(items)
        if not items:
            return []
        overlap = defaultdict(int)
        for i in items:
            for v in self.postings.get(i, ()):
                overlap[v] += 1
        sims = [(v, n / math.sqrt(len(items) * len(self.sets[v]))) for v, n in overlap.items() if v != exclude]
        return sorted(sims, key=lambda x: -x[1])[:k]

    def recommend(self, items, allowed, k=5, exclude=None):
        """Tối đa k bài trong `allowed` (chưa đọc) có điểm cao nhất: list (bài, điểm, số người giống bạn đã đọc, số người)."""
        near = self.neighbors(items, exclude=exclude)
        score, count = defaultdict(float), defaultdict(int)
        read = set(items)
        for v, sim in near:
            for i in self.sets[v]:
                if i in allowed and i not in read:
                    score[i] += sim
                    count[i] += 1
        best = sorted(score, key=lambda i: -score[i])[:k]
        return [(i, score[i], count[i], len(near)) for i in best]

    def coclick(self, items, allowed):
        """Đọc cùng (item-based): với các tin trong `items`, đếm số người đã đọc tin đó và cũng đọc từng tin trong `allowed`."""
        counts = defaultdict(int)
        for i in set(items):
            for v in self.postings.get(i, ()):
                for j in self.sets[v]:
                    if j != i and j in allowed:
                        counts[j] += 1
        return counts
