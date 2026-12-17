"""Mô hình gợi ý tin tức: news encoder, user encoder, click predictor (slide L9).

Mọi biến thể dùng chung một lớp `NewsRecModel`, bật/tắt từng thành phần bằng config
để chạy baseline và ablation trong cùng một khung:

  model.text_encoder : glove (NRMS gốc: word embedding + multi-head self-attention)
                       plm   (mô hình ngôn ngữ pretrain, fine-tune vài tầng trên cùng)
  model.views        : các view của tin (text, category, subcategory, entity),
                       gộp bằng attention giữa các view như NAML
  model.user_encoder : attn (NRMS) | mean (trung bình, late fusion) | cand (candidate-aware)
  model.popularity   : cộng thêm điểm phổ biến/độ mới của tin, trọng số do user quyết định
                       (ý tưởng PP-Rec; hybrid có trọng số, slide L7)
  model.cf           : cộng điểm lọc cộng tác item-based từ đồ thị đồng-click (slide L2)
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from newsrec.plm_cache import (PLMCache, build_cache, cache_dir, load_plm, num_finetune_layers, tokenize_news,
                               transformer_layers)

NEG = -1e4  # giá trị che (mask) an toàn cả khi chạy fp16


def cuda_autocast_on():
    try:
        return torch.is_autocast_enabled("cuda")
    except TypeError:  # torch cũ: không nhận tham số thiết bị
        return torch.is_autocast_enabled()


class AdditiveAttention(nn.Module):
    """Gộp một chuỗi vector thành 1 vector bằng trọng số attention học được."""

    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.proj = nn.Linear(in_dim, hidden_dim)
        self.query = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, x, mask=None):  # x: [B, L, D], mask: [B, L] True = hợp lệ
        scores = self.query(torch.tanh(self.proj(x))).squeeze(-1)
        if mask is not None:
            scores = scores.masked_fill(~mask, NEG)
        weights = torch.softmax(scores.float(), dim=-1).to(x.dtype)
        return torch.bmm(weights.unsqueeze(1), x).squeeze(1), weights


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, in_dim, num_heads, head_dim):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, head_dim
        self.qkv = nn.Linear(in_dim, 3 * num_heads * head_dim)

    def forward(self, x, mask=None):  # [B, L, D] -> [B, L, heads * head_dim]
        B, L, _ = x.shape
        q, k, v = self.qkv(x).view(B, L, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn_mask = None if mask is None else mask[:, None, None, :]
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return out.transpose(1, 2).reshape(B, L, -1)


# ----------------------------------------------------------------------------- news encoder
class GloveTextEncoder(nn.Module):
    """News encoder của NRMS: word embedding -> self-attention -> additive attention."""

    def __init__(self, title_tokens, vocab_size, out_dim, cfg, pretrained=None):
        super().__init__()
        self.register_buffer("tokens", torch.as_tensor(title_tokens, dtype=torch.long), persistent=False)
        self.embedding = nn.Embedding(vocab_size, 300, padding_idx=0)
        if pretrained is not None:
            self.embedding.weight.data.copy_(torch.as_tensor(pretrained))
        self.dropout = nn.Dropout(cfg.get("dropout", 0.2))
        self.self_attn = MultiHeadSelfAttention(300, cfg["num_heads"], cfg["head_dim"])
        dim = cfg["num_heads"] * cfg["head_dim"]
        self.attn = AdditiveAttention(dim, cfg.get("attn_hidden", 200))
        self.out = nn.Identity() if dim == out_dim else nn.Linear(dim, out_dim)

    def forward(self, ids):
        tokens = self.tokens[ids]
        mask = tokens != 0
        mask[:, 0] = True  # tin padding: tránh hàng toàn bị che
        x = self.dropout(self.embedding(tokens))
        x = self.dropout(self.self_attn(x, mask))
        return self.out(self.attn(x, mask)[0])


class PLMTextEncoder(nn.Module):
    """Chạy các tầng PLM được fine-tune rồi gộp các token bằng attention.

    Hai chế độ:
      * cache  : `finetune_layers` tầng trên cùng chạy trên hidden state đã cache của các tầng dưới (plm_cache).
      * token  : fine-tune MỌI tầng (finetune_layers = "all"). Không cần cache: chạy lớp embedding (giữ cố định)
                 rồi toàn bộ các tầng transformer từ token của tin. Mỗi batch chỉ giữ tới độ dài thật dài nhất.

    Cache cho tin lịch sử (`history_cache_refresh` > 0, ý tưởng SpeedyFeed, Xiao và cộng sự 2022): khi train, tin
    ứng viên chạy qua MỌI tầng PLM (có gradient); tin chỉ xuất hiện trong lịch sử dùng phần đã tính sẵn, làm mới
    toàn bộ sau mỗi `history_cache_refresh` bước. Mỗi batch có ~10 tin lịch sử cho mỗi ứng viên nên cách này nhanh
    hơn nhiều lần. Khi đánh giá, mọi tin luôn được tính mới. Hai mức:
      * history_top_layers = 0 (v3): cache VECTOR cuối của tin lịch sử. Rẻ nhất nhưng phía lịch sử không có
        gradient nào (cả lớp gộp token lẫn PLM chỉ học từ phía ứng viên).
      * history_top_layers = k > 0 (v4): cache hidden state ở tầng thứ (L - k); tin lịch sử chạy lại k tầng trên
        cùng, lớp gộp và lớp chiếu CÓ gradient (như run đầu fine-tune 2 tầng), nên hai phía học cân bằng. Cache
        tốn số tin × max_len × hidden × 2 byte VRAM (MIND-large, 64 token: ~13 GB).
    """

    def __init__(self, cache, out_dim, cfg, plm_layers=None, embeddings=None, tokens=None, hidden_size=None):
        super().__init__()
        self.cache = cache  # không phải nn.Module nên không nằm trong state_dict
        hidden = cache.meta["hidden_size"] if cache else (hidden_size or cfg["hidden_size"])
        self.layers = nn.ModuleList(plm_layers or [])
        self.embeddings = embeddings
        if embeddings is not None:
            embeddings.requires_grad_(False)
            for k, v in tokens.items():  # token của mọi tin; không lưu vào checkpoint (tạo lại từ dữ liệu)
                self.register_buffer(f"tok_{k}", torch.as_tensor(v), persistent=False)
        if cfg.get("freeze"):  # ablation PLM đóng băng, dùng lại đúng cache của mô hình chính
            self.layers.requires_grad_(False)
        self.dropout = nn.Dropout(cfg.get("dropout", 0.1))
        self.attn = AdditiveAttention(hidden, cfg.get("attn_hidden", 200))
        self.out = nn.Linear(hidden, out_dim)
        # Gradient checkpointing: không giữ activation của từng tầng, tính lại khi lan truyền ngược.
        # Tốn thêm khoảng 1/3 thời gian của phần PLM nhưng giảm mạnh bộ nhớ khi văn bản dài và fine-tune nhiều tầng.
        self.grad_checkpoint = cfg.get("grad_checkpoint", False)
        self.refresh_every = cfg.get("history_cache_refresh", 0) or 0
        self.top_k = int(cfg.get("history_top_layers", 0) or 0)
        if self.top_k and (embeddings is None or not 0 < self.top_k <= len(self.layers)):
            raise ValueError("history_top_layers cần finetune_layers=all và nhỏ hơn hoặc bằng số tầng PLM")
        self.out_dim = out_dim
        self.vec_cache = None    # history_top_layers = 0: [số tin, out_dim]
        self.state_cache = None  # history_top_layers = k: [số tin, max_len, hidden] fp16

    @property
    def num_news(self):
        return len(self.tok_input_ids) if self.embeddings is not None else self.cache.mask.shape[0]

    @property
    def ready(self):
        return (self.state_cache if self.top_k else self.vec_cache) is not None

    @torch.no_grad()
    def refresh_cache(self, batch_size=512):
        """Tính lại phần cache cho mọi tin (chế độ eval, không gradient)."""
        device = self.out.weight.device
        was_training = self.training
        self.eval()
        if self.top_k and self.state_cache is None:
            shape = (self.num_news, self.tok_input_ids.shape[1], self.attn.proj.in_features)
            self.state_cache = torch.zeros(shape, dtype=torch.float16 if device.type == "cuda" else torch.float32,
                                           device=device)
        elif not self.top_k and self.vec_cache is None:
            self.vec_cache = torch.zeros(self.num_news, self.out_dim, device=device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            for start in range(0, self.num_news, batch_size):
                ids = torch.arange(start, min(start + batch_size, self.num_news), device=device)
                if self.top_k:
                    h, mask = self.embed(ids)
                    h = self.run_layers(self.layers[: len(self.layers) - self.top_k], h, mask)
                    self.state_cache[ids, : h.shape[1]] = h.to(self.state_cache.dtype)
                else:
                    self.vec_cache[ids] = self.encode(ids).float()
        self.train(was_training)

    def embed(self, ids):
        mask = self.tok_attention_mask[ids]
        length = max(int(mask.sum(1).max()), 1)  # bỏ phần đệm chung của cả batch
        mask = mask[:, :length]
        with torch.no_grad():
            h = self.embeddings(input_ids=self.tok_input_ids[ids, :length].long(),
                                token_type_ids=self.tok_token_type_ids[ids, :length].long())
        return h, mask

    def forward(self, ids, fresh=None):
        """fresh: [N] bool, True = tính mới qua mọi tầng PLM. Mặc định (None) tính mới mọi tin."""
        if fresh is None or not self.ready or bool(fresh.all()):
            return self.encode(ids)
        idx_f, idx_c = fresh.nonzero().squeeze(1), (~fresh).nonzero().squeeze(1)
        vf = self.encode(ids[idx_f])
        if self.top_k:  # tin lịch sử: k tầng trên cùng chạy lại từ hidden state đã cache, có gradient
            vc = self.encode_top(ids[idx_c]).to(vf.dtype)
        else:
            self.vec_cache[ids[idx_f]] = vf.detach().float()
            vc = self.vec_cache[ids[idx_c]].to(vf.dtype)
        return vf.new_zeros(len(ids), vf.shape[1]).index_put((idx_f,), vf).index_put((idx_c,), vc)

    def run_layers(self, layers, h, mask):
        """Chạy một dãy tầng transformer trên hidden state h [N, L, H] (mask [N, L] True = token thật)."""
        h = h.float()
        if h.is_cuda and cuda_autocast_on():
            h = h.half()  # chạy fp16: activation lưu giữa các tầng (gradient checkpointing) chỉ tốn một nửa bộ nhớ
        mask = mask.clone()
        mask[:, 0] = True
        ext = (~mask)[:, None, None, :].to(h.dtype) * NEG

        def run_layer(layer, x):
            out = layer(x, attention_mask=ext)
            return out[0] if isinstance(out, tuple) else out

        for layer in layers:
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                h = checkpoint(run_layer, layer, h, use_reentrant=False)
            else:
                h = run_layer(layer, h)
            h = h.to(ext.dtype)
        return h

    def pool(self, h, mask):
        mask = mask.clone()
        mask[:, 0] = True
        return self.out(self.attn(self.dropout(h), mask)[0])

    def encode(self, ids):
        device = self.out.weight.device
        if self.embeddings is not None:
            h, mask = self.embed(ids.to(device))
        else:
            h, mask = self.cache.lookup(ids, device)
        return self.pool(self.run_layers(self.layers, h, mask), mask)

    def encode_top(self, ids):
        """Tin lịch sử (history_top_layers = k): chỉ k tầng trên cùng, từ hidden state đã cache ở tầng L - k."""
        ids = ids.to(self.out.weight.device)
        mask = self.tok_attention_mask[ids]
        length = max(int(mask.sum(1).max()), 1)
        mask = mask[:, :length]
        h = self.state_cache[ids, :length]
        return self.pool(self.run_layers(self.layers[len(self.layers) - self.top_k:], h, mask), mask)


class EmbTextEncoder(nn.Module):
    """Văn bản tin = vector của một mô hình embedding lớn (LLM, ví dụ Qwen3-Embedding-8B) tính sẵn và đóng băng,
    qua một MLP học được. Mô hình lớn không fine-tune nổi nhưng vector của nó khác hẳn bge/E5, nên tăng độ đa
    dạng cho ensemble (keepkeen: Qwen3-8B đóng băng đạt 69,85 AUC dev, ngang bge-base đóng băng)."""

    def __init__(self, vectors, out_dim, cfg):
        super().__init__()
        self.register_buffer("vectors", torch.as_tensor(np.asarray(vectors), dtype=torch.float16), persistent=False)
        dim, hidden = self.vectors.shape[1], cfg.get("hidden", 1024)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(),
                                 nn.Dropout(cfg.get("dropout", 0.1)), nn.Linear(hidden, out_dim))

    def forward(self, ids, fresh=None):
        return self.mlp(self.vectors[ids].float())


class NewsEncoder(nn.Module):
    def __init__(self, text, news_arrays, entity_emb, dim, views):
        super().__init__()
        self.views = list(views)
        self.text = text
        if "category" in self.views:
            self.register_buffer("category", torch.as_tensor(news_arrays["category"], dtype=torch.long), persistent=False)
            self.cat = nn.Sequential(nn.Embedding(int(news_arrays["category"].max()) + 1, 100), nn.Linear(100, dim), nn.ReLU())
        if "subcategory" in self.views:
            self.register_buffer("subcategory", torch.as_tensor(news_arrays["subcategory"], dtype=torch.long), persistent=False)
            self.subcat = nn.Sequential(nn.Embedding(int(news_arrays["subcategory"].max()) + 1, 100), nn.Linear(100, dim), nn.ReLU())
        if "entity" in self.views:
            self.register_buffer("entities", torch.as_tensor(news_arrays["entities"], dtype=torch.long), persistent=False)
            self.entity_emb = nn.Embedding.from_pretrained(torch.as_tensor(entity_emb), freeze=True, padding_idx=0)
            self.entity = nn.Sequential(nn.Linear(entity_emb.shape[1], dim), nn.ReLU())
        self.view_attn = AdditiveAttention(dim, 100) if len(self.views) > 1 else None

    def forward(self, ids, fresh=None):
        out = []
        for view in self.views:
            if view == "text":
                out.append(self.text(ids, fresh) if fresh is not None else self.text(ids))
            elif view == "category":
                out.append(self.cat(self.category[ids]))
            elif view == "subcategory":
                out.append(self.subcat(self.subcategory[ids]))
            elif view == "entity":
                ent = self.entities[ids]
                m = (ent != 0).unsqueeze(-1).float()
                mean = (self.entity_emb(ent) * m).sum(1) / m.sum(1).clamp(min=1)
                out.append(self.entity(mean))
        if self.view_attn is None:
            return out[0]
        return self.view_attn(torch.stack([o.float() for o in out], dim=1))[0]


# ----------------------------------------------------------------------------- user encoder
class UserEncoder(nn.Module):
    """Trả về (vector user [B, D], trọng số trên lịch sử [B, H]) - trọng số dùng để giải thích gợi ý."""

    def __init__(self, kind, dim, cfg, max_history=50):
        super().__init__()
        self.kind = kind
        # Sở thích ngắn hạn (ý tưởng của LSTUR, cách làm của Transformer/SASRec): embedding theo vị trí trong
        # lịch sử. Lịch sử được pad bên trái nên vị trí cuối luôn là tin đọc gần nhất, vị trí j ứng với
        # "tin thứ (H - j) tính từ gần nhất" bất kể user đã đọc bao nhiêu tin.
        self.recency = cfg.get("recency", "none")
        if self.recency == "position":
            self.position = nn.Parameter(torch.randn(max_history, dim) * 0.02)
        elif self.recency != "none":
            raise ValueError(f"recency không hợp lệ: {self.recency}")
        if kind in ("attn", "cand"):
            self.self_attn = MultiHeadSelfAttention(dim, cfg["num_heads"], cfg["head_dim"])
            self.proj = nn.Identity() if cfg["num_heads"] * cfg["head_dim"] == dim else nn.Linear(cfg["num_heads"] * cfg["head_dim"], dim)
            self.attn = AdditiveAttention(dim, cfg.get("attn_hidden", 200))
        if kind == "cand":
            self.cand_proj = nn.Linear(dim, dim, bias=False)
        if kind == "miner":
            # MINER (Li et al. 2022): K vector sở thích học bằng poly attention, gộp theo từng ứng viên
            hidden = cfg.get("attn_hidden", 200)
            self.poly_proj = nn.Linear(dim, hidden)
            self.codes = nn.Parameter(torch.randn(cfg.get("interests", 32), hidden) * 0.02)
            self.target_proj = nn.Linear(dim, dim, bias=False)
        if kind not in ("attn", "mean", "cand", "miner"):
            raise ValueError(f"user_encoder không hợp lệ: {kind}")

    @property
    def candidate_aware_kind(self):
        return self.kind in ("cand", "miner")

    def add_position(self, hist, mask):
        if self.recency != "position":
            return hist
        pos = self.position[-hist.shape[1]:].to(hist.dtype)
        return hist + pos.unsqueeze(0) * mask.unsqueeze(-1).to(hist.dtype)

    def contextualize(self, hist, mask):
        if self.kind == "mean":
            return hist
        return self.proj(self.self_attn(hist, mask))

    def interests(self, hist, mask):
        """MINER: K vector sở thích [B, K, D] và trọng số của chúng trên lịch sử [B, K, H]."""
        scores = torch.einsum("kd,bhd->bkh", self.codes.to(hist.dtype), torch.tanh(self.poly_proj(hist)))
        scores = scores.masked_fill(~mask[:, None, :], NEG)
        weights = torch.softmax(scores.float(), dim=-1).to(hist.dtype)
        return torch.bmm(weights, hist), weights

    @staticmethod
    def disagreement(interests):
        """Phạt các vector sở thích giống nhau (trung bình cosine giữa các cặp khác nhau)."""
        u = F.normalize(interests.float(), dim=-1)
        sim = u @ u.transpose(1, 2)
        k = sim.shape[-1]
        return (sim.sum((1, 2)) - sim.diagonal(dim1=1, dim2=2).sum(-1)).mean() / (k * (k - 1))

    def forward(self, hist, mask):
        mask = mask.clone()
        mask[:, -1] = True  # user không có lịch sử: dùng vector của tin padding (học được)
        hist = self.add_position(hist, mask)
        if self.kind == "mean":
            w = mask.float() / mask.float().sum(1, keepdim=True)
            return torch.bmm(w.unsqueeze(1), hist).squeeze(1), w
        if self.kind == "miner":
            interests, weights = self.interests(hist, mask)
            return interests.mean(1), weights.mean(1)
        return self.attn(self.contextualize(hist, mask), mask)

    def candidate_aware(self, hist, mask, cands):
        """Vector user riêng cho từng ứng viên [B, C, D], trọng số trên lịch sử [B, C, H] và loss phụ (hoặc None)."""
        mask = mask.clone()
        mask[:, -1] = True
        hist = self.add_position(hist, mask)
        scale = math.sqrt(hist.shape[-1])
        if self.kind == "miner":
            interests, weights = self.interests(hist, mask)                    # [B, K, D], [B, K, H]
            beta = torch.softmax((torch.einsum("bcd,bkd->bck", self.target_proj(cands), interests) / scale).float(), -1)
            beta = beta.to(hist.dtype)                                          # [B, C, K]
            return torch.bmm(beta, interests), torch.bmm(beta, weights), self.disagreement(interests)
        ctx = self.contextualize(hist, mask)                                   # [B, H, D]
        scores = torch.einsum("bcd,bhd->bch", self.cand_proj(cands), ctx) / scale
        scores = scores.masked_fill(~mask[:, None, :], NEG)
        w = torch.softmax(scores.float(), dim=-1).to(ctx.dtype)                 # [B, C, H]
        return torch.bmm(w, ctx), w, None


# ----------------------------------------------------------------------------- popularity
class Popularity(nn.Module):
    """Đặc trưng phổ biến/độ mới của tin tại thời điểm impression.

    Chỉ dùng số click/hiển thị ở các giờ TRƯỚC giờ của impression (không rò rỉ tương lai):
    với cửa sổ w giờ, đếm trong [t - w, t). Độ mới = số giờ kể từ lần đầu tin được hiển thị.
    """

    WINDOWS = (1, 6, 24, 72)

    def __init__(self, clicks, shows, hidden=64, use_clicks=True):
        super().__init__()
        # use_clicks=False: chỉ dùng số lần hiển thị. Tập test của MIND không có nhãn nên số click ở đó bằng 0;
        # số lần hiển thị thì có đủ, nên đặc trưng giống nhau lúc train và lúc dự đoán test.
        self.use_clicks = use_clicks
        zeros = np.zeros((clicks.shape[0], 1), dtype=np.int32)
        cum = lambda a: torch.as_tensor(np.hstack([zeros, a.cumsum(1, dtype=np.int32)]))  # noqa: E731
        self.register_buffer("cum_clicks", cum(clicks), persistent=False)
        self.register_buffer("cum_shows", cum(shows), persistent=False)
        seen = shows > 0
        first = np.where(seen.any(1), seen.argmax(1), shows.shape[1])
        self.register_buffer("first_seen", torch.as_tensor(first, dtype=torch.long), persistent=False)
        n_feat = (3 if use_clicks else 1) * len(self.WINDOWS) + 2
        self.mlp = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def features(self, ids, time):  # ids [B, C], time [B]
        t = time.clamp(max=self.cum_clicks.shape[1] - 1)[:, None].expand_as(ids)
        feats = []
        for w in self.WINDOWS:
            lo = (t - w).clamp(min=0)
            s = (self.cum_shows[ids, t] - self.cum_shows[ids, lo]).float()
            if self.use_clicks:
                c = (self.cum_clicks[ids, t] - self.cum_clicks[ids, lo]).float()
                feats += [torch.log1p(c), torch.log1p(s), (c + 0.1) / (s + 10.0) * 10]
            else:
                feats.append(torch.log1p(s))
        first = self.first_seen[ids]
        age = (t - first).clamp(min=0).float()
        feats += [torch.log1p(age) / 5, (first >= t).float()]  # tin chưa từng hiển thị trước t
        return torch.stack(feats, dim=-1)

    def forward(self, ids, time):
        return self.mlp(self.features(ids, time)).squeeze(-1)


# ----------------------------------------------------------------------------- lọc cộng tác
class CoClick(nn.Module):
    """Lọc cộng tác item-based (slide L2) trên đồ thị đồng-click của tập train.

    Điểm thô của một tin ứng viên = tổng trọng số của các "hàng xóm" của nó có mặt trong lịch sử đọc,
    tức "người đọc những tin bạn đã đọc cũng hay đọc tin này". Tin mới chưa có ai đọc thì điểm 0, khi đó
    phần nội dung (news encoder) gánh việc gợi ý. Một lớp tuyến tính nhỏ học cách cộng điểm này vào
    điểm nội dung; khởi tạo 0 nên lúc đầu không làm thay đổi mô hình.

    Đồ thị có một ảnh chụp cho mỗi ngày; lượt hiển thị lúc `time` (giờ) dùng ảnh chụp của ngày đó, chỉ chứa
    click của các ngày trước, nên không thấy được nhãn của chính nó. Sau ngày cuối của train là ảnh chụp cuối.
    """

    def __init__(self, neighbors, weights, first_day=0):
        super().__init__()
        neighbors, weights = np.asarray(neighbors), np.asarray(weights)
        if neighbors.ndim == 2:  # một đồ thị duy nhất
            neighbors, weights = neighbors[None], weights[None]
        self.register_buffer("neighbors", torch.as_tensor(neighbors, dtype=torch.long), persistent=False)
        self.register_buffer("weights", torch.as_tensor(weights, dtype=torch.float32), persistent=False)
        self.first_day = first_day
        self.proj = nn.Linear(2, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def snapshot(self, time):  # [B] giờ -> [B] chỉ số ảnh chụp
        day = torch.div(time.long(), 24, rounding_mode="floor") - self.first_day
        return day.clamp(0, self.neighbors.shape[0] - 1)

    def raw(self, cand_ids, hist_ids, time):  # [B, C], [B, H], [B] -> [B, C]
        snap = self.snapshot(time)[:, None]
        nb = self.neighbors[snap, cand_ids]                                   # [B, C, K]
        hit = (nb.unsqueeze(-1) == hist_ids[:, None, None, :]) & (hist_ids != 0)[:, None, None, :]
        return (self.weights[snap, cand_ids] * hit.any(-1)).sum(-1)

    def forward(self, cand_ids, hist_ids, time):
        s = self.raw(cand_ids, hist_ids, time)
        return self.proj(torch.stack([torch.log1p(s), (s > 0).float()], dim=-1)).squeeze(-1)


# ----------------------------------------------------------------------------- đa dạng theo thời gian
class RecentSimilarity(nn.Module):
    """Độ giống giữa tin ứng viên và các tin vừa đọc (Wu et al., SIGIR 2022).

    Đặc trưng = cosine lớn nhất giữa tin ứng viên và `last` tin đọc gần nhất (0 nếu chưa đọc tin nào),
    nhân với một hệ số học được khởi tạo 0. Attention của user encoder chỉ cho trọng số không âm nên không
    trừ điểm được; hệ số này có dấu. Học ra dương: tin giống tin vừa đọc được ưu tiên. Học ra âm: người đọc
    muốn đổi chủ đề, mô hình tránh gợi ý trùng lặp (giả thuyết của bài báo).
    """

    def __init__(self, last):
        super().__init__()
        self.last = last
        self.weight = nn.Parameter(torch.zeros(()))

    def raw(self, hist_vecs, hist_ids, cand_vecs):  # [B, H, D], [B, H], [B, C, D] -> [B, C]
        recent = F.normalize(hist_vecs[:, -self.last:].float(), dim=-1)  # lịch sử pad trái: cuối = mới nhất
        valid = hist_ids[:, -self.last:] != 0
        sim = torch.einsum("bcd,bhd->bch", F.normalize(cand_vecs.float(), dim=-1), recent)
        best = sim.masked_fill(~valid[:, None, :], -1.0).max(-1).values
        return torch.where(valid.any(1, keepdim=True), best, torch.zeros_like(best))

    def forward(self, hist_vecs, hist_ids, cand_vecs):
        return self.weight * self.raw(hist_vecs, hist_ids, cand_vecs)


# ----------------------------------------------------------------------------- full model
class NewsRecModel(nn.Module):
    def __init__(self, cfg, data, plm_cache=None, with_text=True):
        super().__init__()
        m = cfg["model"]
        self.cfg = cfg
        dim = m["news_dim"]
        text = None
        if with_text and m["text_encoder"] == "glove":
            text = GloveTextEncoder(data.news["title"], data.info["vocab_size"], dim, m["glove"], data.glove)
        elif with_text and m["text_encoder"] == "plm":
            plm = m["plm"]
            layers, extra = None, {}
            if plm.get("finetune_layers", 0) == "all" or plm.get("finetune_layers", 0) > 0:
                full = load_plm(plm["name"])
                all_layers = list(transformer_layers(full))
                layers = all_layers[-num_finetune_layers(plm["finetune_layers"], len(all_layers)):]
                if plm["finetune_layers"] == "all":  # chạy từ token, không dùng cache
                    extra = {"embeddings": full.embeddings, "tokens": tokenize_news(data, plm),
                             "hidden_size": full.config.hidden_size}
            text = PLMTextEncoder(plm_cache, dim, plm, layers, **extra)
        elif with_text and m["text_encoder"] == "emb":
            from newsrec.llm_embed import llm_vectors
            text = EmbTextEncoder(llm_vectors(data, m["llm"]), dim, m["llm"])
        elif with_text:
            raise ValueError(f"text_encoder không hợp lệ: {m['text_encoder']}")
        views = m["views"] if with_text else [v for v in m["views"] if v != "text"]
        self.news_encoder = NewsEncoder(text, data.news, data.entity_emb, dim, views) if with_text else None
        self.user_encoder = UserEncoder(m["user_encoder"], dim, m["user"], m["max_history"])
        source = m.get("popularity_source", "clicks")
        if source not in ("clicks", "shows"):
            raise ValueError(f"popularity_source không hợp lệ: {source}")
        self.popularity = Popularity(*data.popularity, use_clicks=source == "clicks") if m.get("popularity") else None
        self.gate = nn.Linear(dim + 1, 1) if self.popularity is not None else None
        self.coclick = None
        if m.get("cf"):
            if data.cf is None:
                raise ValueError("Thiếu cf.npz hoặc cf.npz bản cũ (rò rỉ nhãn): chạy lại python -m newsrec.preprocess "
                                 "để xây đồ thị đồng-click theo ngày")
            self.coclick = CoClick(*data.cf)
        self.recent_sim = RecentSimilarity(m["recent_sim"]) if m.get("recent_sim") else None

    # --- news
    def history_cache(self):
        """Text encoder PLM có bật cache vector lịch sử (None nếu không)."""
        text = getattr(self.news_encoder, "text", None) if self.news_encoder is not None else None
        return text if isinstance(text, PLMTextEncoder) and text.refresh_every > 0 else None

    def encode_news(self, ids, fresh_ids=None):
        """Encode các tin (loại trùng trong batch để đỡ tốn tính toán).

        fresh_ids: khi train với cache vector lịch sử, chỉ các tin này (ứng viên) chạy qua PLM.
        """
        uniq, inv = torch.unique(ids, return_inverse=True)
        cache = self.history_cache()
        if fresh_ids is not None and cache is not None and cache.ready and self.training:
            return self.news_encoder(uniq, torch.isin(uniq, fresh_ids))[inv]
        return self.news_encoder(uniq)[inv]

    # --- chấm điểm khi đã có vector tin
    def score_vectors(self, hist_vecs, hist_ids, cand_vecs, cand_ids, time, return_weights=False, popularity=None):
        """popularity: điểm phổ biến [B, C] tính sẵn bên ngoài (demo, cho bài không có trong số liệu của MIND)."""
        hist_mask = hist_ids != 0
        user, weights = self.user_encoder(hist_vecs, hist_mask)
        reg = None
        if self.user_encoder.candidate_aware_kind:
            cand_user, weights, reg = self.user_encoder.candidate_aware(hist_vecs, hist_mask, cand_vecs)
            if self.user_encoder.kind == "cand":
                cand_user = cand_user + user.unsqueeze(1)
            content = (cand_user * cand_vecs).sum(-1)
        else:
            content = torch.einsum("bd,bcd->bc", user, cand_vecs)
        scores = content.float()
        if self.coclick is not None:  # phần cá nhân hoá = nội dung + lọc cộng tác
            scores = scores + self.coclick(cand_ids, hist_ids, time)
        if self.recent_sim is not None:
            scores = scores + self.recent_sim(hist_vecs, hist_ids, cand_vecs)
        if self.popularity is not None:
            hist_len = hist_mask.sum(1, keepdim=True).float()
            eta = torch.sigmoid(self.gate(torch.cat([user.float(), torch.log1p(hist_len)], dim=-1)))
            if popularity is None:
                popularity = self.popularity(cand_ids, time)
            scores = (1 - eta) * scores + eta * popularity
        out = {"scores": scores, "user": user}
        if self.popularity is not None:
            out["eta"] = eta.squeeze(-1)  # mức dựa vào độ phổ biến của từng người dùng (0: hoàn toàn cá nhân hoá)
        if reg is not None:
            out["reg"] = reg
        if return_weights:
            out["weights"] = weights
        return out

    def history_contributions(self, hist_vecs, hist_ids, cand_vecs, weights):
        """Phần của từng tin đã đọc trong điểm nội dung của từng ứng viên: [B, C, H], tổng theo H đúng bằng điểm nội dung.

        Điểm nội dung = u . c với u = tổng_j w_j x_j (x_j: vector tin đã đọc cộng vector vị trí), nên đóng góp của tin j
        là w_j * (x_j . c). Khác trọng số w_j: đóng góp âm khi tin j kéo ứng viên ra xa. Chỉ đúng với user encoder
        miner và mean, nơi vector người dùng là tổng có trọng số của chính các vector lịch sử; loại khác trả về None.
        weights: [B, C, H] (candidate-aware) hoặc [B, H], đúng như score_vectors(return_weights=True) trả về."""
        enc = self.user_encoder
        if enc.kind not in ("miner", "mean"):
            return None
        mask = (hist_ids != 0).clone()
        mask[:, -1] = True  # cùng quy ước với UserEncoder
        x = enc.add_position(hist_vecs, mask)
        w = weights if weights.dim() == 3 else weights.unsqueeze(1)
        return w * torch.einsum("bhd,bcd->bch", x, cand_vecs)

    def forward(self, batch):
        hist, cands = batch["history"], batch["candidates"]
        B, H = hist.shape
        vecs = self.encode_news(torch.cat([hist.reshape(-1), cands.reshape(-1)]), cands.reshape(-1))
        hist_vecs, cand_vecs = vecs[: B * H].view(B, H, -1), vecs[B * H :].view(B, cands.shape[1], -1)
        out = self.score_vectors(hist_vecs, hist, cand_vecs, cands, batch["time"])
        out["hist_vecs"] = hist_vecs
        return out


def build_model(cfg, data, with_text=True):
    cache = None
    m = cfg["model"]
    if with_text and m["text_encoder"] == "plm" and "text" in m["views"] and m["plm"].get("finetune_layers") != "all":
        directory = cache_dir(data.dir, m["plm"])
        if not (directory / "meta.json").exists():  # ví dụ ablation chỉ dùng tiêu đề cần cache riêng
            build_cache(data, m["plm"], "cuda" if torch.cuda.is_available() else "cpu")
        cache = PLMCache(directory, m["plm"].get("cache_device", "cpu"))
    return NewsRecModel(cfg, data, cache, with_text)
