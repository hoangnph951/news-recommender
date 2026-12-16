"""Mã hoá bài báo mới (không có trong MIND) bằng news encoder đã huấn luyện.

Demo bình thường chỉ dùng vector tin đã tính sẵn (news_vecs.npy). Bài crawl về chưa có vector, nên dựng lại news
encoder từ best.pt: các tầng PLM được fine-tune, lớp gộp token và các view lấy từ checkpoint; các tầng PLM bên dưới
(đóng băng khi huấn luyện, không lưu trong checkpoint) lấy từ mô hình pretrain gốc.
"""
from pathlib import Path

import numpy as np
import torch

from newsrec.model import NewsEncoder, PLMTextEncoder
from newsrec.plm_cache import DEFAULTS, load_plm, plm_path, transformer_layers


class ArticleEncoder:
    def __init__(self, cfg, data, run_dir):
        from transformers import AutoTokenizer

        m = cfg["model"]
        if m["text_encoder"] != "plm" or "text" not in m["views"]:
            raise ValueError("Mã hoá bài mới chỉ hỗ trợ mô hình dùng text_encoder = plm")
        self.plm = {**DEFAULTS, **m["plm"]}
        self.categories, self.subcategories = data.meta["categories"], data.meta["subcategories"]
        self.num_entities = data.news["entities"].shape[1]
        self.tokenizer = AutoTokenizer.from_pretrained(plm_path(self.plm["name"]))
        full = load_plm(self.plm["name"])
        layers = list(transformer_layers(full))
        empty = np.zeros((1, self.plm["max_len"]), np.int64)
        text = PLMTextEncoder(None, m["news_dim"], {**self.plm, "history_top_layers": 0, "freeze": False}, layers,
                              embeddings=full.embeddings, hidden_size=full.config.hidden_size,
                              tokens={"input_ids": empty, "token_type_ids": empty, "attention_mask": empty > 0})
        self.encoder = NewsEncoder(text, data.news, data.entity_emb, m["news_dim"], m["views"])

        state = torch.load(Path(run_dir) / "best.pt", map_location="cpu")["model"]
        state = {k.removeprefix("news_encoder."): v for k, v in state.items() if k.startswith("news_encoder.")}
        # Checkpoint đánh số các tầng được fine-tune từ 0; ở đây chúng là những tầng TRÊN CÙNG của PLM đầy đủ
        saved = {int(k.split(".")[2]) for k in state if k.startswith("text.layers.")}
        frozen = len(layers) - len(saved)
        renamed = {}
        for key, value in state.items():
            if key.startswith("text.layers."):
                parts = key.split(".")
                parts[2] = str(int(parts[2]) + frozen)
                key = ".".join(parts)
            renamed[key] = value
        missing, unexpected = self.encoder.load_state_dict(renamed, strict=False)
        pretrained = tuple(["text.embeddings."] + [f"text.layers.{i}." for i in range(frozen)])
        missing = [k for k in missing if not k.startswith(pretrained)]
        if missing or unexpected:
            raise ValueError(f"best.pt không khớp news encoder: thiếu {missing[:3]}, thừa {unexpected[:3]}")
        self.encoder.eval()

    @torch.no_grad()
    def __call__(self, articles, entities=None, batch_size=32):
        """articles: list dict title, abstract, category, subcategory. entities: [n, K] chỉ số entity của MIND,
        mặc định không có (bài crawl về chưa được gắn entity). Trả về [n, news_dim] float32."""
        if not articles:
            return np.zeros((0, self.encoder.text.out_dim), np.float32)
        if entities is None:
            entities = np.zeros((len(articles), self.num_entities), np.int64)
        out = []
        text, enc = self.encoder.text, self.encoder
        for start in range(0, len(articles), batch_size):
            batch = articles[start : start + batch_size]
            pair = [a["abstract"] for a in batch] if self.plm["fields"] == "title_abstract" else None
            tokens = self.tokenizer([a["title"] for a in batch], pair, max_length=self.plm["max_len"], truncation=True,
                                    padding="max_length", return_tensors="pt")
            text.tok_input_ids = tokens["input_ids"]
            text.tok_token_type_ids = tokens.get("token_type_ids", torch.zeros_like(tokens["input_ids"]))
            text.tok_attention_mask = tokens["attention_mask"].bool()
            # chuyên mục lạ (MIND không có) -> 0
            enc.category = torch.tensor([self.categories.get(a["category"], 0) for a in batch])
            enc.subcategory = torch.tensor([self.subcategories.get(a["subcategory"], 0) for a in batch])
            enc.entities = torch.as_tensor(np.asarray(entities[start : start + batch_size]), dtype=torch.long)
            out.append(enc(torch.arange(len(batch))).float().numpy())
        return np.concatenate(out)
