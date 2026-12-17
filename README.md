# Hệ gợi ý tin tức (News Recommender)

Đồ án môn **Hệ gợi ý (IT4613)**. Hệ thống gợi ý bản tin cá nhân hoá, huấn luyện và đánh giá trên
**MIND-large** của Microsoft News: 161k tin, 2,2 triệu impression train, 376k impression dev.

- **Input**: lịch sử click của user và nội dung tin (tiêu đề, tóm tắt, chuyên mục, entity Wikidata).
- **Output**: danh sách tin xếp hạng theo khả năng click, kèm lý do gợi ý ("Vì bạn đã đọc…").

## Mô hình đề xuất

Mục tiêu là tiến gần nhóm dẫn đầu [bảng xếp hạng MIND](https://msnews.github.io/) (AUC khoảng 73 trên tập
test), chứ không chỉ vượt NRMS trong slide L9 (AUC 67.76). Mô hình ghép thành phần của các mô hình đã công bố
(PLM-NR, MINER, PP-Rec, CL4SRec), cộng thêm lọc cộng tác item-based và gợi ý dựa trên ràng buộc trong demo.

```
title + abstract ─► PLM 768 chiều (cache tầng dưới, fine-tune 2–4 tầng trên) ─► attention ─┐
category, subcategory ─► embedding ──────────────────────────────────────────────────────────┼─► attention giữa các view ─► vector tin
entity Wikidata ─► TransE embedding (entity_embedding.vec) ──────────────────────────────────┘
lịch sử 50 tin + embedding vị trí ─► MINER: 32 vector sở thích, gộp theo từng ứng viên ─► vector user   (+ loss học tương phản)
cá nhân hoá = <user, tin> + điểm lọc cộng tác (đồ thị đồng-click của tập train)
              + w · độ giống với 5 tin vừa đọc   (w học được, có dấu, khởi tạo 0)
điểm = (1 − η) · cá nhân hoá + η · popularity(tin, thời điểm)     η do user quyết định (user mới → η lớn)
cuối cùng: ensemble nhiều loại mô hình, trọng số chọn bằng cross-fitting
```

| Thành phần | Lấy từ | Slide |
|---|---|---|
| News encoder PLM 768 chiều (bge-base / bert-base / roberta-base, chọn bằng thực nghiệm) | PLM-NR | L9 |
| Nhiều view: văn bản, chuyên mục, chuyên mục con, entity | NAML, DKN | L9 |
| User encoder đa sở thích, chấm theo từng ứng viên | MINER (hạng 4 leaderboard, AUC 72.75) | L9 |
| Embedding vị trí trong lịch sử (sở thích ngắn hạn) | LSTUR, SASRec | L6, L9 |
| Lọc cộng tác item-based: tin hay được đọc cùng nhau trong tập train (ảnh chụp theo ngày, không rò rỉ nhãn) | item-based CF | L2 |
| Độ giống với các tin vừa đọc, hệ số có dấu: kiểm chứng người đọc muốn đọc tiếp chủ đề hay muốn đổi chủ đề | [Wu et al., SIGIR 2022](https://arxiv.org/abs/2108.08984) | L9 |
| Độ phổ biến và độ mới, chỉ dùng dữ liệu **trước** thời điểm impression | PP-Rec, hybrid có trọng số | L7 |
| Học tương phản trên lịch sử đọc (mask, crop, reorder) | CL4SRec | L10 |
| Ensemble nhiều loại mô hình | lai song song có trọng số | L7 |
| Demo: gợi ý theo ràng buộc (chuyên mục, độ mới), tự nới lỏng khi không đủ tin | gợi ý dựa trên tri thức | L5 |

**Mọi lựa chọn thiết kế được quyết định bằng thực nghiệm trên MIND-small** (rẻ hơn khoảng 10 lần):
PLM → user encoder → cách huấn luyện; lệnh `select` ghi lựa chọn thắng vào `configs/selected.yaml`.
Ablation cũng chạy trên MIND-small. Chỉ cấu hình thắng chạy trên MIND-large (3 seed + ensemble).

## Giao thức đánh giá

- Độ đo **AUC, MRR, nDCG@5, nDCG@10** (L8), tính trên **toàn bộ ứng viên của mỗi impression gốc** giống
  script chính thức của MIND, rồi lấy trung bình theo impression. Báo cáo thêm hai nhóm: user đã có trong
  train (*overlap*) và user mới (*unseen*), như bảng của L9.
- Đánh giá trên **tập dev của MIND-large**. Tập test không công bố nhãn; bảng ở slide L9 là kết quả nộp
  leaderboard trên tập test, nên chỉ dùng để tham chiếu. So sánh chính là với **NRMS tự chạy lại** trong
  cùng điều kiện (`configs/nrms_glove.yaml`).
- Mô hình chính chạy **3 seed** (báo mean ± std) và có **paired bootstrap** theo impression để kiểm tra
  mức cải thiện có ý nghĩa thống kê không.
- Đặc trưng popularity chỉ đếm click và hiển thị ở các giờ **trước** giờ của impression, nên không dùng
  thông tin tương lai. Test `test_popularity_has_no_future_leakage` kiểm tra điều này.
- Đồ thị đồng-click của lọc cộng tác có **một ảnh chụp cho mỗi ngày**: impression ngày d chỉ dùng lịch sử và
  click train của các ngày trước d, nên click của chính impression đó (nhãn) không lọt vào đặc trưng CF. Dev,
  test và demo dùng ảnh chụp cuối. Test `test_coclick_snapshot_has_no_label_leakage` kiểm tra điều này.

Mốc cần vượt (slide L9, MIND-large test): NRMS AUC 67.76, MRR 33.05, nDCG@5 35.94, nDCG@10 41.63.

## Cài đặt

```bash
python -m venv .venv
.venv\Scripts\activate                     # Linux/macOS: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu    # máy có GPU: chọn bản CUDA
pip install -r requirements.txt
```

## Chạy

**Dữ liệu** (MIND trên HuggingFace là gated): đồng ý điều khoản ở
https://huggingface.co/datasets/yjw1029/MIND, tạo token Read rồi đăng nhập:

```bash
hf auth login
python scripts/download_mind.py --size large             # thêm --glove để có GloVe cho baseline NRMS
python -m newsrec.preprocess --size large                # thêm --glove data/raw/glove/glove.840B.300d.txt
```

**Huấn luyện** (cần GPU, nên dùng [notebooks/kaggle_train.ipynb](notebooks/kaggle_train.ipynb) trên Kaggle;
cần tiền xử lý cả `--size small` và `--size large`):

```bash
python -m newsrec.baselines                              # popularity, popularity 24h, TF-IDF (CPU)
python -m newsrec.experiments small_plm && python -m newsrec.experiments select small_plm
python -m newsrec.experiments small_user && python -m newsrec.experiments select small_user
python -m newsrec.experiments small_train && python -m newsrec.experiments select small_train
python -m newsrec.experiments small_ablation             # ablation trên MIND-small
python -m newsrec.experiments main --seeds 42 43 44      # MIND-large: NRMS tái lập + mô hình đề xuất
python -m newsrec.experiments ensemble_members           # thành viên khác loại cho ensemble
python -m newsrec.experiments                            # xem toàn bộ thực nghiệm
```

Cache PLM 768 chiều chiếm khoảng 5 GB (small) và 12 GB (large); đặt `NEWSREC_PLM_CACHE` để lưu ra
thư mục khác, `model.plm.cache_device=mmap` nếu thiếu RAM.

**Phân tích sau huấn luyện** (CPU, trên phần báo cáo của dev; số liệu của mục 5 trong báo cáo):

```bash
python -m newsrec.aspects        # AUC theo nhóm người dùng, tuổi tin, ngoài độ chính xác
python -m newsrec.new_items      # tin mới và tin chưa có click có được xếp tốt không -> runs/new_items.md
```

Mỗi run nằm trong `runs/<tên>_seed<seed>/`: `config.yaml`, `best.pt`, `metrics.json`, `dev_scores.npy`,
`news_vecs.npy`. Huấn luyện tự lưu `last.pt` khi chạm `train.time_limit_hours`; chạy lại cùng lệnh để tiếp tục.

**Bản cuối v3 trên Kaggle** ([notebooks/kaggle_v3.ipynb](notebooks/kaggle_v3.ipynb), cấu hình
[configs/v3.yaml](configs/v3.yaml)): fine-tune mọi tầng PLM (bge-base và E5-base-v2), lịch sử 100 tin, 64 token, cache vector
lịch sử kiểu SpeedyFeed để vừa sức GPU T4. Mỗi run kèm điểm tập test; các run được gộp thành ensemble. Notebook chạy được qua
nhiều phiên 9 giờ: checkpoint được đồng bộ lên một kho dataset riêng tư trên HuggingFace, mỗi phiên chạy lại là tiếp tục.
Dev chia theo thời gian: nửa đầu để chọn checkpoint và trọng số ensemble, mọi con số báo cáo tính trên nửa sau.

```bash
python -m newsrec.experiments v3 --only v3_bge --seeds 42      # chạy lại cùng lệnh để tiếp tục sau khi dừng
python -m newsrec.experiments v3 --only v3_e5 --seeds 42
python -m newsrec.analysis ensemble runs/v3_bge_seed42 runs/v3_e5_seed42 --name v3_ens --tune --test
python -m newsrec.analysis bootstrap runs/v3_ens runs/full_seed42   # so với run đầu (chỉ cần dữ liệu dev)
```

**Phân tích:**

```bash
python -m newsrec.analysis table                         # bảng mean ± std -> results.md
python -m newsrec.analysis ensemble runs/full_seed42 runs/full_attn_seed42 runs/recent_pop --name ens_all --tune
python -m newsrec.analysis bootstrap runs/full_seed42 runs/nrms_glove_seed42
```

**Demo web** (sau khi giải nén `results_package.zip` từ Kaggle vào thư mục repo):

```bash
uvicorn app.main:app
```

Mở http://127.0.0.1:8000. Demo gợi ý **bài báo mới** (lấy từ RSS) với ba mục:

- **Dành cho bạn:** 10 tin theo điểm của mô hình (run trong `NEWSREC_RUN`, mặc định `runs/full_seed42`), kèm điểm, lý do
  "Vì bạn đã đọc…" (tin đã đọc đóng góp dương nhiều nhất vào điểm nội dung) và nguồn ứng viên (chỉ hiện khi nguồn đã loại bớt tin). Trước mô hình là tầng chọn ứng viên, sau mô hình bỏ bản tin trùng nhau và
  tin trùng với tin vừa đọc.
- **Khám phá:** 5 tin được đọc nhiều nhất trong 24 giờ.
- **Từ người đọc giống bạn:** 5 tin theo lọc cộng tác dựa trên người dùng ([newsrec/usercf.py](newsrec/usercf.py)).

Chỉ gợi ý tin còn sống (đăng trong 72 giờ; trên MIND 93,3% số click rơi vào tin <= 72 giờ). Có bộ lọc chuyên mục, độ mới
(gợi ý dựa trên ràng buộc, báo lại nếu phải nới lỏng), chọn chủ đề cho người mới, 4 hồ sơ mẫu và người dùng MIND có lịch sử
thật. Click và chủ đề đã chọn được lưu vào `data/feedback.db`, nhưng demo tự xoá chúng mỗi lần khởi động và tắt (Ctrl+C) để chạy lại
luôn từ trạng thái sạch; đặt `NEWSREC_KEEP_STATE=1` để giữ lại. Trang `/results` hiển thị hệ thống chính (`runs/full_seed*`) và ablation trên
MIND-small (`runs_small/abl_*`), cùng giao thức với báo cáo. Kịch bản trình bày: [docs/kich-ban-demo.md](docs/kich-ban-demo.md).

**Lấy tin mới:** bấm "Lấy tin mới" (hoặc `python -m newsrec.crawl`). Bài lấy từ RSS của các báo tiếng Anh
([newsrec/crawl.py](newsrec/crawl.py)), rồi tải phần đầu trang bài để lấy thẻ toà soạn gắn (article:section, article:tag,
keywords, JSON-LD) và đổi sang chuyên mục MIND; báo chặn tải trang (BBC, NY Times) thì chỉ dùng thẻ RSS và đường dẫn. Trên 722 bài đã lấy: tải được 456 trang (63%), 101 bài đổi nhãn, số bài phải
dùng nhãn chung của nguồn cấp giảm từ 363 (50%) xuống 247 (34%). Bài được
mã hoá bằng chính news encoder ([newsrec/encode.py](newsrec/encode.py)) và lưu ở `data/crawled/`.

**Người đọc mô phỏng** ([newsrec/simulate.py](newsrec/simulate.py)). Bài mới chưa có người đọc thật, nên lượt đọc, Khám phá và
lọc cộng tác dùng log mô phỏng ở mức từng người đọc: 20.000 người dùng MIND thật (giữ lịch sử 2019 và cơ cấu chuyên mục) mở
trang theo giờ trong 4 ngày, thấy 12 tin còn sống và bấm với xác suất theo độ hợp chuyên mục, độ hấp dẫn của bài và tuổi bài
(tỉ lệ click khoảng 4% như MIND). Mỗi click gắn với một người đã được hiển thị tin đó, nên các số liệu nhất quán với nhau.
Nhánh độ phổ biến của mô hình xếp hạng nhận số lượt hiển thị và click theo giờ từ log này (cộng lượt bấm thật), nên người mới
cũng có "Dành cho bạn". Nhánh này học trên MIND gần như chỉ đo tỉ lệ click (Spearman 0,94), mà tin mới ở đây chỉ có ít lượt
hiển thị: thứ tự vì thế phản ánh giả định của mô phỏng, không phải hành vi đọc thật, và không dùng để đánh giá độ chính xác.

Khi khởi động, demo dịch giờ đăng của từng kho cùng một khoảng để bài mới nhất của kho đó trùng với lúc mở: không cần bấm
"Lấy tin mới" để có tin còn sống. File bài đã lưu không đổi.

**Kho tin của tập test MIND-large** ([newsrec/teststore.py](newsrec/teststore.py)). Ngoài bài RSS, demo nạp các tin chỉ xuất
hiện trong tuần test (16 đến 22/11/2019), tức tin mà mô hình chưa từng có vector. MIND không ghi giờ đăng, nên giờ đăng là lần
hiển thị đầu tiên của tin trong tập test, và chỉ lấy tin xuất hiện lần đầu trong 96 giờ cuối của tuần (ở những ngày đầu,
tin cũ lần đầu có mặt trong test sẽ bị tính nhầm là tin mới): 17.110 tin. Kho này được dịch về hiện tại riêng, một lần lúc
khởi động, nên các bài của nó già đi theo giờ thật; không đụng đến kho RSS và file `data/crawled/`. Tin test không có ảnh và
link bài (link gốc của MIND đã chết), tiêu đề chỉ ghi nhận lượt đọc. Chạy một lần để tạo kho, lần khởi động đầu tiên sẽ mã hoá
vector (CPU khoảng 29 bài/giây, lưu cache theo đoạn nên bị ngắt vẫn chạy tiếp được):

    python scripts/download_mind.py --size large          # hoặc tự đặt MINDlarge_test vào data/raw/mind_large/test
    python -m newsrec.teststore --raw data/raw/mind_large/test --out data/test_store
    uvicorn app.main:app

**Tầng chọn ứng viên** ([newsrec/candidates.py](newsrec/candidates.py)). Như YouTube và Twitter/X, mô hình xếp hạng không chấm
cả kho: 4 nguồn truy xuất (500 hợp sở thích theo max tích vô hướng với 32 vector sở thích MINER, 1.000 đang nổi, 100 đọc cùng,
100 mới nhất). Đo trên dev MIND-large (`python -m newsrec.candidates`, kết quả ở `runs/candidates.md`): 1.512 ứng viên giữ 86,0%
số tin được click (cả kho còn sống 11.846 tin: 91,7%). Recall đo trên log nên ưu ái nguồn đang nổi (thiên lệch do hiển thị).

**Quy tắc sau mô hình** ([newsrec/heuristics.py](newsrec/heuristics.py), đo bằng `python -m newsrec.heuristics`, kết quả ở
`runs/heuristics.md`): bỏ bản tin trùng nhau (cosine giữa hai vector tin > 0,96) và tin trùng với một trong 20 tin vừa đọc nếu
hai bài đăng cách nhau không quá 24 giờ. Trên MIND, tin trùng với tin đã đọc mà đăng cách xa thường là số sau của một chuyên mục
định kỳ và người đọc vẫn bấm (tỉ lệ click 8,6%), nên có điều kiện 24 giờ. Phép đo thêm (chưa dùng trong demo): tin đã hiện mà
không được bấm thì lần sau tỉ lệ click giảm từ 4,33% xuống 2,58%, và trừ điểm các tin này tăng AUC từ 71,74 lên 72,52.

## Test

```bash
python -m pytest
```

Test chạy trên bộ dữ liệu giả lập cùng định dạng MIND và một BERT tí hon tạo ngay trên máy, nên không cần
tải gì. Phạm vi test: tiền xử lý, không rò rỉ thời gian, các biến thể mô hình, huấn luyện có resume, baseline,
ensemble, bootstrap và demo web.

## Cấu trúc

```
newsrec/
  mind.py         đọc news.tsv, behaviors.tsv, entity_embedding.vec
  preprocess.py   chuyển MIND thành mảng numpy phẳng (data/processed/mind_large)
  crawl.py        lấy bài báo mới từ RSS cho demo
  simulate.py     người đọc mô phỏng cho bài mới (log hiển thị và click của từng người)
  usercf.py       lọc cộng tác dựa trên người dùng cho mục "Từ người đọc giống bạn"
  candidates.py   tầng chọn ứng viên (4 nguồn truy xuất) và phép đo recall trên dev
  heuristics.py   quy tắc sau mô hình (bỏ bản tin trùng, tin trùng với tin vừa đọc) và phép đo trên dev
  encode.py       mã hoá bài mới bằng news encoder đã huấn luyện
  data.py         nạp dữ liệu, dataset sampled / listwise
  plm_cache.py    cache hidden state của PLM
  model.py        news encoder, user encoder, popularity, mô hình đầy đủ
  losses.py       ranking loss, học tương phản
  train.py        huấn luyện (AMP, warmup, resume, chọn checkpoint theo AUC dev)
  evaluate.py     chấm điểm toàn bộ impression, độ đo theo nhóm user, file nộp leaderboard
  metrics.py      AUC, MRR, nDCG
  baselines.py    popularity, popularity 24h, TF-IDF
  experiments.py  danh sách thực nghiệm (main, ablation) và trình chạy
  analysis.py     bảng kết quả, ensemble, paired bootstrap
configs/          base.yaml (mô hình đề xuất), nrms_glove.yaml, naml_glove.yaml
app/              demo FastAPI + giao diện web + trang kết quả
notebooks/        kaggle_train.ipynb
scripts/          tải dữ liệu
tests/
docs/             đề xuất đề tài
```

## Tài liệu tham khảo

- Wu et al. 2019. *Neural News Recommendation with Multi-Head Self-Attention* (NRMS). EMNLP.
- Wu et al. 2019. *Neural News Recommendation with Attentive Multi-View Learning* (NAML). IJCAI.
- Wu et al. 2020. *MIND: A Large-scale Dataset for News Recommendation*. ACL.
- Wu et al. 2021. *Empowering News Recommendation with Pre-trained Language Models* (PLM-NR). SIGIR.
- Qi et al. 2021. *PP-Rec: News Recommendation with Personalized User Interest and Time-aware News Popularity*. ACL.
- Xie et al. 2022. *Contrastive Learning for Sequential Recommendation* (CL4Rec). ICDE.
- Iana et al. 2023. *Simplifying Content-Based Neural News Recommendation: On User Modeling and Training Objectives*. SIGIR.
- Li et al. 2022. *MINER: Multi-Interest Matching Network for News Recommendation*. ACL.
- Xiao et al. 2023. *C-Pack: Packaged Resources To Advance General Chinese Embedding* (BGE). PLM mặc định: `BAAI/bge-base-en-v1.5`.
