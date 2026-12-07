# Kiểm toán mã nguồn D:\news-recommender theo checklist vấn đề của hệ gợi ý tin tức

Phạm vi: working tree nhánh `de-xuat-v2` ngày 2026-11-09, gồm cả thay đổi chưa commit (đồ thị đồng-click theo ngày). Mọi phán quyết dựa trên code đã đọc, không dựa trên README.

**Điều kiện kiểm toán.** Máy này không có `data/`, `runs/`, `runs_small/`, nên không có MIND thật và không có run nào hoàn tất. Vì vậy **hiệu quả của mọi cơ chế đều chưa đo được**; không một dòng nào dưới đây có nghĩa "tốt hơn". `pytest -q`: 42 passed trong 12,67 giây, nhưng tests chạy trên dữ liệu giả lập 30 tin (`tests/conftest.py:22-27, 63-65`) nên chỉ chứng minh code chạy đúng logic, không chứng minh hiệu quả. Ngoài test có sẵn, tôi chạy một script dò (probe) ngoài repo, chỉ dùng thư mục tạm, không huấn luyện; các dòng "probe" là kết quả thực thi của script đó. Không file nào trong repo bị sửa ngoài file ghi chú này.

**Quy ước phán quyết** (nói về cơ chế trong code, không nói về hiệu quả): ĐÃ GIẢI QUYẾT = có cơ chế bao đúng vấn đề; GIẢI QUYẾT MỘT PHẦN = có cơ chế nhưng hở phạm vi; CHƯA GIẢI QUYẾT = không có cơ chế; KHÔNG ÁP DỤNG = dữ liệu không có trường đó.

**Mức bằng chứng:** **[T]** đã cài và có test (dữ liệu giả lập); **[C]** đã cài nhưng không có test riêng, chưa kiểm chứng trên dữ liệu thật; **[D]** chỉ tuyên bố trong tài liệu; **[N]** không có trong code.

## A. Mô hình hoá

### Kết luận nhanh (Takeaway)
22 mục: 1 ĐÃ GIẢI QUYẾT, 13 MỘT PHẦN, 6 CHƯA, 2 KHÔNG ÁP DỤNG. Điểm mạnh về mặt cơ chế là biểu diễn tin theo nội dung, biểu diễn user suy ra từ lịch sử (không dùng ID), đa sở thích và đặc trưng thời gian có kiểm soát rò rỉ. Điểm yếu là các cơ chế thời gian chỉ tồn tại ở chế độ offline; demo có đồng hồ đóng băng và kho tin tĩnh.

### Phát hiện có dẫn chứng (Cited Findings)

| Mục | Phán quyết | Cơ chế thực tế | Bằng chứng | Mức | Khoảng trống còn lại |
|---|---|---|---|---|---|
| Item cold-start | MỘT PHẦN | Vector tin chỉ từ nội dung (văn bản, chuyên mục, entity), không có embedding theo ID tin; CF bằng 0 khi chưa có cạnh; cờ "chưa từng hiển thị trước t" | `newsrec/model.py:109-142`, `:267`, `:278-281`; `newsrec/preprocess.py:156-158` | C | Fixture dùng chung 30 tin cho mọi split nên không có test tin chưa thấy; không báo cáo theo nhóm tin mới; embedding chuyên mục chỉ xuất hiện ở dev/test không được huấn luyện (`preprocess.py:166-167`). Demo không có đường nạp tin mới (mục D) |
| Tin rất mới, vòng đời tin | MỘT PHẦN | 4 cửa sổ 1/6/24/72 giờ (click, hiển thị, CTR làm trơn), tuổi tin, trộn bằng cổng η | `model.py:243`, `:257-268`, `:395-398` | T (chỉ cửa sổ, `tests/test_pipeline.py:46-54`), C (tuổi tin) | MIND không có giờ đăng; "tuổi" là giờ hiển thị đầu tiên (`model.py:251-253`). Không có TTL. Demo mặc định xét cả kho, lọc độ mới chỉ khi người dùng chọn (`app/main.py:117-118`, `app/static/index.html:24-31`); xem phát hiện F2 |
| User cold-start, lịch sử rỗng | MỘT PHẦN | Ép `mask[:, -1] = True` để dùng vector của tin padding; đầu vào cổng η có `log1p(độ dài lịch sử)`; CF và độ giống tin vừa đọc về 0; demo cho chọn chuyên mục | `model.py:206-207`, `:219-220`, `:396-397`, `:334`, `:306`; `app/main.py:106-130`; `index.html:22` | T (trả đủ 10 tin, `tests/test_app.py:35`; ràng buộc, `tests/test_cf_and_constraints.py:100-115`) | "User mới → η lớn" chỉ là tuyên bố [D] (`README.md:22`, `docs/kich-ban-thuyet-trinh.md:234-235`): η học tự do, không có ràng buộc đơn điệu; test chỉ kiểm 0 ≤ η ≤ 1 (`test_app.py:55`) |
| User lịch sử ngắn, user chưa thấy | MỘT PHẦN | Không có embedding ID user; `user` chỉ dùng để chia nhóm báo cáo | `newsrec/evaluate.py:70-74`; `model.py:146-232`; `preprocess.py:207` | C | Không có báo cáo theo độ dài lịch sử; nhóm `unseen` không đồng nghĩa cold-start (F3) |
| Người dùng ẩn danh/phiên | MỘT PHẦN | Về nguyên tắc chỉ cần chuỗi tin là có vector user; `user_id` là chuỗi tuỳ ý | `app/main.py:88-94`, `:192`; `index.html:13` | C, probe | Không có session/cookie. `__new__` là một danh tính dùng chung và lưu vĩnh viễn (F6) |
| Độ thưa | MỘT PHẦN | Nội dung cộng CF top-20 láng giềng, cửa sổ đồng-click 3 tin, cosine | `preprocess.py:98-146`; `model.py:303-311` | T | Chỉ in độ phủ khi tiền xử lý (`preprocess.py:232-233`), không đánh giá theo mức thưa |
| Phản hồi ngầm nhiễu, clickbait | CHƯA | Chỉ chọn mẫu âm trong cùng impression; dùng tóm tắt chỉ là tác dụng phụ; học tương phản được giải thích là chống click nhầm | `newsrec/data.py:3`, `:141-143`; `docs/kich-ban-thuyet-trinh.md:144`, `:190-191` | D | Không có nhãn chất lượng click, không có phát hiện clickbait, không có khử nhiễu mẫu |
| Dwell time | KHÔNG ÁP DỤNG | Schema MIND không có trường này | `newsrec/mind.py:13` | N | Demo cũng không ghi (`app/main.py:68`, `:193`), nên không tích luỹ được về sau |
| Phản hồi tiêu cực tường minh | CHƯA | Không có endpoint dislike/ẩn tin | `app/main.py:228-278`; `index.html:55` | N | Chỉ có phản hồi ngầm từ tin không click |
| Thiên lệch vị trí và phơi bày | CHƯA | Đọc impression bỏ qua vị trí; mẫu âm chỉ lấy tin đã hiển thị, đây là chọn mẫu chứ không phải hiệu chỉnh | `newsrec/mind.py:50-53`; `data.py:141` | N | Không có IPS, không có propensity; demo không ghi log hiển thị |
| Hiểu nội dung (tiêu đề, tóm tắt, entity, ảnh) | MỘT PHẦN | PLM trên tiêu đề + tóm tắt; GloVe chỉ tiêu đề; entity TransE tối đa 8, gộp trung bình; chuyên mục, chuyên mục con; attention giữa các view | `newsrec/plm_cache.py:72-74`; `configs/base.yaml:11-15`; `model.py:63`, `:120-142`; `preprocess.py:179-182` | T (chạy được, `test_pipeline.py:68-93`) | Không ảnh, không thân bài. Ablation có khai báo (`newsrec/experiments.py:51-53`) nhưng chưa chạy. Ngưỡng tin cậy entity là 0 (`mind.py:56`) |
| Đa ngôn ngữ, tiếng Việt | CHƯA | PLM cả 3 lựa chọn đều tiếng Anh; TF-IDF `stop_words="english"`; GloVe tiếng Anh | `experiments.py:29`; `newsrec/baselines.py:39`; `configs/base.yaml:13`; `docs/kich-ban-thuyet-trinh.md:341-343` | N | `plm.name` đổi được nhưng chỉ cho kiến trúc BERT/RoBERTa (`plm_cache.py:44-48`). Không có dữ liệu, tokenizer hay entity tiếng Việt; chỉ giao diện là tiếng Việt |
| Đa sở thích | ĐÃ GIẢI QUYẾT | MINER 32 vector qua poly attention, gộp theo ứng viên, phạt giống nhau | `model.py:166-171`, `:190-203`, `:223-227`; `newsrec/train.py:128-129` | T (chỉ kiểm hình dạng, `test_pipeline.py:140-150`) | Hiệu quả chưa đo; nhóm so sánh `small_user` chưa chạy (`experiments.py:36-41`) |
| Ngắn hạn và dài hạn | MỘT PHẦN | Embedding vị trí trên lịch sử pad trái; cắt còn 50 tin gần nhất | `model.py:152-157`, `:179-183`; `data.py:105-111` | T (`test_pipeline.py:186-198`) | Không có vector dài hạn riêng; tin cũ hơn 50 bị bỏ. Ablation có khai báo (`experiments.py:55`) |
| Trôi sở thích | MỘT PHẦN | Gián tiếp qua vị trí và độ giống với 5 tin vừa đọc | `model.py:315-337`; `mind.py:35` | C | History của MIND không có thời điểm, nên không có suy giảm theo thời gian thật |
| Hành vi tuần tự | MỘT PHẦN | Embedding vị trí. Đường MINER không đi qua self-attention (`contextualize` chỉ dùng cho `attn`/`cand`) | `model.py:185-188`, `:212-214`, `:223-227` | T | Đây là lựa chọn nhẹ có chủ ý (`docs/kich-ban-thuyet-trinh.md:168-170`); xung đột với phép reorder (F4) |
| Đa dạng theo thời gian | MỘT PHẦN | Cosine lớn nhất với 5 tin gần nhất, nhân hệ số có dấu toàn cục, khởi tạo 0 | `model.py:315-337`, `:393-394`; `configs/base.yaml:36`; `train.py:160-161` | T (`tests/test_recent_similarity.py`) | Là đặc trưng độ liên quan, không phải rerank; một hệ số chung cho mọi user; giá trị học được có thể bị mất (F11) |
| Thiên lệch độ phổ biến | CHƯA | Mô hình cộng thêm popularity có chủ ý; không khử thiên lệch | `model.py:395-398` | N | Không có độ đo long-tail, không phạt tin phổ biến |
| Tin nóng (breaking news) | MỘT PHẦN | Chỉ offline: cửa sổ 1 giờ, độ phân giải theo giờ | `model.py:243`; `preprocess.py:206` | C | Không phát hiện bùng phát; demo không cập nhật popularity (mục D) |
| Vị trí địa lý, thiết bị | KHÔNG ÁP DỤNG | Schema MIND không có | `mind.py:13` | N | Không có đặc trưng ngữ cảnh; `time` chỉ dùng để tra popularity và ảnh chụp CF |
| Tin trùng/gần trùng | CHƯA | Chỉ loại trùng theo `news_id`; `torch.unique` ở encoder chỉ để đỡ tính toán | `preprocess.py:157`; `model.py:373-376`; `app/main.py:165-166` | N | Không so tiêu đề hay vector |
| Lặp lại tin đã đọc | MỘT PHẦN | Demo loại tin trong lịch sử | `app/main.py:142`, `:159-161`; `test_app.py:29`, `:34` | T | Tin đã hiển thị mà không click không được theo dõi; lịch sử có thể thiếu click (F12) |

### Suy luận (Inferences)
- Vì không dùng ID user, nhóm `overlap`/`unseen` khác nhau chủ yếu ở lịch sử, không ở biểu diễn; do đó phân tích nhóm này ít có khả năng làm rõ khả năng cold-start.
- Cộng popularity vào điểm trong khi loss chỉ tối ưu click làm cho thiên lệch phổ biến có thể tăng; đây là suy luận từ cấu trúc, chưa có số đo.

### Khoảng trống (Gaps)
- Không kiểm được tỷ lệ tin chỉ xuất hiện trong lịch sử, tỷ lệ lịch sử rỗng, vì không có MIND thật.
- Không kiểm được cột History của MIND có cập nhật trong cùng một split hay không; điều này quyết định mức nghiêm trọng của F12 và phần dư rò rỉ ở mục C.

## B. Xã hội và trách nhiệm

### Kết luận nhanh (Takeaway)
11 mục: 2 MỘT PHẦN (giải thích, quyền kiểm soát), 9 CHƯA. Repo không có bất kỳ rerank đa dạng, tín hiệu nguồn tin, công cụ biên tập, cơ chế đồng ý, xoá dữ liệu hay xác thực nào. Tìm kiếm từ khoá `diversity`, `coverage`, `novelty`, `ILD`, `clickbait`, `credib`, `fairness`, `sentiment`, `consent`, `rate limit`, `propensity`, `bandit` trên code cho không có kết quả liên quan.

### Phát hiện có dẫn chứng (Cited Findings)

| Mục | Phán quyết | Cơ chế thực tế | Bằng chứng | Mức | Khoảng trống còn lại |
|---|---|---|---|---|---|
| Bong bóng lọc | CHƯA | Chỉ có bộ lọc do người dùng tự chọn | `app/main.py:106-130` | N | Không can thiệp đa dạng; hệ số `recent_sim` nếu học ra dương còn ưu tiên tin giống tin vừa đọc |
| Đa dạng trong danh sách, đa dạng chuẩn mực | CHƯA | Chọn top-k độc lập theo điểm | `app/main.py:164-166`; `newsrec/metrics.py:8` | N | Không MMR/DPP, không độ đo đa dạng |
| Tin giả, uy tín nguồn | CHƯA | Schema tin không có nhà xuất bản; `url` chỉ để hiển thị | `newsrec/mind.py:9-12`; `app/main.py:96-99` | N | Không có tín hiệu nguồn |
| Khuếch đại clickbait | CHƯA | Mục tiêu chỉ là click; popularity theo click được cộng vào điểm | `newsrec/train.py:123`; `newsrec/model.py:398` | N | Lập luận "tóm tắt bù cho giật tít" chỉ là tuyên bố [D] (`docs/kich-ban-thuyet-trinh.md:144`) |
| Phân cực, cảm xúc | CHƯA | Không có đặc trưng hay độ đo | Không có code liên quan | N | |
| Công bằng nhà cung cấp | CHƯA | Không có trường nhà cung cấp, không có độ đo phơi bày | `mind.py:9-12` | N | |
| Kiểm soát biên tập | CHƯA | Không có ghim, chặn, cấm chủ đề | Toàn bộ route ở `app/main.py:228-278` | N | |
| Giải thích, minh bạch | MỘT PHẦN | "Vì bạn đã đọc" từ 3 tin có attention cao nhất; "Người đọc X cũng đọc" từ đồ thị; hiện trọng số η | `app/main.py:132-137`, `:170-184`; `index.html:47-50`, `:65` | T (có `because`, `test_app.py:56`); `also_read` không có test | Attention không chứng minh được lý do thật; `also_read` hiện kể cả khi trọng số CF học ra âm hoặc gần 0 và xét toàn bộ lịch sử chứ không phải 50 tin mô hình thấy (F14) |
| Quyền kiểm soát | MỘT PHẦN | Chọn chuyên mục và độ mới, hệ thống báo khi nới lỏng | `app/main.py:106-130`; `index.html:20-34`, `:66-68`; `test_cf_and_constraints.py:100-115` | T | Không xoá lịch sử, không "ít tin như này", không tuỳ chỉnh mức phổ biến |
| Quyền riêng tư | CHƯA | `data/feedback.db` có bảng `clicks(user TEXT, news_id TEXT, ts REAL)`; lưu `user_id` thô, vĩnh viễn; nạp lại toàn bộ khi khởi động | `app/main.py:67-72`, `:193-194`; probe: schema và dòng ghi đúng như vậy | N | Không có đồng ý, không có API xoá, không ẩn danh/băm, không thời hạn lưu. `/api/history` trả lịch sử của bất kỳ `user_id` nào (`app/main.py:249-252`), `/api/users` liệt kê ID (`:244-246`). `data/` nằm trong `.gitignore` nên ít nhất không bị commit |
| Bảo mật, xác thực, chống thao túng | CHƯA | Không xác thực, không CSRF, không giới hạn tần suất. Tốt: SQL tham số hoá (`main.py:193`), escape HTML (`index.html:41`), demo mặc định chạy ở 127.0.0.1 (`main.py:5`) | `app/main.py:223-272` | N, probe | Ai cũng ghi click cho bất kỳ `user_id` nào, kể cả chuỗi lạ; `k`, `limit` không chặn trên (`main.py:245`, `:250`, `:256`); `self.extra` tăng không giới hạn. Click không đổi được CF hay popularity (probe: đồ thị không đổi sau 50 click), nên thao túng toàn cục bị chặn một cách vô tình, còn lịch sử từng user thì bị đầu độc được |

### Suy luận (Inferences)
- Với phạm vi bài tập lớn, thiếu xác thực chấp nhận được khi chạy trên máy cá nhân; nếu mở ra mạng thì `/api/history` thành rò rỉ dữ liệu theo từng người dùng ngay lập tức.
- Vì demo không log danh sách hiển thị, ngay cả sau này cũng không tính lại được phơi bày hay đa dạng từ `feedback.db`.

### Khoảng trống (Gaps)
- Không đánh giá được mức bong bóng lọc hay khuếch đại clickbait của mô hình: cần run hoàn tất và độ đo chưa tồn tại.

## C. Đánh giá

### Kết luận nhanh (Takeaway)
13 dòng: 4 ĐÃ GIẢI QUYẾT, 4 MỘT PHẦN, 5 CHƯA. Việc chống rò rỉ đặc trưng được làm cẩn thận và có test. Vấn đề lớn nhất nằm ở quy trình: dev vừa dùng để chọn checkpoint, chọn cấu hình, vừa là số báo cáo, và không có tập hold-out sạch nào; đồng thời nhóm `unseen` không đo cold-start.

### Phát hiện có dẫn chứng (Cited Findings)

| Mục | Phán quyết | Cơ chế thực tế | Bằng chứng | Mức | Khoảng trống còn lại |
|---|---|---|---|---|---|
| Chia theo thời gian | ĐÃ GIẢI QUYẾT | Giữ nguyên split theo thời gian của MIND; quy về giờ từ mốc nhỏ nhất | `newsrec/preprocess.py:194-221`; `tests/test_pipeline.py:29` | T | Không có assert split không chồng giờ; chưa kiểm trên MIND thật |
| Rò rỉ popularity | ĐÃ GIẢI QUYẾT | Tổng tích luỹ có cột 0 đầu nên chỉ đếm `[t-w, t)`, loại giờ hiện tại. Đã kiểm `first_seen` lấy trên toàn ma trận: với ứng viên đang hiển thị ở t thì `first ≤ t`, nên chỉ tương đương "chưa có hiển thị trước t", không rò rỉ | `newsrec/model.py:248`, `:258-268`; `test_pipeline.py:46-54` | T | Nếu giờ dev chồng giờ train thì click dev lọt vào đặc trưng train; đặc trưng có độ phân giải theo giờ |
| Rò rỉ đồng-click, kể cả cùng ngày | ĐÃ GIẢI QUYẾT | Ảnh chụp k chỉ gồm lần đọc `avail ≤ k`; click ngày d có `avail = d - first_day + 1` nên chỉ vào ảnh chụp của ngày sau; cặp lấy `max` thời điểm; dev, test và demo dùng ảnh cuối (chỉ train) | `preprocess.py:107-146`, `:224-231`; `model.py:299-307`; `tests/test_cf_and_constraints.py:41-78` | T; probe: train dùng ảnh 0, dev dùng ảnh 1 | Phần dư: lịch sử được gán `avail = 0` theo giả định "đọc trước cả tập" (`preprocess.py:81`, `:229`). Test dùng lại đúng `user_sequences` nên không phát hiện được nếu giả định sai |
| Chọn checkpoint trên tập con dev | CHƯA | `best.pt` chọn theo AUC trên 50.000 impression cố định của dev; số báo cáo tính trên toàn dev **bao gồm tập con đó** | `newsrec/train.py:65-67`, `:96-104`, `:154-157`; `configs/base.yaml:57-58` | N | Số dev bị nhiễm do chọn checkpoint. README ghi 376k impression dev nên tập con là khoảng 13% trên MIND-large; trên MIND-small tỷ lệ cao hơn nhiều. Chưa định lượng được độ lệch |
| Sampled so với full metrics | ĐÃ GIẢI QUYẾT | Xếp hạng toàn bộ ứng viên mỗi impression gốc, không lấy mẫu lại | `newsrec/metrics.py:3-4`, `:44-46`; `newsrec/evaluate.py:40-50`; `tests/test_metrics.py` | T | Vẫn chỉ trong danh sách đã hiển thị, không có đánh giá toàn kho |
| Khoảng cách offline-online | CHƯA | Không có thí nghiệm online; demo không ghi log hiển thị nên không tính được CTR | `app/main.py:68`, `:193` | N | |
| Đánh giá phản thực | CHƯA | Không có IPS/DR; dữ liệu không có propensity | `newsrec/mind.py:13` | N | |
| Tái lập | MỘT PHẦN | Seed `random`/`numpy`/`torch`; lưu `config.yaml`; sampler theo (seed, epoch); checkpoint giữ RNG Python và torch CPU | `train.py:31-34`, `:58`, `:94`; `newsrec/data.py:185-195` | T (resume) | `requirements.txt` chỉ có khoảng phiên bản, không có lockfile; không `cudnn.deterministic`; RNG CUDA không lưu; không ghi commit hay hash dữ liệu; PLM không ghim revision (`plm_cache.py:41`, `:58`) |
| Baseline, gồm recency/popularity | MỘT PHẦN | Popularity toàn train, popularity 24 giờ, TF-IDF, NRMS-GloVe tái lập | `baselines.py:22-54`; `experiments.py:50`, `:66` | T | Không có baseline chỉ theo độ mới; `configs/naml_glove.yaml` tồn tại nhưng không nằm trong nhóm thực nghiệm nào và không có test build (`experiments.py:32-73`, `test_pipeline.py:132-137`) |
| Kiểm định thống kê | MỘT PHẦN | Paired bootstrap theo impression, CI95 và p một phía; 3 seed ở nhóm `main` | `analysis.py:128-142`; `README.md:51-52`; `test_pipeline.py:128-129` | T | Lấy mẫu lại theo impression, không theo user, nên bỏ qua tương quan cùng user; không hiệu chỉnh so sánh nhiều lần; so một cặp run, không qua các seed; nhóm small mặc định 1 seed (`experiments.py:130`) nên `select` có thể chọn theo nhiễu |
| Độ đo ngoài độ chính xác | CHƯA | Chỉ AUC, MRR, nDCG@5, nDCG@10 | `metrics.py:8` | N | |
| Báo cáo nhóm user mới | MỘT PHẦN | `overlap` (user có trong train) và `unseen` (`user == 0`) | `evaluate.py:71-74`; `preprocess.py:207` | T | `unseen` không có nghĩa lịch sử rỗng; không có nhóm theo độ dài lịch sử; không có nhóm tin mới (F3) |
| Chọn cấu hình trên MIND-small có thể trùng dev MIND-large | CHƯA | `select` chọn theo AUC dev của MIND-small, ablation dùng cùng dev đó, rồi báo cáo trên dev MIND-large; không kiểm tra giao user/impression | `experiments.py:6-12`, `:102-123`; `notebooks/kaggle_train.ipynb` ô 7, 9, 11 | N | Code không kiểm tra trùng lặp và không có dữ liệu để đo. Tập test không có nhãn; đường nộp leaderboard là tuỳ chọn (`base.yaml:65`) |

### Suy luận (Inferences)
- Chọn checkpoint trên tập con chỉ thổi phồng số báo cáo ở mức có thể nhỏ, nhưng so sánh giữa các mô hình cùng bị ảnh hưởng theo cách giống nhau nên so sánh tương đối bị hại ít hơn số tuyệt đối. Đây là suy luận, chưa đo.
- Đồng-click ở dev chỉ có click train, còn popularity ở dev có click của các giờ trước trong dev. Điều này không phải rò rỉ nhưng là bất đối xứng: CF ở dev cố định, popularity thì giả lập streaming.

### Khoảng trống (Gaps)
- Không biết thực tế dev MIND-small giao bao nhiêu với dev MIND-large; repo không có dữ liệu.
- Không xác nhận được giờ train và dev của MIND không chồng nhau; code không assert.

## D. Vận hành

### Kết luận nhanh (Takeaway)
15 mục: 2 MỘT PHẦN, 13 CHƯA. Demo là một tiến trình đơn với kho tin, độ phổ biến, đồ thị CF và "bây giờ" đều tĩnh; thứ duy nhất cập nhật là lịch sử của từng user. **Không có đường nào để một bài báo mới được gợi ý** nếu không chạy lại tiền xử lý và tính lại vector tin.

### Phát hiện có dẫn chứng (Cited Findings)

| Mục | Phán quyết | Cơ chế thực tế | Bằng chứng | Mức | Khoảng trống còn lại |
|---|---|---|---|---|---|
| Phễu truy hồi, ANN | CHƯA | Quét toàn kho theo khối 20.000 tin mỗi request; lọc ràng buộc **sau** khi chấm | `app/main.py:140`, `:154-157`, `:164` | C | Không có FAISS/ANN hay bước sinh ứng viên |
| Độ trễ | CHƯA | Không có số đo hay ngân sách trong repo | `docs/kich-ban-thuyet-trinh.md:124-125` chỉ nói "chấm được" | D | Probe trên mảng cỡ MIND-large (161k tin, 256 chiều, MINER + CF + popularity, nội dung ngẫu nhiên, 10 luồng CPU, 1 request): 0,35-0,39 giây chỉ riêng vòng chấm, chưa tính chấm lại top-k và serialize. Đây là số tổng hợp, không phải số đo trên dữ liệu thật, chưa có tải đồng thời |
| Tin mới được đưa vào thế nào | CHƯA | Không có ingest. `news_index`, `news_vecs.npy`, `meta` đều tĩnh; demo dựng model `with_text=False` nên không có news encoder; click tin lạ trả 404 | `app/main.py:37`, `:55`, `:58`, `:189-191`, `:271`; `train.py:163` | N | Muốn thêm tin phải chạy `preprocess` (đổi chỉ số, CF, popularity), cache PLM và tính lại vector, rồi khởi động lại. Không có script nào gói việc này |
| Popularity streaming | CHƯA | Ma trận giờ nạp một lần; "bây giờ" cố định sau giờ cuối của dev | `app/main.py:40`, `:62-64`, `:152`; `model.py:249-250` | N, probe | Click trong demo không đổi popularity |
| Cập nhật trực tuyến | MỘT PHẦN | Click thêm vào `extra`, lịch sử mới vào ngay lượt suy luận sau | `app/main.py:94`, `:192-194`; `test_app.py:31-34` | T | Không cập nhật tham số, CF, popularity. **Đồ thị CF trong demo không gồm click trong demo** (`main.py:49`; probe) |
| Huấn luyện lại | CHƯA | Chỉ có lệnh thủ công và notebook Kaggle | `train.py:1-9`; `notebooks/kaggle_train.ipynb` | N | Không lịch chạy, không versioning model |
| Giám sát | CHƯA | Chỉ `print` khi huấn luyện; API không có log hay metric | `train.py:100` | N | |
| A/B test | CHƯA | Không có phân luồng hay ghi nhánh | Không có code | N | |
| Khám phá và khai thác | CHƯA | `argpartition` tất định | `app/main.py:165-166` | N | |
| Tối ưu đa mục tiêu | CHƯA | Một loss click; η chỉ trộn hai nguồn điểm cho cùng mục tiêu | `train.py:123-129`; `model.py:395-398` | N | |
| Biên tập viên ghi đè | CHƯA | Không có | `app/main.py:228-278` | N | |
| Loại trùng khi phục vụ | CHƯA | Không có | `app/main.py:164-166` | N | |
| Mở rộng theo người dùng đồng thời | CHƯA | Endpoint đồng bộ chạy trong threadpool. Một kết nối SQLite dùng chung, `check_same_thread=False`, không khoá Python; `self.extra` là dict trong RAM không khoá; `lru_cache` không khoá khi miss | `app/main.py:67-72`, `:192-194`, `:210-216` | C | Môi trường này có `sqlite3.threadsafety = 3` nên kết nối dùng chung không gây lỗi ở mức C, nhưng các luồng chung một transaction. Với `--workers N`, `extra` không đồng bộ giữa các tiến trình và chỉ nạp DB lúc khởi động. Mỗi request dùng mọi luồng CPU của torch. Chưa thử tải |
| Chi phí | CHƯA | Chỉ có ước lượng dung lượng cache PLM 5 GB và 12 GB | `plm_cache.py:8-11`; `README.md:95` | D | Không có chi phí phục vụ hay chi phí huấn luyện lại |
| Xử lý lỗi | MỘT PHẦN | Thiếu `news_vecs.npy` thì lùi về popularity 24 giờ; tin lạ trả 404 | `app/main.py:53`, `:61-65`, `:268-271`; `test_app.py:41-45` | T | Thiếu `best.pt` hoặc `cf.npz` bản cũ là lỗi 500 ở mọi request; frontend không kiểm tra trạng thái HTTP (`index.html:42`, `:63`); không có circuit breaker |

### Suy luận (Inferences)
- Tuyên bố "theo kịp thời gian" (`docs/kich-ban-thuyet-trinh.md:45-46`) đúng cho mô hình offline, không đúng cho demo như một hệ thống chạy.
- Tuyên bố CF "không phải huấn luyện lại: đọc một tin là có điểm ngay" (`docs/kich-ban-thuyet-trinh.md:216-217`) chỉ đúng phía user; phía đồ thị thì tin mới hoàn toàn không có cạnh cho đến khi chạy lại tiền xử lý.

### Khoảng trống (Gaps)
- Không đo được độ trễ và RAM thật vì không có `news_vecs.npy` và dữ liệu thật.

## Danh sách phát hiện xếp theo mức nghiêm trọng

### Kết luận nhanh (Takeaway)
Trong các lỗi thật của code, nghiêm trọng nhất là tin không có lượt hiển thị bị mô hình coi là tin mới trong demo, và phép crop không loại được tin gần nhất. Về tính hợp lệ của kết quả, nghiêm trọng nhất là dev bị dùng lại cho mọi lựa chọn và nhóm `unseen` không đo cold-start.

### Phát hiện có dẫn chứng (Cited Findings)

**Cao**

- **F1. Không có đánh giá sạch.** Dev được dùng để chọn checkpoint (`train.py:96-104`), số báo cáo gồm cả tập con đó (`train.py:154-157`), chọn cấu hình theo AUC dev (`experiments.py:102-113`), ablation trên cùng dev (`experiments.py:48-64`), trọng số ensemble cũng từ dev dù đã cross-fit (`analysis.py:106-116`). Không kiểm tra trùng giữa MIND-small và MIND-large. Cách sửa rẻ: tách một phần dev theo user chỉ để chọn checkpoint và báo số trên phần còn lại.
- **F2. Tin chưa từng hiển thị và tin "tương lai" bị coi là tin mới toanh trong demo.** `Popularity.first_seen` gán `shows.shape[1]` cho tin không có lượt hiển thị (`model.py:251-253`) nên `age = 0` và cờ mới = 1 (`model.py:265-267`). Demo chấm toàn bộ kho, gồm tin chỉ xuất hiện trong lịch sử đọc và tin chỉ có ở tập test (nếu tiền xử lý có test) (`preprocess.py:156-158`, `app/main.py:154-157`). Probe: tin không hiển thị bao giờ và tin hiển thị sau `now` đều cho `log_age = 0`, `is_new_flag = 1`. Bộ lọc `first_seen` trong demo (`main.py:45-47`) thì tính đúng theo `now`, nhưng chỉ chạy khi người dùng chọn độ mới, nó dùng mảng khác với mô hình, và "tuổi" là giờ hiển thị đầu chứ không phải giờ đăng; test chỉ kiểm nhánh nới lỏng (`test_cf_and_constraints.py:113-115`). Mức ảnh hưởng thực tế chưa đo.
- **F3. Nhóm `unseen` không kiểm chứng được cold-start.** `unseen` là `user == 0`, tức chưa có trong train, không phải lịch sử rỗng (`evaluate.py:71-74`, `preprocess.py:207`), trong khi tài liệu nói nhóm này "để kiểm chứng yêu cầu cold-start" (`docs/kich-ban-thuyet-trinh.md:277`). Không có nhóm theo độ dài lịch sử; tuyên bố η lớn cho user mới chỉ là [D].
- **F4. Học tương phản xung đột với cơ chế vị trí, và crop không crop hết.** (a) Lỗi đã xác minh: `augment("crop")` đặt `hist_ids` về 0 nhưng giữ nguyên `hist_vecs` (`losses.py:39-40`), rồi `UserEncoder.forward` ép `mask[:, -1] = True` (`model.py:206-207`). Do đó vector thật của tin cuối vẫn vào user encoder ngay cả khi crop đã bỏ nó. Probe: làm nhiễu vector tại vị trí cuối đã bị crop đổi output (1,70), làm nhiễu vị trí khác đã bị crop không đổi (0,0). Hai view crop luôn chung tin cuối. Test chỉ kiểm `ids`, không kiểm vector (`test_pipeline.py:57-65`). (b) Mâu thuẫn thiết kế: `reorder` đảo vector rồi cộng embedding vị trí theo chỗ mới (`losses.py:41-47`, `model.py:208`), trong khi loss buộc hai view gần nhau, tức phạt tính nhạy theo thứ tự mà embedding vị trí muốn có; reorder còn có thể đụng tin gần nhất. Tài liệu thừa nhận và hứa "cố định vài tin gần nhất" nhưng code chưa làm (`docs/kich-ban-thuyet-trinh.md:379-383`). Ablation `abl_no_cl` chỉ bỏ cả loss, không tách được riêng reorder.
- **F5. Không có đường nạp tin mới, popularity và thời gian đều đóng băng.** Xem mục D (`app/main.py:40`, `:55`, `:62-64`, `:189-191`). Mâu thuẫn trực tiếp với yêu cầu "theo kịp thời gian" khi hiểu là hệ thống chạy.

**Trung bình**

- **F6. "User mới" là một danh tính dùng chung và lưu vĩnh viễn.** `index.html:13` gửi `__new__`; click ghi vào cùng khoá (`main.py:192-194`). Probe: sau một click, `__new__` có lịch sử, còn nguyên sau khi tạo lại Recommender. Sau đó demo cold-start không còn là cold-start với mọi người. `test_app.py:35` chỉ kiểm trả đủ 10 tin.
- **F7. Run cũ có thể tải trong im lặng; kết quả cũ có thể bị bỏ qua khi chạy lại.** Về việc nạp run cũ: `cf.npz` bản cũ gây `ValueError` có thông báo rõ (`data.py:90-92`, `model.py:366-368`; probe). Nhưng checkpoint huấn luyện bằng đồ thị cũ rò nhãn, đi với `cf.npz` mới, thì `load_state_dict` strict vẫn khớp (probe) vì nội dung đồ thị là buffer không lưu (`model.py:292-293`), và trọng số `proj` đã học trên đặc trưng rò rỉ được dùng tiếp. Config cũ thiếu khoá `cf`, `recent_sim`, `recency` thì các khối đó tự tắt (`model.py:155`, `:365`, `:370`) nên tải được. `n_feat` và `gate` không đổi qua 5 commit của `model.py`. Về chạy lại: `run_group` bỏ qua run có `metrics.json` (`experiments.py:89-91`), không so sánh config, code hay dữ liệu, nên run cũ vẫn nằm trong bảng kết quả sau khi sửa rò rỉ hay đổi `selected.yaml`.
- **F8. Demo không kiểm tra run và dữ liệu khớp nhau.** Demo dùng `NEWSREC_DATA`, bỏ qua `data.dir` trong config của run (`main.py:36`, `:54`). `results_package.zip` không chứa `data/processed` (notebook ô 17), nên chỉ số tin phải được tái tạo cục bộ với đúng tập split. Lệch số tin gây IndexError lúc request; khớp số nhưng lệch thứ tự thì sai im lặng.
- **F9. Quyền riêng tư và bảo mật:** xem mục B. Mức trung bình trong phạm vi demo chạy cục bộ; thành mức cao nếu mở ra mạng.
- **F10. Đường dự đoán test bị lệch phân phối.** Tập test không có nhãn nên không cộng vào `clicks` (`preprocess.py:215-216`), trong khi `shows` vẫn tăng; các cửa sổ click ở giờ test dần về 0. Có ảnh hưởng tới file nộp leaderboard (`train.py:164-167`, notebook ô 15); mặc định tắt (`base.yaml:65`).
- **F11. `evaluate.py` ghi đè `metrics.json` và làm mất thông tin.** `save_run` ở `evaluate.py:128` không truyền `extra`, nên mất `seed`, `train_history` và `recent_sim_weight` (`train.py:158-162`). `recent_sim_weight` chính là kết quả để kiểm chứng giả thuyết đọc tiếp hay đổi chủ đề, và notebook ô 15 chạy đúng lệnh này trên `full_seed42`.
- **F12. Lịch sử trong demo chỉ lấy impression cuối.** `history()` chỉ dùng History của impression gần nhất cộng các click của chính impression đó (`main.py:93`), trong khi `user_sequences` coi click ở các impression trước là phần riêng của chuỗi đọc (`preprocess.py:79-95`). Nếu History không tự cập nhật trong split thì các click giữa kỳ bị mất, và demo có thể gợi ý lại tin đã đọc. Chưa xác minh được trên MIND thật.
- **F13. Tên cố định trong `ensemble_members` và ensemble còn sót.** `full_attn`, `full_roberta` luôn dùng override cố định (`experiments.py:69-72`). Nếu `select` chọn `attn` hoặc `roberta-base` thì thành viên đó trùng cấu hình và seed 42 với `full_seed42`, nên ensemble mất tính đa dạng, nhưng notebook vẫn gọi đúng các tên đó (ô 13). Commit `2180c6b` và kịch bản v2 đã bỏ ensemble, còn `README.md:23`, `:36`, `:41`, `:91`, `:105` và notebook vẫn giữ.

**Thấp**

- **F14. `also_read` lệch với lịch sử mô hình thấy.** Nó dùng `history` đầy đủ (`main.py:137`, `:184`) trong khi CF của mô hình chỉ thấy 50 tin cuối (`main.py:144`, `:151`). Không có test. Giải thích không phản ánh trọng số CF đã học.
- **F15. `select` để lại override cũ.** Nếu lần trước chọn listwise với `train.batch_size=16` thì lần chọn lại `sampled` không xoá `batch_size` (`experiments.py:117`).
- **F16. Ablation "PLM đóng băng" vẫn có dropout.** Tầng PLM chỉ tắt `requires_grad` (`model.py:90-91`) rồi vẫn ở chế độ train theo `model.train()` (`train.py:115`), nên dropout của các tầng đó còn hoạt động.
- **F17. Mốc so sánh lệch tập.** "Mục tiêu tối thiểu là AUC vượt NRMS, 67,76" (`docs/kich-ban-thuyet-trinh.md:284`) là số trên test, còn hệ thống đánh giá trên dev (`README.md:48-50`, `app/static/results.html:16`, `:23`).
- **F18. `max_age_hours=0` bị coi như không lọc** (`main.py:117`), `k` âm cho danh sách rỗng (`main.py:162`), `limit` âm hoặc 0 cho kết quả ngoài ý muốn (`main.py:252`).

**Trả lời trực tiếp các câu hỏi đã nêu**

| Câu hỏi | Trả lời |
|---|---|
| Crop/reorder có xung đột embedding vị trí không | Có. Xem F4; ngoài ra crop còn có lỗi rò vector tin cuối |
| Tên cố định trong `ensemble_members` | Có vấn đề khi `select` chọn đúng biến thể đó. Xem F13 |
| Bộ lọc `first_seen` trong demo | Tính đúng theo `now`, nhưng là proxy và không dùng chung logic với mô hình. Xem F2 |
| CF trong demo có gồm click trong demo không | Không. Đồ thị là ảnh chụp cuối chỉ từ train (`main.py:49`); probe xác nhận không đổi. Click chỉ làm thay đổi lịch sử dùng để tra láng giềng |
| η và `also_read` có dùng đúng ảnh chụp không | `also_read` dùng đúng ảnh cuối (đã sửa trong working tree, `main.py:49`), CF của mô hình tại `now` cũng là ảnh cuối (probe: chỉ số 1 trên 2 ảnh). η không phụ thuộc ảnh chụp; demo tính lại η từ cùng đầu vào (`main.py:180-182`), probe cho hai đường tính trùng nhau (0,54445) |
| Demo có tải được run cũ không | Có điều kiện. Xem F7. Không có run thật trên máy để thử, chỉ thử trên fixture |

### Suy luận (Inferences)
- F2 và F4 đều nằm ngoài vùng mà các test hiện tại chạm tới, nên 42 test xanh không nói gì về chúng.
- Thứ tự sửa có lợi nhất trước khi tốn quota GPU: F4 (ảnh hưởng mọi lần huấn luyện), F1 (đổi cách chia dev), F3 (thêm nhóm theo độ dài lịch sử), F7 (đóng dấu dữ liệu và code vào run). F2, F5, F6 chỉ ảnh hưởng demo, sửa được mà không cần huấn luyện lại.

### Khoảng trống (Gaps)
- Mức độ ảnh hưởng thực tế của F1, F2, F4 chưa đo được vì không có MIND thật và không có run hoàn tất.
- F12 và phần dư rò rỉ lịch sử ở mục C phụ thuộc cách MIND định nghĩa cột History, chưa kiểm được trên dữ liệu.
- Không đánh giá `.pptx` trong `docs/`; chỉ đọc kịch bản `docs/kich-ban-thuyet-trinh.md`.
