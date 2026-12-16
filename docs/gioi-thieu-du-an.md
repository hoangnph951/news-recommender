# Giới thiệu dự án: Hệ gợi ý tin tức cá nhân hoá

Tài liệu này giải thích dự án từ đầu, cho người chưa học về hệ gợi ý. Muốn chi tiết kỹ thuật và lệnh chạy thì xem [README.md](../README.md).

## 1. Dự án làm gì?

Khi vào một trang báo, bạn thấy hàng trăm bài mới mỗi ngày. Không ai đọc hết, nên trang web phải chọn ra
mấy bài **đúng gu của từng người**. Dự án này làm việc đó:

- **Đầu vào:** lịch sử các bài một người đã bấm đọc, cùng nội dung các bài (tiêu đề, tóm tắt, chuyên mục,
  các nhân vật/địa danh được nhắc tới).
- **Đầu ra:** danh sách bài xếp theo khả năng người đó sẽ bấm, kèm lý do, ví dụ *"Vì bạn đã đọc …"*.

Đây là đồ án môn **Hệ gợi ý (IT4613)**.

## 2. Dữ liệu

**MIND-large** của Microsoft News, bộ dữ liệu chuẩn cho bài toán này:

- 161 nghìn bài báo.
- 2,2 triệu lượt hiển thị (impression) để huấn luyện. Mỗi lượt cho biết người dùng được cho xem những bài
  nào và bấm vào bài nào.
- 376 nghìn lượt hiển thị để đánh giá (tập dev).

Bài toán rút gọn lại: với mỗi lượt hiển thị, đoán bài nào được bấm và xếp các bài đó lên trên.

## 3. Ý tưởng chính: ghép bốn nguồn tín hiệu

Không có một cách làm nào đủ tốt, nên mô hình ghép bốn nguồn thông tin:

| Nguồn | Trả lời câu hỏi | Cách làm |
|---|---|---|
| **Nội dung bài** | Bài này nói về gì? | Mô hình ngôn ngữ tiền huấn luyện (PLM: BGE, E5) đọc tiêu đề và tóm tắt, ra một vector 768 chiều. Thêm chuyên mục và entity Wikidata (nhân vật, địa danh). |
| **Sở thích người dùng** | Người này thích gì? | Từ 50–100 bài vừa đọc, mô hình rút ra nhiều "sở thích" riêng (kiểu MINER: 32 sở thích), rồi chọn sở thích hợp nhất với từng bài ứng viên. Có tính cả bài vừa đọc gần nhất (sở thích ngắn hạn). |
| **Người khác đọc gì** | Những ai đọc bài A thì còn đọc bài nào? | Lọc cộng tác (item-based) trên đồ thị "hai bài hay được đọc cùng nhau". |
| **Độ phổ biến và độ mới** | Bài này đang hot không? | Đếm click các giờ trước đó. User mới ít lịch sử thì dựa nhiều hơn vào độ phổ biến (cold-start). |

Công thức điểm, nói đơn giản:

```
điểm = (1 − η) × [độ hợp giữa user và bài + điểm lọc cộng tác] + η × độ phổ biến
```

η do mô hình tự quyết định cho từng người. User mới, chưa biết gu, thì η lớn.

Ngoài ra còn hai kỹ thuật phụ:

- **Học tương phản** (CL4SRec): cố tình che bớt hoặc xáo trộn lịch sử đọc rồi bắt mô hình vẫn nhận ra
  đó là cùng một người, để học vững hơn.
- **Ensemble**: ghép kết quả của nhiều mô hình khác nhau.

## 4. Làm sao biết nó tốt?

- **Độ đo:** AUC, MRR, nDCG@5, nDCG@10, đều là các cách chấm chất lượng xếp hạng (số càng cao càng tốt).
- **So sánh:** với baseline đơn giản (popularity, TF-IDF) và với NRMS, một mô hình kinh điển cho bài toán này.
- **Kết quả hiện có:** một run (seed 42) đạt AUC 0.726, MRR 0.368, nDCG@5 0.411, nDCG@10 0.472 trên tập dev
  MIND-large. Mốc NRMS (AUC 67.76) trong README lấy từ bảng test của bài báo MIND nên chỉ để tham chiếu,
  không phải so sánh cùng điều kiện.
- **Chống "gian lận" vô tình (rò rỉ dữ liệu):** độ phổ biến và đồ thị lọc cộng tác chỉ dùng dữ liệu
  **trước** thời điểm của lượt hiển thị đang chấm, và có test tự động kiểm tra điều này. Nếu để lọt thông tin
  tương lai, mô hình sẽ đạt điểm cao giả tạo.
- **Thực nghiệm có kỷ luật:** mọi lựa chọn thiết kế được chọn bằng thực nghiệm trên MIND-small (nhỏ hơn
  khoảng 10 lần), rồi chỉ cấu hình thắng mới chạy trên MIND-large. Ablation (bỏ từng thành phần để xem nó
  đóng góp bao nhiêu) cũng làm trên MIND-small.

## 5. Demo web

Chạy bằng `uvicorn app.main:app`, mở http://127.0.0.1:8000. Trong demo bạn có thể:

- Bấm "Lấy tin mới" để tải bài vừa đăng từ các báo tiếng Anh và được gợi ý ngay trên các bài đó.
- Gõ từ khoá để tìm bài (BM25, tô sáng từ khoá), rồi xếp kết quả theo độ liên quan, theo "Hợp với bạn" (mô hình gợi ý chấm lại các bài khớp) hoặc theo độ mới.
- Có số liệu mô phỏng (lượt đọc, tin đang nổi, "người đọc cũng đọc", nút đẩy tin nóng), luôn gắn nhãn "mô phỏng" và nằm ngoài mô hình đã đánh giá; thanh trượt "Ưu tiên tin đang nổi" về 0% thì xếp hạng chỉ theo mô hình.
- Có hồ sơ mẫu (NBA, nhà đầu tư, mê xe, chính trị) và chọn chủ đề cho người dùng mới. Kịch bản trình bày ở `docs/kich-ban-demo.md`.
- Chọn một user (hoặc "user mới" để xem cold-start).
- Chọn chuyên mục quan tâm và độ mới của bài. Nếu không đủ bài thoả điều kiện, hệ thống tự nới lỏng
  và báo lại điều kiện nào đã bị nới.
- Xem gợi ý kèm lý do ("Vì bạn đã đọc …", "Người đọc … cũng đọc tin này").
- Bấm đọc một bài, gợi ý sẽ cập nhật theo. Click được lưu vào SQLite.
- Mở trang `/results` để xem bảng kết quả của các lần chạy.

Bài mới được mã hoá tại chỗ bằng chính news encoder đã huấn luyện. Vì chưa có ai đọc chúng, hệ thống xếp hạng
chỉ theo nội dung (tiêu đề, tóm tắt, chuyên mục so với các tin bạn đã đọc), không dùng độ phổ biến và đồng-click.

Giới hạn hiện tại: chỉ dùng báo tiếng Anh vì mô hình huấn luyện trên tiếng Anh, và chuyên mục của bài mới được gán
theo thẻ và đường dẫn của bài khi có, không có thì theo nguồn cấp RSS (ABC, CBS, BBC chỉ có nhãn chung).

## 6. Công nghệ

| Mảng | Dùng gì |
|---|---|
| Mô hình | Python, PyTorch, Hugging Face Transformers (BGE, E5), mixed precision (AMP) |
| Dữ liệu | MIND-large, numpy, pandas |
| Huấn luyện | Kaggle/Colab (GPU T4); checkpoint đồng bộ lên HuggingFace để chạy qua nhiều phiên 9 giờ |
| Cấu hình | YAML |
| Demo | FastAPI, HTML/CSS/JS, SQLite |
| Kiểm thử | pytest, chạy trên dữ liệu giả cùng định dạng MIND và một BERT tí hon nên không cần tải gì |

## 7. Đọc code từ đâu?

| Muốn hiểu | Đọc file |
|---|---|
| Cách mô hình ghép các thành phần | [newsrec/model.py](../newsrec/model.py) |
| Cách chuẩn bị dữ liệu | [newsrec/preprocess.py](../newsrec/preprocess.py) |
| Vòng huấn luyện | [newsrec/train.py](../newsrec/train.py) |
| Cách chấm điểm, độ đo | [newsrec/evaluate.py](../newsrec/evaluate.py), [newsrec/metrics.py](../newsrec/metrics.py) |
| Danh sách thực nghiệm và ablation | [newsrec/experiments.py](../newsrec/experiments.py) |
| Demo web | [app/main.py](../app/main.py) |
| Cấu hình mô hình | [configs/base.yaml](../configs/base.yaml), [configs/v3.yaml](../configs/v3.yaml) |

## 8. Các mô hình tham khảo

NRMS, NAML (mô hình gợi ý tin tức kinh điển), PLM-NR (dùng mô hình ngôn ngữ lớn), MINER (nhiều sở thích
cho mỗi người), PP-Rec (độ phổ biến theo thời gian), CL4SRec (học tương phản). Danh sách bài báo đầy đủ
nằm cuối [README.md](../README.md).
