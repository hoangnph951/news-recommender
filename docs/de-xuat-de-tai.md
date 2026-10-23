# Đề xuất đề tài: Hệ gợi ý tin tức cá nhân hoá

> Bản nháp theo yêu cầu slide L0 (1–2 trang). Điền thông tin nhóm rồi xuất ra PDF.

**Nhóm:** Họ tên – MSSV – Email (2–4 thành viên)

## 1. Bài toán thực tế
Mỗi ngày các trang báo điện tử đăng rất nhiều tin, nên người đọc khó tìm được tin mình quan tâm
(quá tải thông tin). Mục tiêu là xây dựng hệ thống gợi ý các bản tin phù hợp với từng người
dựa trên lịch sử đọc của họ.

**Kịch bản ứng dụng:** người dùng mở trang chủ và thấy mục "Gợi ý cho bạn" gồm 10 tin. Mỗi khi
họ đọc một tin, danh sách gợi ý được cập nhật lại. Người dùng mới chưa có lịch sử có thể chọn chuyên mục
quan tâm và độ mới mong muốn để nhận gợi ý ngay.

## 2. Input / Output
- **Input:** lịch sử click của user (danh sách tin đã đọc theo thời gian) và nội dung tin
  (tiêu đề, tóm tắt, chuyên mục, chuyên mục con).
- **Output:** danh sách top-K tin chưa đọc, xếp theo điểm dự đoán khả năng click, mỗi tin kèm lý do gợi ý.

## 3. Dữ liệu
MIND-large (Microsoft News): khoảng 1 triệu user, 161.000 tin, 2,2 triệu impression train và
376.000 impression dev có nhãn click / không click; kèm entity Wikidata của từng tin.

## 4. Phương pháp dự kiến
1. Baseline: tin phổ biến, phổ biến 24h gần nhất, gợi ý dựa trên nội dung (TF-IDF); tự chạy lại NRMS (GloVe).
   NPA, NAML, LSTUR dùng kết quả công bố trong slide L9 làm tham chiếu.
2. Mô hình đề xuất, nhắm cùng hạng với nhóm dẫn đầu bảng xếp hạng MIND: news encoder dùng mô hình
   ngôn ngữ pretrain 768 chiều trên tiêu đề và tóm tắt, kết hợp các view chuyên mục và entity; user encoder
   đa sở thích kiểu MINER, có embedding vị trí cho sở thích ngắn hạn và loss học tương phản; click predictor
   cộng độ phù hợp nội dung với điểm lọc cộng tác item-based (đồ thị đồng-click của tập train, slide L2),
   rồi trộn với độ phổ biến / độ mới của tin theo thời gian; ensemble nhiều loại mô hình.
3. Trong demo: gợi ý dựa trên ràng buộc (slide L5). Người dùng chọn chuyên mục và độ mới, hệ thống chỉ xếp
   hạng các tin thoả ràng buộc và tự nới lỏng khi không đủ tin.
4. Chọn cấu hình (PLM, user encoder, cách huấn luyện) và ablation trên MIND-small; kết quả chính trên
   MIND-large với 3 seed và paired bootstrap.

## 5. Đánh giá
AUC, MRR, nDCG@5, nDCG@10 trên tập dev MIND-large, xếp hạng toàn bộ ứng viên của mỗi impression; so sánh với NRMS tái lập và tham chiếu kết quả trong slide L9 (NRMS: AUC 67.76).

## 6. Sản phẩm
Mã nguồn, demo web (gợi ý kèm lý do "Vì bạn đã đọc…" và "Người đọc … cũng đọc", bộ lọc chuyên mục và độ mới,
phản hồi click, trang kết quả thực nghiệm), báo cáo PDF và slide thuyết trình.
