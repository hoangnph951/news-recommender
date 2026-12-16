# Kịch bản demo

Thời lượng gợi ý: 5 đến 7 phút. Demo gợi ý bài báo mới (lấy từ RSS) với ba mục: **Dành cho bạn** (10 tin theo mô hình,
kèm điểm và lý do), **Khám phá** (5 tin được đọc nhiều nhất trong 24 giờ) và **Từ người đọc giống bạn** (5 tin theo lọc cộng
tác dựa trên người dùng). Chỉ gợi ý tin còn sống: đăng trong 72 giờ gần nhất.

## Chuẩn bị (trước giờ trình bày)

```powershell
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn app.main:app
```

1. Đợi dòng `Uvicorn running on http://127.0.0.1:8000` (nạp mô hình và chạy mô phỏng mất vài chục giây), rồi mở http://127.0.0.1:8000.
2. Bấm **Lấy tin mới** để có bài mới nhất (cần mạng, khoảng 1 đến 2 phút vì có tải thêm phần đầu trang bài báo để lấy thẻ
   chuyên mục). Không có mạng vẫn demo được: nếu kho tin đã cũ, demo coi thời điểm của bài mới nhất là "bây giờ".
3. Chọn "Người dùng mới" và bấm **Xoá lượt đọc trong demo** để bắt đầu sạch.

## Cái gì thật, cái gì mô phỏng

| Thành phần | Thật hay mô phỏng |
|---|---|
| Mô hình xếp hạng (`full_seed42`, AUC 71,7 trên phần báo cáo của dev MIND-large), điểm và lý do "Vì bạn đã đọc" | Thật |
| Bài báo: tiêu đề, tóm tắt, nguồn, giờ đăng, ảnh, thẻ chuyên mục | Thật, từ RSS và phần đầu trang bài báo |
| Người đọc mô phỏng: 2.000 người dùng MIND thật cùng lịch sử đọc năm 2019 | Thật |
| Lượt đọc bài mới của người đọc mô phỏng (dùng cho lượt đọc, Khám phá, lọc cộng tác) | **Mô phỏng**, mỗi click gắn với một người cụ thể |
| Lượt bấm "Đọc" của người đang demo | Thật, cộng vào log |
| Hồ sơ mẫu (NBA, nhà đầu tư...) | Dựng từ các tin được đọc nhiều nhất của chủ đề, không phải click thật |

## 1. Người dùng mới

**Làm:** chọn "Người dùng mới".

**Thấy:** chưa có mục Dành cho bạn, chỉ có lời mời chọn chủ đề; mục Khám phá vẫn có 5 tin được đọc nhiều nhất; mục lọc cộng
tác báo cần lịch sử đọc.

**Nói:** mô hình không có gì để biểu diễn sở thích của người chưa đọc tin nào (trên MIND, AUC chỉ 62,2 với nhóm này), nên hệ
thống dùng tin được đọc nhiều làm điểm bắt đầu. Đây là bài toán khởi động lạnh của người dùng.

## 2. Sở thích hình thành khi đọc

**Làm:** bấm "Đọc" ở 4 đến 5 tin bóng rổ (NBA), hoặc chọn chủ đề "Thể thao" ở khung Bạn chưa có lịch sử đọc.

**Thấy:** mục Dành cho bạn xuất hiện, toàn tin NBA; mỗi tin có điểm của mô hình, lý do "Vì bạn đã đọc ...", nguồn ứng viên đã
lấy nó (hợp sở thích, đang nổi, đọc cùng, mới nhất) và dấu ▲ khi lên hạng. Dòng phía trên danh sách nói đã chọn bao nhiêu ứng
viên và đã bỏ bao nhiêu tin trùng.

**Nói:** mô hình chấm tin mới bằng nội dung so với lịch sử đọc, không cần ID tin, nên bài vừa đăng vẫn được xếp hạng. Trên MIND,
AUC là 66,6 với lịch sử 1–4 tin và từ 72 trở lên khi có từ 10 tin.

## 3. Khám phá và lọc cộng tác

**Làm:** chọn "Mẫu · Fan bóng rổ NBA", kéo xuống hai mục cuối. Đổi sang "Mẫu · Nhà đầu tư" và so sánh.

**Thấy:** mục Khám phá giống nhau với mọi người; mục Từ người đọc giống bạn đổi theo người dùng, và ghi "n/50 người đọc giống
bạn đã đọc". Với fan NBA, lọc cộng tác đưa ra cả tin ngoài bóng rổ.

**Nói:** lọc cộng tác dựa trên người dùng: tìm 50 người đọc có tập tin đã đọc giống bạn nhất (cosine), rồi gợi ý tin họ đã đọc.
Nó không cần tin được gợi ý giống tin đã đọc, nên bổ sung cho mục Dành cho bạn. Người đọc ở đây là người dùng MIND thật,
còn lượt đọc tin mới của họ là mô phỏng.

## 4. Người dùng thật của MIND

**Làm:** chọn một người dùng trong nhóm "Người dùng MIND (lịch sử thật)".

**Thấy:** hồ sơ đọc năm 2019 (ví dụ 73% thời sự) và mục Dành cho bạn gồm tin mới cùng chủ đề; lý do lấy từ lịch sử 2019.

**Nói:** mô hình không gắn tham số với từng người, nên người dùng cũ vẫn được biểu diễn từ lịch sử đọc, kể cả khi kho tin đã đổi
hoàn toàn.

## Kết thúc. Trang kết quả thực nghiệm

**Làm:** bấm "Kết quả thực nghiệm" trên thanh trên cùng.

**Nói:** hệ thống chính 3 seed (AUC 71,71 ± 0,02); bỏ độ phổ biến từ số click làm AUC giảm gần 4 điểm, lớn nhất trong mọi
thành phần.

## Câu hỏi dễ gặp

**Số lượt đọc có thật không?** Với bài mới là mô phỏng (có nhãn). Mỗi click trong log mô phỏng gắn với một người đọc cụ thể đã
được hiển thị tin đó, nên lượt đọc, Khám phá và lọc cộng tác nhất quán với nhau. Lượt bấm của người đang demo là thật.

**Mô hình có dùng số liệu mô phỏng không?** Không. Phần độ phổ biến của mô hình học trên MIND gần như chỉ đo tỉ lệ click
(tương quan hạng 0,94), mà tỉ lệ click không ước lượng được khi tin mới có ít lượt hiển thị; vì vậy với tin mới, đầu vào độ
phổ biến của mô hình là hằng số và mục Dành cho bạn chỉ dựa vào nội dung và lịch sử đọc.

**Vì sao bỏ tin trùng với tin vừa đọc mà chỉ trong 24 giờ?** Trên MIND, tin gần như trùng với tin đã đọc mà đăng cách xa
thường là số sau của một chuyên mục định kỳ ("Week 11", "Week 12"), và người đọc vẫn bấm chúng (tỉ lệ click 8,6%, gấp đôi
trung bình). Tin cùng một sự kiện do nhiều báo đưa thì đăng gần như cùng lúc.

**Chất lượng trên báo năm 2026 là bao nhiêu?** Chưa đo được vì không có nhãn click thật. Mô hình học từ tin năm 2019.

## Phương án khi sự cố

- **Không có mạng:** bỏ qua nút "Lấy tin mới"; demo dùng các bài đã lưu trong `data/crawled`.
- **Cổng 8000 đang bận:** chạy với `--port 8001`.
- **Ảnh bài không hiện:** một số báo chặn nhúng ảnh; giao diện dùng biểu tượng chuyên mục thay thế.
- **Muốn quay lại trạng thái sạch:** "Xoá lượt đọc trong demo" cho người dùng đang chọn.
