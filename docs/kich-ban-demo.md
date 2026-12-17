# Kịch bản demo

Thời lượng gợi ý: 7 đến 8 phút. Demo gợi ý tin còn sống (đăng trong 72 giờ) với ba mục: **Dành cho bạn** (10 tin theo mô
hình, kèm điểm và lý do), **Khám phá** (5 tin được đọc nhiều nhất trong 24 giờ) và **Từ người đọc giống bạn** (5 tin theo lọc
cộng tác dựa trên người dùng). Kho tin gồm hai phần: bài RSS lấy từ các báo năm 2026, và 17.110 tin chỉ có trong tập test của
MIND-large (tuần 16 đến 22/11/2019), được dịch thời gian về hiện tại để thành "tin vừa đăng".

## Chuẩn bị (trước giờ trình bày 5 phút)

```powershell
$env:HF_HUB_OFFLINE = "1"
.venv\Scripts\python.exe -m uvicorn app.main:app
```

1. Đợi dòng `Uvicorn running on http://127.0.0.1:8000` (khoảng 40 giây: nạp mô hình, mô phỏng 20.000 người đọc, nạp 17.832 bài),
   rồi mở http://127.0.0.1:8000.
2. Kiểm tra dòng trạng thái đầu trang: khoảng 13.500 tin còn sống, 722 bài RSS của 13 báo và 17.110 bài của tập test MIND
   (19/11/2019 → 22/11/2019, đã dịch về hiện tại). Chọn "Người dùng mới" và đảm bảo cột "Đọc gần đây" trống.
3. Không cần bấm **Lấy tin mới**. Nếu có mạng và muốn thêm bài RSS mới nhất, bấm một lần (1 đến 2 phút).

### Tự đặt lại trạng thái

Demo tự đưa lượt đọc và chủ đề đã chọn về trạng thái sạch **mỗi khi khởi động và mỗi khi tắt**:

- Tắt bằng **Ctrl+C** trong cửa sổ dòng lệnh. Server xoá hết lượt bấm "Đọc" và chủ đề của mọi người dùng, rồi mới thoát.
- Chạy lại lệnh ở trên là có ngay trạng thái ban đầu. Nếu lần trước bị tắt đột ngột (đóng cửa sổ dòng lệnh, mất điện), lần khởi
  động sau vẫn xoá phần còn sót lại.
- Không bị xoá: bài RSS đã lấy (`data/crawled`), kho tin tập test (`data/test_store`), lịch sử đọc năm 2019 của người dùng MIND.
- Muốn giữ trạng thái giữa các lần chạy: đặt `$env:NEWSREC_KEEP_STATE = "1"` trước khi chạy.
- Muốn làm lại ngay trong lúc đang chạy mà không tắt: bấm **Xoá lượt đọc trong demo** (chỉ xoá lượt đọc và chủ đề của người dùng
  đang chọn).

## Cái gì thật, cái gì mô phỏng

| Thành phần | Thật hay mô phỏng |
|---|---|
| Mô hình xếp hạng (`full_seed42`, AUC 71,71 trên phần báo cáo của dev MIND-large), điểm và lý do "Vì bạn đã đọc" | Thật |
| Bài RSS: tiêu đề, tóm tắt, nguồn, giờ đăng, ảnh, thẻ chuyên mục | Thật |
| Tin tập test MIND: tiêu đề, tóm tắt, chuyên mục | Thật; giờ đăng là lần hiển thị đầu tiên trong tập test, dịch về hiện tại; không có ảnh và link |
| Người đọc mô phỏng: 20.000 người dùng MIND thật cùng lịch sử đọc năm 2019 | Thật |
| Lượt đọc tin mới của người đọc mô phỏng (dùng cho lượt đọc, Khám phá, lọc cộng tác **và nhánh độ phổ biến của mô hình**) | **Mô phỏng**, mỗi click gắn với một người cụ thể, mỗi người bấm một tin tối đa một lần |
| Lượt bấm "Đọc" của người đang demo | Thật, cộng vào log |
| Hồ sơ mẫu (NBA, nhà đầu tư...) | Dựng từ 3 đến 6 tin được đọc nhiều nhất của chủ đề, không phải click thật |

## Diễn biến (tổng 7 đến 8 phút)

| Phút | Bước |
|---|---|
| 0:00 | 0. Mở đầu: dòng trạng thái |
| 0:30 | 1. Người dùng mới |
| 1:30 | 2. Sở thích hình thành khi đọc |
| 3:00 | 3. Hồ sơ mẫu NBA |
| 4:00 | 4. Khám phá và lọc cộng tác |
| 5:15 | 5. Người dùng thật của MIND |
| 6:15 | 6. Ràng buộc chuyên mục và độ mới |
| 6:45 | Kết thúc: trang kết quả thực nghiệm |

### 0. Mở đầu

**Làm:** chỉ vào dòng trạng thái đầu trang.

**Nói:** kho có hơn 13.500 tin còn sống; một phần là bài báo thật hôm nay, một phần là tin của tập test MIND được dịch về hiện
tại để có kho tin đủ lớn. Mọi tin đều chưa từng xuất hiện trong dữ liệu huấn luyện.

### 1. Người dùng mới

**Làm:** chọn "Người dùng mới".

**Thấy:** khung "Bạn chưa có lịch sử đọc: gợi ý lúc này chủ yếu dựa vào độ phổ biến". Mục Dành cho bạn có 10 tin nhưng điểm
gần 0 và không có dòng "Vì bạn đã đọc"; mục Khám phá có 5 tin; mục Từ người đọc giống bạn trống.

**Nói:** mô hình không có gì để biểu diễn sở thích của người chưa đọc tin nào (trên MIND AUC chỉ 62,20 với nhóm này), nên điểm
dựa gần như hoàn toàn vào độ phổ biến: cổng η lúc này khoảng 0,92. Đây là bài toán khởi động lạnh của người dùng.

### 2. Sở thích hình thành khi đọc

**Làm:** chọn chủ đề "Thể thao" ở khung "Bạn chưa có lịch sử đọc", rồi bấm **Đọc** ở 3 tin trong mục Dành cho bạn (ưu tiên tin
bóng rổ nếu có).

**Thấy:** sau khi chọn chủ đề, danh sách toàn tin thể thao, có lý do "Vì bạn đã đọc...". Sau mỗi lần bấm Đọc, danh sách đổi theo
(phần lớn trong 10 vị trí đổi), có dấu ▲ ở tin lên hạng, và dòng phía trên danh sách nói đã chọn bao nhiêu ứng viên, bỏ
bao nhiêu tin trùng.

**Nói:** mô hình chấm tin bằng nội dung so với lịch sử đọc, không cần mã tin, nên bài vừa đăng vẫn được xếp hạng. AUC là 66,57
với lịch sử 1 đến 4 tin và từ 72 trở lên khi có từ 10 tin; cổng η giảm từ 0,92 xuống 0,54 khi lịch sử dài ra.

### 3. Hồ sơ mẫu NBA

**Làm:** chọn "Mẫu · Fan bóng rổ NBA".

**Thấy:** mục Dành cho bạn toàn tin NBA (ví dụ tin về Kemba Walker, Paul Pierce). Mỗi tin có điểm, lý do và nguồn ứng viên đã
lấy nó (hợp sở thích, đang nổi, đọc cùng, mới nhất).

**Nói:** hệ thống không chấm cả 13.500 tin mà chọn khoảng 1.500 ứng viên từ 4 nguồn; trên MIND tập này giữ 86,0% số tin được
click và chấm nhanh hơn 4 lần (5,5 ms so với 23,8 ms). Hồ sơ mẫu chỉ có 3 bài đọc giả định nên η cao (khoảng 0,9) và độ phổ
biến vẫn có trọng số lớn.

> **Nên dùng hồ sơ NBA, tránh hai hồ sơ "Chính trị, thế giới" và "Nhà đầu tư".** Kiểm tra thật: hồ sơ NBA cho tin NBA, còn hai
> hồ sơ kia cho kết quả lạc đề (tin ẩm thực, du lịch, bất động sản cho hồ sơ chính trị) vì chỉ có 3 đến 6 bài đọc giả định, η
> khoảng 0,8 đến 0,9, và nhãn "newsworld" của MIND có lẫn tin địa phương. Nếu bị hỏi, xem mục Câu hỏi dễ gặp.

### 4. Khám phá và lọc cộng tác

**Làm:** kéo xuống hai mục cuối với hồ sơ NBA.

**Thấy:** mục Khám phá giống nhau với mọi người, mỗi tin ghi "n lượt đọc · n người" (tin đầu khoảng 25); mục Từ người đọc giống
bạn ghi "n/45 người đọc giống bạn đã đọc" (thường 1 đến 3, tối đa 50 người giống), với nhiều tin ngoài bóng rổ.

**Nói:** Khám phá là tin được nhiều người đọc nhất trong 24 giờ, không cá nhân hoá. Lọc cộng tác dựa trên người dùng: tìm 50
người đọc có tập tin đã đọc giống bạn nhất (cosine), cộng độ giống của những người đã đọc mỗi tin để chấm điểm. Mục này không
cần tin gợi ý giống tin đã đọc nên bổ sung cho Dành cho bạn. Số lượt đọc là mô phỏng: mỗi lượt gắn với một người trong 20.000
người đọc, nên số lượt đọc luôn bằng số người.

**Nếu bị hỏi vì sao tin hiện ra không liên quan:** mỗi người đọc mô phỏng chỉ bấm khoảng 6 tin mới trong kho 13.500 tin, nên
hai người hiếm khi trùng tin; mục này minh hoạ cơ chế hơn là đo chất lượng.

### 5. Người dùng thật của MIND

**Làm:** chọn người dùng đầu tiên trong nhóm "Người dùng MIND (lịch sử thật)" (hiện là `U666418`, 436 tin đã đọc năm 2019).

**Thấy:** cột hồ sơ liệt kê lịch sử đọc 2019 (chủ yếu đời sống, ẩm thực, thời sự) và mục Dành cho bạn gồm tin còn sống cùng chủ
đề; lý do "Vì bạn đã đọc" lấy từ lịch sử 2019.

**Nói:** mô hình không gắn tham số với từng người nên người dùng cũ vẫn được biểu diễn từ lịch sử, kể cả khi kho tin đã đổi
hoàn toàn. Với người có lịch sử dài, η chỉ khoảng 0,56: điểm dựa chủ yếu vào nội dung. Tin mới tinh vẫn vào top-10 được khi
khớp lịch sử (thử với một người dùng MIND có 576 tin và một bài vừa đăng, chưa có lượt đọc nào: hạng 8 trong 1.566 ứng viên).

> Người dùng MIND nào nằm trong 20.000 người đọc mô phỏng thì không xuất hiện trong danh sách chọn, nên người đầu danh sách
> có thể đổi nếu thay số người đọc.

### 6. Ràng buộc chuyên mục và độ mới

**Làm:** chọn chuyên mục "Tài chính" và bấm "6 giờ" (ở hồ sơ bất kỳ).

**Thấy:** danh sách chỉ còn tin tài chính đăng trong 6 giờ; số ứng viên giảm mạnh (khoảng 27). Nếu không đủ 10 tin, giao diện
báo đã nới độ mới trước, chuyên mục sau.

**Nói:** gợi ý dựa trên ràng buộc: lọc theo yêu cầu người dùng, nới lỏng khi thiếu tin.

### Kết thúc. Trang kết quả thực nghiệm

**Làm:** bấm "Kết quả thực nghiệm" trên thanh trên cùng, rồi **Ctrl+C** để tắt demo (trạng thái tự đặt lại).

**Nói:** hệ thống chính 3 seed (AUC 71,71 ± 0,02); bỏ độ phổ biến từ số click làm AUC giảm gần 4 điểm, lớn nhất trong mọi thành
phần.

## Câu hỏi dễ gặp

**Số lượt đọc có thật không?** Với tin mới là mô phỏng (có nhãn "mô phỏng"). Log gồm 20.000 người dùng MIND thật; mỗi click gắn
với một người đã được hiển thị tin đó và mỗi người bấm một tin tối đa một lần, nên một tin có 25 lượt đọc là 25 người khác nhau.
Con số lớn nhất khoảng 25 vì chỉ có 20.000 người cho 13.500 tin (mỗi người bấm khoảng 6 tin). Lượt bấm của người đang demo là
thật.

**Mô hình có dùng số liệu mô phỏng không?** Có, và cần nói rõ: nhánh độ phổ biến của mô hình đọc số lượt hiển thị và click theo
giờ từ log mô phỏng (cộng lượt bấm thật), nên thứ tự "Dành cho bạn" phụ thuộc vào giả định của mô phỏng, không phải hành vi đọc
thật. Chất lượng của mô hình được đánh giá offline trên MIND, không phải trên demo.

**Vì sao tin năm 2019 lại là "tin vừa đăng"?** MIND không ghi giờ đăng. Tin của tập test lấy lần hiển thị đầu tiên trong tập test
làm giờ đăng, chỉ giữ tin xuất hiện lần đầu trong 96 giờ cuối của tuần test, rồi dịch cả kho về hiện tại (bài mới nhất đúng
lúc mở demo). Khoảng cách giữa các tin được giữ nguyên.

**Tin mới tinh có được gợi ý không?** Có. Bài được mã hoá từ nội dung (khoảng 93 ms), vào tập ứng viên qua nguồn "mới nhất" và
"hợp sở thích". Thử trên demo với bài vừa đăng, chưa có hiển thị hay click: hạng 8 trong 1.566 với người dùng có lịch sử dài và
khớp chủ đề, nhưng hạng 60 trong 1.623 với hồ sơ mẫu NBA (η cao nên bài chưa có độ phổ biến khó lên top-10). Tin dưới 3 giờ trong
demo thường lên top vì log mô phỏng đã cho chúng số liệu.

**Vì sao không chấm cả kho mà chọn ứng viên?** Trên MIND-large, chấm cả 11.846 tin còn sống mất 23,8 ms, chấm 1.512 ứng viên mất
5,5 ms. Recall giảm từ 91,7% xuống 86,0% nhưng Top-10 không giảm (1,7% so với 1,4%). Nguồn "đang nổi" gánh phần lớn: một mình nó
đạt recall 84,6%; "đọc cùng" và "mới nhất" gần như không đóng góp trên dev.

**Vì sao lọc cộng tác trong demo là theo người dùng, khác trong mô hình?** Lọc cộng tác trong mô hình là theo tin, dựa trên đồ
thị đồng-click của tin MIND 2019 nên không chứa bài mới (bỏ nó AUC không đổi ý nghĩa thống kê). Mục "Từ người đọc giống bạn" dùng
được cho tin mới và dễ giải thích ("3/45 người giống bạn đã đọc"); kiểu theo tin vẫn có trong demo ở nguồn ứng viên "đọc cùng".

**Vì sao bỏ tin trùng với tin vừa đọc mà chỉ trong 24 giờ?** Trên MIND, tin gần như trùng với tin đã đọc mà đăng cách xa thường
là số sau của một chuyên mục định kỳ ("Week 11", "Week 12"), và người đọc vẫn bấm chúng (tỉ lệ click 8,6%, gấp đôi trung bình).
Tin cùng một sự kiện do nhiều báo đưa thì đăng gần như cùng lúc.

**Tính toán có lâu không?** Khởi động khoảng 40 giây. Mỗi lượt gợi ý (cả ba mục, khoảng 1.500 ứng viên) mất khoảng 0,3 giây;
riêng lọc cộng tác mất 1 đến 10 ms.

**Chất lượng trên báo năm 2026 là bao nhiêu?** Chưa đo được vì không có nhãn click thật. Mô hình học từ tin năm 2019.

## Phương án khi sự cố

- **Không có mạng:** bỏ qua nút "Lấy tin mới"; demo dùng các bài đã lưu trong `data/crawled` và kho tin tập test.
- **Cổng 8000 đang bận:** chạy với `--port 8001`.
- **Ảnh bài không hiện:** một số báo chặn nhúng ảnh; giao diện dùng biểu tượng chuyên mục thay thế. Tin tập test không có ảnh và
  link: tiêu đề chỉ ghi nhận lượt đọc.
- **Giao diện báo dữ liệu cũ sau vài giờ:** đồng hồ demo dừng ở 2 giờ sau tin mới nhất. Bấm "Lấy tin mới" (cần mạng) hoặc khởi
  động lại để kho tin được dịch về hiện tại.
- **Lần khởi động đầu mất rất lâu (hơn 10 phút):** kho tin tập test chưa có vector. Chạy `python -m newsrec.teststore` nếu thiếu
  `data/test_store`, rồi khởi động; vector được mã hoá một lần và lưu cache (khoảng 29 bài/giây trên CPU).
- **Muốn làm lại phần đang diễn:** bấm "Xoá lượt đọc trong demo", hoặc Ctrl+C rồi chạy lại để đặt lại toàn bộ.
