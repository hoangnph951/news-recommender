# Kịch bản thuyết trình: Đề xuất bài tập lớn – Hệ gợi ý tin tức cá nhân hoá

Theo file `de-xuat-bai-tap-lon-v2.pptx` (18 slide). Tổng thời lượng khoảng **10 phút**, chưa tính hỏi đáp.
Thời gian ghi ở mỗi slide là ước lượng khi nói với tốc độ bình thường.

| Phần | Slide | Thời gian |
|---|---|---|
| Mở đầu | 1–2 | 0:30 |
| 01 · Bài toán | 3–5 | 1:40 |
| 02 · Dữ liệu | 6–8 | 1:40 |
| 03 · Phương pháp | 9–16 | 6:10 |
| Kết thúc | 17–18 | 0:20 |

---

## Slide 1 · Trang bìa (15 giây)

> Em chào thầy cô và các bạn. Nhóm em xin trình bày đề xuất bài tập lớn môn Hệ gợi ý với đề tài
> **hệ gợi ý tin tức cá nhân hoá**. Nhóm sử dụng bộ dữ liệu MIND của Microsoft News và hướng tiếp cận
> học sâu với mô hình ngôn ngữ pretrain.

*(Giới thiệu tên thành viên nếu cần.)*

## Slide 2 · Nội dung trình bày (15 giây)

> Bài trình bày gồm ba phần. Thứ nhất là bài toán: vấn đề là gì, đầu vào và đầu ra của hệ thống.
> Thứ hai là dữ liệu MIND. Thứ ba, và cũng là phần chính, là phương pháp: mô hình, hệ thống và cách
> nhóm đánh giá.

## Slide 3 · Phần 01 – Bài toán (5 giây)

> Đầu tiên là bài toán.

## Slide 4 · Bài toán: gợi ý tin tức cá nhân hoá (45 giây)

> Mỗi ngày một trang báo điện tử đăng hàng nghìn tin mới. Người đọc không thể xem hết, nên rất dễ bỏ lỡ
> những tin mình thực sự quan tâm. Đây là vấn đề quá tải thông tin mà hệ gợi ý được sinh ra để giải quyết.
>
> Mục tiêu của nhóm là **gợi ý cho từng người những tin họ có khả năng đọc nhất**. Để làm được, hệ thống
> phải đáp ứng ba yêu cầu:
> - **Cá nhân hoá**: hai người khác nhau phải nhận được hai danh sách khác nhau, dựa trên lịch sử đọc của họ.
> - **Theo kịp thời gian**: tin tức "hết hạn" rất nhanh, nên hệ thống phải ưu tiên tin mới và tin đang được
>   nhiều người quan tâm.
> - **Người dùng mới**: người chưa có lịch sử đọc vẫn phải nhận được gợi ý hợp lý, tức là bài toán cold-start.

## Slide 5 · Đầu vào và đầu ra (50 giây)

> Đầu vào của hệ thống gồm ba thứ: **lịch sử đọc**, tức các tin người dùng đã click; **kho tin** với tiêu đề,
> tóm tắt và chuyên mục; và **thời điểm** người dùng mở trang, vì cùng một tin nhưng sáng nay và tuần sau có
> giá trị rất khác nhau.
>
> Mô hình học sâu chấm điểm từng tin và trả về **10 tin chưa đọc có khả năng được click cao nhất**. Mỗi tin
> đi kèm **lý do gợi ý**, ví dụ "Vì bạn đã đọc tin X" hoặc "Người đọc tin X cũng đọc tin này".
>
> Kịch bản sử dụng rất đơn giản: người dùng mở trang, nhận 10 tin gợi ý, đọc một tin, và danh sách gợi ý
> được cập nhật ngay theo lượt đọc đó.

## Slide 6 · Phần 02 – Dữ liệu (5 giây)

> Tiếp theo là dữ liệu.

## Slide 7 · Bộ dữ liệu MIND (50 giây)

> Nhóm dùng **MIND – Microsoft News Dataset**, bộ dữ liệu chuẩn cho bài toán gợi ý tin tức, lấy từ log
> đọc tin ẩn danh của Microsoft News năm 2019.
>
> Bộ dữ liệu có bốn file. **news.tsv** mô tả từng tin. **behaviors.tsv** ghi lại mỗi lượt hiển thị: người dùng
> được xem những tin nào và đã click tin nào. Hai file còn lại là vector của các **thực thể** Wikidata và
> **quan hệ** giữa chúng, đã được học sẵn bằng TransE.
>
> MIND có hai phiên bản. **MIND-small** khoảng 94 nghìn người dùng và 65 nghìn tin; **MIND-large** khoảng
> 1 triệu người dùng, 161 nghìn tin và 15,8 triệu lượt hiển thị. Vì MIND-small rẻ hơn khoảng mười lần, nhóm
> dùng nó để **thử và chọn cấu hình**, còn **kết quả chính** báo cáo trên MIND-large.

## Slide 8 · Minh hoạ dữ liệu (45 giây)

> Đây là hai dòng dữ liệu thật trong MIND.
>
> Bảng trên là một lượt hiển thị trong behaviors.tsv: người dùng U134050 đã đọc 31 tin trước đó; ở lượt này
> họ được hiển thị 16 tin và click vào tin N69938. Tin có hậu tố **-1** là được click, **-0** là không click.
> Như vậy mỗi lượt hiển thị chính là một bài toán xếp hạng nhỏ: trong 16 tin, tin nào nên đứng đầu.
>
> Bảng dưới là một tin trong news.tsv, gồm mã tin, chuyên mục, chuyên mục con, tiêu đề, tóm tắt và các thực
> thể được nhắc đến. Đây chính là các "view" mà mô hình sẽ dùng để hiểu nội dung tin.

## Slide 9 · Phần 03 – Phương pháp (5 giây)

> Và phần chính: phương pháp.

## Slide 10 · Kiến trúc mô hình (50 giây)

> Mô hình nhận ba đầu vào: **50 tin đọc gần nhất** của người dùng, **tin ứng viên** cần chấm điểm, và
> **giờ hiển thị**.
>
> Nó gồm ba khối chính, mỗi khối lấy ý tưởng từ một nhóm mô hình đã công bố:
> 1. **News encoder** biến mỗi tin thành một vector, kết hợp văn bản, chuyên mục và thực thể – theo PLM-NR,
>    NAML và DKN.
> 2. **User encoder** biến 50 tin đã đọc thành 32 vector sở thích – theo MINER.
> 3. **Click predictor** tính điểm click, kết hợp phần cá nhân hoá với độ phổ biến của tin – theo PP-Rec.
>
> Khối thứ tư là cách huấn luyện mô hình. Em sẽ đi lần lượt từng khối.

## Slide 11 · Khối 1 – News encoder (60 giây)

> Mỗi tin được nhìn từ bốn góc, hay bốn view.
>
> View quan trọng nhất là **văn bản**: tiêu đề và tóm tắt đi qua một mô hình ngôn ngữ pretrain 768 chiều,
> mặc định là bge-base. Đây là ý tưởng của PLM-NR: mô hình pretrain hiểu nghĩa câu tốt hơn nhiều so với
> word embedding kiểu GloVe mà NRMS dùng. Để chạy được trên GPU miễn phí, nhóm cache kết quả các tầng dưới
> và chỉ fine-tune 2 đến 4 tầng trên cùng.
>
> Ba view còn lại là **chuyên mục**, **chuyên mục con** – mỗi cái là một embedding như NAML – và **thực thể**,
> dùng vector TransE có sẵn trong MIND như DKN.
>
> Cuối cùng, một lớp **attention giữa các view** tự học xem với từng tin thì view nào quan trọng hơn, rồi gộp
> lại thành một vector tin 256 chiều.

## Slide 12 · Khối 2 – User encoder (60 giây)

> Lịch sử 50 tin, mỗi tin là vector từ khối 1, được cộng thêm **embedding vị trí** để mô hình biết tin nào
> vừa mới đọc, giống SASRec. Nhờ vậy mô hình nắm được cả sở thích ngắn hạn.
>
> Tiếp theo, **poly attention** của MINER dùng 32 mã truy vấn để tạo **32 vector sở thích**, mỗi vector đại diện
> cho một nhóm tin người dùng hay đọc. Khi chấm một tin ứng viên, mô hình **chọn những sở thích liên quan**
> đến tin đó để tạo vector người dùng riêng cho tin ấy.
>
> Có ba điểm đáng chú ý:
> - Dùng nhiều vector sở thích thay vì một: một người đọc cả thể thao lẫn tài chính sẽ không bị trộn thành
>   một sở thích "nửa thể thao nửa tài chính".
> - Mô hình **không dùng ID người dùng**, chỉ dùng lịch sử đọc, nên người dùng mới vẫn có biểu diễn.
> - Khi huấn luyện có thêm **học tương phản** theo CL4SRec: tạo hai bản biến đổi của cùng một lịch sử, bằng
>   cách che, cắt hoặc đảo thứ tự tin, rồi buộc hai biểu diễn gần nhau. Điều này giúp biểu diễn người dùng ổn
>   định hơn.

## Slide 13 · Khối 3 – Click predictor (70 giây)

> Điểm click được ghép từ hai phần: cá nhân hoá và độ phổ biến.
>
> **Phần cá nhân hoá** có ba thành phần:
> - **Điểm nội dung**: tích vô hướng giữa vector người dùng và vector tin, như NRMS.
> - **Lọc cộng tác item-based**: từ tập train, nhóm dựng đồ thị đồng-click – tin nào hay được đọc cùng nhau. Nếu
>   tin ứng viên thường được đọc cùng các tin trong lịch sử, điểm này cao. Đây cũng là nguồn của lý do
>   "Người đọc tin X cũng đọc tin này".
> - **Độ giống với các tin vừa đọc**, nhân với một hệ số **có dấu và học được**, khởi tạo bằng 0. Bài báo của
>   Wu và cộng sự năm 2022 đặt câu hỏi: đọc tin có giống gợi ý tuần tự không, người đọc muốn đọc tiếp chủ đề
>   vừa đọc hay muốn đổi sang chủ đề khác? Nhóm để dữ liệu tự trả lời: hệ số dương nghĩa là đọc tiếp, âm nghĩa
>   là muốn đa dạng.
>
> **Phần độ phổ biến** theo PP-Rec: số lượt click của tin trong 1 đến 72 giờ trước, cùng độ mới của tin. Nhóm
> chỉ đếm dữ liệu **trước** thời điểm hiển thị, nên không bị rò rỉ thông tin tương lai.
>
> Hai phần được trộn bởi **cổng η**: điểm cuối bằng (1 − η) nhân cá nhân hoá cộng η nhân phổ biến. η tính riêng
> cho từng người: người có ít lịch sử thì η lớn, tức dựa nhiều vào tin phổ biến. Đây là cách mô hình xử lý
> người dùng mới.

## Slide 14 · Khối 4 – Huấn luyện (40 giây)

> Về huấn luyện: mỗi mẫu gồm **1 tin được click và 4 tin không click** lấy từ cùng một lượt hiển thị. Mô hình
> học cách chọn đúng tin được click trong 5 tin đó.
>
> Hàm loss gồm **loss xếp hạng** cộng **loss học tương phản** ở khối 2.
>
> Mọi lựa chọn – dùng PLM nào, user encoder nào, cách huấn luyện nào – đều được **quyết định bằng thực nghiệm
> trên MIND-small**, sau đó chỉ cấu hình thắng mới chạy trên MIND-large, với **3 seed** để báo trung bình và
> độ lệch chuẩn.

## Slide 15 · Kiến trúc hệ thống (40 giây)

> Hệ thống chia làm hai phần theo phần cứng.
>
> Phần cần **GPU** chạy trên Kaggle: tải dữ liệu MIND, tiền xử lý thành mảng gọn và cache đầu ra PLM, huấn
> luyện trên small rồi large, đánh giá, và đóng gói kết quả gồm trọng số mô hình và vector tin tính sẵn.
>
> Gói kết quả này được tải về máy cá nhân, nơi phần **CPU** chạy: API FastAPI chấm điểm và ghi lại click, giao
> diện web hiển thị gợi ý kèm lý do. Vì vector tin đã tính sẵn, demo chạy được mà không cần GPU.

## Slide 16 · Đánh giá và sản phẩm (50 giây)

> Nhóm đánh giá bằng bốn độ đo xếp hạng: **AUC, MRR, nDCG@5 và nDCG@10**, tính trên **toàn bộ tin** của mỗi lượt
> hiển thị, giống script chính thức của MIND. Ngoài kết quả chung, nhóm báo thêm riêng cho người dùng đã có
> trong tập train và người dùng mới.
>
> Mô hình được so với ba baseline: gợi ý tin phổ biến, gợi ý theo nội dung bằng TF-IDF, và NRMS do nhóm tự
> chạy lại trong cùng điều kiện. **Mục tiêu tối thiểu là AUC vượt NRMS, 67,76**; mức cải thiện được kiểm tra
> bằng paired bootstrap.
>
> Sản phẩm cuối gồm ba thứ: **demo web** gợi ý tin kèm lý do, có bộ lọc chuyên mục và độ mới cho người dùng
> mới; **mã nguồn**; và **báo cáo**.

## Slide 17 · Tài liệu tham khảo (10 giây)

> Đây là các tài liệu chính nhóm dựa vào, từ bài báo giới thiệu MIND đến các mô hình NRMS, NAML, DKN,
> PLM-NR, MINER, PP-Rec và CL4SRec.

## Slide 18 · Cảm ơn (10 giây)

> Phần trình bày của nhóm em đến đây là kết thúc. Em cảm ơn thầy cô và các bạn đã lắng nghe, nhóm em rất mong
> nhận được góp ý.

---

## Chuẩn bị hỏi đáp

**Vì sao chọn MIND mà không dùng dữ liệu báo tiếng Việt?**
MIND là benchmark chuẩn, có nhãn click thật, có bảng xếp hạng để so sánh. Dữ liệu báo tiếng Việt công khai
thường không có log click của người dùng.

**Mô hình của nhóm có gì mới so với các bài báo?**
Nhóm không đề xuất kiến trúc hoàn toàn mới mà ghép các thành phần đã chứng minh hiệu quả (PLM-NR, MINER, PP-Rec,
CL4SRec) và thêm hai phần: điểm lọc cộng tác item-based từ đồ thị đồng-click, và hệ số có dấu cho độ giống
với tin vừa đọc để kiểm chứng giả thuyết đọc tiếp hay đổi chủ đề. Mỗi thành phần được đánh giá bằng ablation
trên MIND-small.

**Vì sao chọn cấu hình trên MIND-small?**
Chạy MIND-large tốn khoảng mười lần thời gian; GPU miễn phí của Kaggle có giới hạn giờ. Chọn trên small rồi
chỉ chạy cấu hình thắng trên large là cách tiết kiệm mà vẫn có cơ sở thực nghiệm.

**Người dùng mới được xử lý thế nào?**
Ba cách: mô hình không dùng ID người dùng nên ai có vài lượt đọc là có biểu diễn ngay; cổng η tăng trọng số
độ phổ biến khi lịch sử ít; và trong demo người dùng có thể chọn chuyên mục, độ mới (gợi ý dựa trên ràng buộc,
hệ thống tự nới lỏng nếu không đủ tin).

**Làm sao tránh rò rỉ dữ liệu từ tương lai?**
Độ phổ biến chỉ đếm click và lượt hiển thị ở các giờ trước giờ của lượt hiển thị đang chấm. Có test tự động
kiểm tra điều này.

**Vì sao đánh giá trên dev mà không phải test?**
Tập test của MIND không công bố nhãn. Số liệu trong slide L9 là kết quả leaderboard trên test, nên nhóm dùng làm
tham chiếu; so sánh chính là với NRMS tự chạy lại trên cùng tập dev.

**Vì sao 50 tin lịch sử, 32 vector sở thích?**
50 tin là độ dài lịch sử thường dùng trên MIND (NRMS, MINER), đủ phủ phần lớn người dùng. 32 vector theo cấu
hình của MINER; con số này có thể điều chỉnh trong thực nghiệm trên MIND-small.

**Lý do gợi ý được sinh ra thế nào?**
"Vì bạn đã đọc…" lấy 3 tin trong lịch sử có trọng số attention cao nhất khi user encoder chấm tin đó, tức
những tin đã "kéo" tin này lên; "Người đọc … cũng đọc" lấy từ đồ thị đồng-click của lọc cộng tác.
