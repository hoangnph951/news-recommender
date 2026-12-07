# Kịch bản thuyết trình: Đề xuất bài tập lớn – Hệ gợi ý tin tức cá nhân hoá

Theo file `de-xuat-bai-tap-lon-v2.pptx` (18 slide). Tổng thời lượng khoảng **12 phút**, chưa tính hỏi đáp.
Thời gian ghi ở mỗi slide là ước lượng khi nói với tốc độ bình thường.

Các đoạn bắt đầu bằng **"Vì sao…"** là lý do lựa chọn. Nếu bị giới hạn 10 phút, rút gọn các đoạn này còn một câu;
bảng ở cuối file tóm tắt đầy đủ để trả lời khi bị hỏi.

| Phần | Slide | Thời gian |
|---|---|---|
| Mở đầu | 1–2 | 0:30 |
| 01 · Bài toán | 3–5 | 1:40 |
| 02 · Dữ liệu | 6–8 | 1:50 |
| 03 · Phương pháp | 9–16 | 8:00 |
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
>
> Ba yêu cầu này cũng là sợi chỉ xuyên suốt: mỗi thành phần trong mô hình phía sau đều nhằm giải quyết ít nhất
> một trong ba yêu cầu.

## Slide 5 · Đầu vào và đầu ra (50 giây)

> Đầu vào của hệ thống gồm ba thứ: **lịch sử đọc**, tức các tin người dùng đã click; **kho tin** với tiêu đề,
> tóm tắt và chuyên mục; và **thời điểm** người dùng mở trang, vì cùng một tin nhưng sáng nay và tuần sau có
> giá trị rất khác nhau.
>
> Mô hình học sâu chấm điểm từng tin và trả về **10 tin chưa đọc có khả năng được click cao nhất**. Mỗi tin
> đi kèm **lý do gợi ý**, ví dụ "Vì bạn đã đọc tin X" hoặc "Người đọc tin X cũng đọc tin này".
>
> **Vì sao kèm lý do?** Người đọc tin tưởng và bấm vào gợi ý nhiều hơn khi hiểu vì sao tin đó xuất hiện; đây là
> một trong các mục tiêu của hệ gợi ý trong bài giảng L1.
>
> Kịch bản sử dụng rất đơn giản: người dùng mở trang, nhận 10 tin gợi ý, đọc một tin, và danh sách gợi ý
> được cập nhật ngay theo lượt đọc đó.

## Slide 6 · Phần 02 – Dữ liệu (5 giây)

> Tiếp theo là dữ liệu.

## Slide 7 · Bộ dữ liệu MIND (60 giây)

> Nhóm dùng **MIND – Microsoft News Dataset**, bộ dữ liệu chuẩn cho bài toán gợi ý tin tức, lấy từ log
> đọc tin ẩn danh của Microsoft News năm 2019.
>
> **Vì sao chọn MIND?** Đây là bộ dữ liệu tin tức công khai lớn nhất có **log hiển thị thật**: ta biết người dùng
> đã thấy những tin nào và bỏ qua tin nào, chứ không chỉ biết tin họ click. Nhờ vậy có thể đánh giá đúng bài toán
> xếp hạng. MIND còn có bảng xếp hạng công khai và là dữ liệu của các mô hình trong bài giảng L9, nên kết quả của
> nhóm so sánh được trực tiếp.
>
> Bộ dữ liệu có bốn file. **news.tsv** mô tả từng tin. **behaviors.tsv** ghi lại mỗi lượt hiển thị: người dùng
> được xem những tin nào và đã click tin nào. Hai file còn lại là vector của các **thực thể** Wikidata và
> **quan hệ** giữa chúng, đã được học sẵn bằng TransE.
>
> MIND có hai phiên bản. **MIND-small** khoảng 94 nghìn người dùng và 65 nghìn tin; **MIND-large** khoảng
> 1 triệu người dùng, 161 nghìn tin và 15,8 triệu lượt hiển thị.
>
> **Vì sao dùng cả hai?** MIND-small rẻ hơn khoảng mười lần, nên nhóm dùng nó để **thử và chọn cấu hình**, khoảng
> hai mươi lần chạy. Chỉ cấu hình thắng mới chạy trên MIND-large để báo **kết quả chính**, vừa nằm trong giới hạn
> GPU miễn phí, vừa có kết quả trên dữ liệu đầy đủ.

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

## Slide 10 · Kiến trúc mô hình (55 giây)

> Mô hình nhận ba đầu vào: **50 tin đọc gần nhất** của người dùng, **tin ứng viên** cần chấm điểm, và
> **giờ hiển thị**.
>
> Nó gồm ba khối chính, mỗi khối lấy ý tưởng từ một nhóm mô hình đã công bố:
> 1. **News encoder** biến mỗi tin thành một vector, kết hợp văn bản, chuyên mục và thực thể – theo PLM-NR,
>    NAML và DKN.
> 2. **User encoder** biến 50 tin đã đọc thành 32 vector sở thích – theo MINER.
> 3. **Click predictor** tính điểm click, kết hợp phần cá nhân hoá với độ phổ biến của tin – theo PP-Rec.
>
> **Vì sao ghép các thành phần đã công bố thay vì tự thiết kế từ đầu?** Mỗi thành phần đã được chứng minh trên
> chính MIND, và mỗi cái giải quyết một yêu cầu ở slide 4: hiểu nội dung tin, cá nhân hoá, và theo kịp thời gian.
> Phần đóng góp của nhóm là ghép chúng lại, thêm lọc cộng tác và độ giống với tin vừa đọc, rồi dùng ablation để
> đo xem từng thành phần giúp được bao nhiêu.
>
> **Vì sao tách tin và người dùng thành hai khối riêng?** Vector tin chỉ phụ thuộc nội dung nên tính sẵn một lần
> cho cả kho tin; khi có người mở trang, chỉ cần tính vector người dùng rồi nhân với các vector tin có sẵn. Nhờ
> vậy demo chấm được hơn 160 nghìn tin bằng CPU.
>
> Khối thứ tư là cách huấn luyện mô hình. Em sẽ đi lần lượt từng khối.

## Slide 11 · Khối 1 – News encoder (80 giây)

> Mỗi tin được nhìn từ bốn góc, hay bốn view.
>
> View quan trọng nhất là **văn bản**: tiêu đề và tóm tắt đi qua một mô hình ngôn ngữ pretrain 768 chiều,
> mặc định là bge-base.
>
> **Vì sao dùng mô hình ngôn ngữ pretrain thay vì GloVe như NRMS?** GloVe gán mỗi từ một vector cố định, không
> hiểu ngữ cảnh: "Apple" trong tin công nghệ và tin nông nghiệp là một. Mô hình pretrain hiểu nghĩa cả câu, và
> PLM-NR đã cho thấy thay GloVe bằng mô hình pretrain tăng rõ kết quả trên MIND.
>
> **Vì sao bge-base, kích thước base 768 chiều?** bge được huấn luyện riêng cho việc so khớp nghĩa giữa các câu,
> rất gần với việc so tin ứng viên với tin đã đọc. Bản base vừa với GPU miễn phí; bản large chậm và nặng gấp
> khoảng ba lần. Đây là lựa chọn mặc định; nhóm vẫn so với bert-base và roberta-base trên MIND-small rồi mới chốt.
>
> **Vì sao dùng cả tóm tắt?** Tiêu đề tin thường ngắn và "giật tít", tóm tắt bổ sung thông tin thật của bài.
>
> **Vì sao chỉ fine-tune 2 đến 4 tầng trên cùng?** Fine-tune cả 12 tầng với hơn 160 nghìn tin không vừa một phiên
> Kaggle 12 giờ. Nhóm chạy các tầng dưới một lần rồi lưu lại, chỉ học lại vài tầng trên cùng, giống cách làm của
> PLM-NR. Số tầng 2 hay 4 cũng được chọn bằng thực nghiệm.
>
> Ba view còn lại là **chuyên mục**, **chuyên mục con** – mỗi cái là một embedding như NAML – và **thực thể**,
> dùng vector TransE có sẵn trong MIND như DKN.
>
> **Vì sao thêm các view này?** Chuyên mục là tín hiệu rẻ mà rất mạnh khi tiêu đề mơ hồ. Thực thể mang kiến thức
> nền: biết "Messi" liên quan đến bóng đá dù tiêu đề không nhắc chữ "bóng đá".
>
> Cuối cùng, một lớp **attention giữa các view** gộp lại thành một vector tin 256 chiều. **Vì sao dùng attention
> thay vì ghép cố định?** Mỗi tin dựa vào view khác nhau: tin có tiêu đề rõ thì văn bản quan trọng, tin tiêu đề mơ
> hồ thì chuyên mục quan trọng hơn. Attention để mô hình tự chọn cho từng tin. Vector 256 chiều đủ gọn để lưu sẵn
> cho cả kho tin.

## Slide 12 · Khối 2 – User encoder (80 giây)

> Đầu vào là lịch sử đọc, tối đa 50 tin, mỗi tin là một vector từ khối 1. **Vì sao 50 tin?** Đây là độ dài
> chuẩn mà NRMS và MINER dùng trên MIND, đủ phủ phần lớn người dùng mà chi phí vẫn vừa phải.
>
> Mỗi vị trí trong lịch sử có một **embedding vị trí** học được, như trong SASRec, cộng vào vector tin để mô hình
> biết **thứ tự đọc**. **Vì sao cần thứ tự?** Sở thích đọc tin thay đổi nhanh, tin vừa đọc phản ánh mối quan tâm
> hiện tại tốt hơn tin đọc từ lâu. **Vì sao chỉ dùng embedding vị trí mà không dùng cả self-attention và FFN của
> SASRec?** Nghiên cứu của Wu và cộng sự năm 2022 cho thấy đọc tin không mang tính tuần tự mạnh, nên một cách
> đánh dấu thứ tự nhẹ là đủ; ablation bỏ embedding vị trí sẽ kiểm chứng điều này.
>
> Tiếp theo, **poly attention** của MINER dùng **32 context code học được**. Mỗi code chú ý vào những tin khác
> nhau trong lịch sử và tạo ra một **vector sở thích**, nên ta có 32 vector u một đến u ba mươi hai, mỗi vector là
> một khía cạnh sở thích.
>
> Khi chấm một tin ứng viên có vector h c, mô hình tính trọng số **beta k** cho từng sở thích theo độ hợp với tin
> đó, rồi cộng lại thành **vector người dùng riêng cho tin đó**. Tích vô hướng của vector này với h c là
> **điểm nội dung**, được đưa sang khối 3.
>
> **Vì sao chọn MINER?** Một người thường đọc nhiều chủ đề. Nén tất cả vào một vector như NRMS thì người đọc cả
> thể thao lẫn tài chính bị trộn thành "nửa này nửa kia", và tin nào cũng chỉ hợp một nửa. Với 32 vector, khi chấm
> tin thể thao thì sở thích thể thao chiếm phần lớn. MINER cũng nằm trong nhóm đứng đầu bảng xếp hạng MIND. Dù vậy,
> nhóm vẫn so MINER với ba loại user encoder khác trên MIND-small trước khi chốt.
>
> **Vì sao không dùng ID người dùng?** Rất nhiều người dùng trong tập đánh giá không xuất hiện khi huấn luyện; ID
> của họ không có vector nào. Chỉ dựa vào lịch sử đọc thì ai có vài tin là có biểu diễn ngay; người chưa có lịch
> sử thì được gợi ý theo độ phổ biến.
>
> Khi huấn luyện có thêm hai loss phụ. **Disagreement regularization** của MINER: nếu không có nó, 32 vector có
> thể học thành 32 bản giống nhau. **Học tương phản** theo CL4SRec: lịch sử click có nhiễu, như click nhầm, nên
> nhóm buộc hai bản biến đổi của cùng một lịch sử cho vector gần nhau để biểu diễn ổn định hơn.
>
> Bản biến đổi được tạo bằng một trong ba phép, chọn ngẫu nhiên:
> - **Che (mask)**: bỏ ngẫu nhiên khoảng 30% số tin trong lịch sử, nhưng luôn giữ tin đọc gần nhất.
> - **Cắt (crop)**: chỉ giữ một đoạn liên tiếp dài khoảng 60% lịch sử.
> - **Đảo (reorder)**: xáo thứ tự một đoạn liên tiếp dài khoảng 30% lịch sử.
>
> Hai bản của cùng một người phải cho vector gần nhau, còn vector của những người khác trong cùng batch phải xa
> ra. **Vì sao ba phép này?** Mỗi phép mô phỏng một kiểu nhiễu thật: che là thiếu vài cú click, cắt là chỉ thấy một
> giai đoạn đọc, đảo là thứ tự đọc lộn xộn trong một khoảng ngắn. Mô hình phải nhận ra "vẫn là người này" dù lịch
> sử bị xáo trộn, tức là nắm được sở thích cốt lõi.

## Slide 13 · Khối 3 – Click predictor (90 giây)

> Điểm click được ghép từ hai phần: cá nhân hoá và độ phổ biến.
>
> **Phần cá nhân hoá** có ba thành phần:
> - **Điểm nội dung**: tích vô hướng giữa vector người dùng và vector tin, như NRMS. **Vì sao tích vô hướng?** Nó
>   rẻ, và cho phép tính sẵn vector tin như đã nói.
> - **Lọc cộng tác item-based**: từ tập train, nhóm dựng đồ thị đồng-click – tin nào hay được đọc cùng nhau. Nếu
>   tin ứng viên thường được đọc cùng các tin trong lịch sử, điểm này cao. Đây cũng là nguồn của lý do
>   "Người đọc tin X cũng đọc tin này".
>
>   **Vì sao thêm lọc cộng tác khi đã có nội dung?** Nó bắt được những mối liên hệ mà nội dung không thấy: người
>   đọc tin bóng đá hay đọc tiếp tin chuyển nhượng, dù chữ trong hai tin khác nhau. **Vì sao item-based mà không
>   phải user-based hay phân rã ma trận?** Item-based không cần ID người dùng và không phải huấn luyện lại: đọc một
>   tin là có điểm ngay. Đồ thị được chụp lại theo từng ngày, mỗi lượt hiển thị chỉ dùng dữ liệu của các ngày trước
>   đó, để mô hình không nhìn thấy đáp án khi huấn luyện.
> - **Độ giống với các tin vừa đọc**, nhân với một hệ số **có dấu và học được**, khởi tạo bằng 0.
>
>   **Vì sao có dấu?** Bài báo của Wu và cộng sự năm 2022 đặt câu hỏi: người đọc muốn đọc tiếp chủ đề vừa đọc hay
>   muốn đổi sang chủ đề khác? Attention chỉ có trọng số dương nên không thể "trừ điểm" tin trùng lặp. Một hệ số có
>   dấu để dữ liệu tự trả lời: dương nghĩa là đọc tiếp, âm nghĩa là muốn đa dạng.
>
> Ba thành phần được **cộng** lại. **Vì sao cộng?** Khi thiếu tín hiệu, ví dụ tin mới chưa ai đọc nên lọc cộng tác
> bằng 0, điểm nội dung vẫn giữ nguyên, tin mới không bị phạt oan. Trọng số của từng phần do mô hình tự học.
>
> **Phần độ phổ biến** theo PP-Rec: số lượt click của tin trong 1 đến 72 giờ trước, cùng độ mới của tin. **Vì sao
> cần?** Tin tức có vòng đời rất ngắn, tin đang hot là tín hiệu rất mạnh, và đây là thông tin duy nhất có được với
> người dùng mới. Nhóm chỉ đếm dữ liệu **trước** thời điểm hiển thị, nên không bị rò rỉ thông tin tương lai.
>
> Hai phần được trộn bởi **cổng η**: điểm cuối bằng (1 − η) nhân cá nhân hoá cộng η nhân phổ biến. **Vì sao η
> riêng cho từng người thay vì một hằng số?** Người đọc nhiều cần cá nhân hoá, người mới cần tin phổ biến; một
> hằng số chung sẽ sai với cả hai nhóm. η được tính từ vector người dùng và độ dài lịch sử, nên người có ít lịch sử
> thì η lớn. Đây là cách mô hình xử lý người dùng mới.

## Slide 14 · Khối 4 – Huấn luyện (55 giây)

> Về huấn luyện: mỗi mẫu gồm **1 tin được click và 4 tin không click** lấy từ cùng một lượt hiển thị. Mô hình
> học cách chọn đúng tin được click trong 5 tin đó.
>
> **Vì sao lấy tin âm trong cùng lượt hiển thị?** Đó là những tin người dùng đã thấy mà không chọn, tức tín hiệu
> "không thích" thật, tốt hơn tin ngẫu nhiên trong kho. **Vì sao 4 tin?** Đây là cấu hình chuẩn của NRMS, vừa đủ
> khó mà mỗi mẫu vẫn nhẹ. Nhóm cũng so với cách học trên cả lượt hiển thị trên MIND-small.
>
> Hàm loss gồm **loss xếp hạng** cộng hai loss phụ ở khối 2. Loss xếp hạng buộc tin được click có điểm cao hơn
> 4 tin kia, đúng với việc xếp hạng khi đánh giá.
>
> Mọi lựa chọn – dùng PLM nào, user encoder nào, cách huấn luyện nào – đều được **quyết định bằng thực nghiệm
> trên MIND-small**, sau đó chỉ cấu hình thắng mới chạy trên MIND-large. **Vì sao 3 seed?** Cùng một cấu hình
> nhưng khởi tạo ngẫu nhiên khác nhau thì kết quả có thể chênh vài phần mười; báo trung bình và độ lệch chuẩn cho
> biết cải thiện là thật hay do may.

## Slide 15 · Kiến trúc hệ thống (50 giây)

> Hệ thống chia làm hai phần theo phần cứng.
>
> Phần cần **GPU** chạy trên Kaggle: tải dữ liệu MIND, tiền xử lý thành mảng gọn và cache đầu ra PLM, huấn
> luyện trên small rồi large, đánh giá, và đóng gói kết quả gồm trọng số mô hình và vector tin tính sẵn.
>
> Gói kết quả này được tải về máy cá nhân, nơi phần **CPU** chạy: API FastAPI chấm điểm và ghi lại click, giao
> diện web hiển thị gợi ý kèm lý do.
>
> **Vì sao tách như vậy?** Nhóm không có GPU riêng; Kaggle cho GPU miễn phí nhưng chỉ 12 giờ mỗi phiên, nên code
> huấn luyện có thể dừng và chạy tiếp đúng chỗ. Demo chỉ cần vector tin đã tính sẵn nên chạy được trên laptop.
> **Vì sao FastAPI?** Nhẹ, cùng ngôn ngữ Python với mô hình, nên dùng lại được code chấm điểm.

## Slide 16 · Đánh giá và sản phẩm (65 giây)

> Nhóm đánh giá bằng bốn độ đo xếp hạng: **AUC, MRR, nDCG@5 và nDCG@10**, tính trên **toàn bộ tin** của mỗi lượt
> hiển thị, giống script chính thức của MIND. Ngoài kết quả chung, nhóm báo thêm riêng cho người dùng đã có
> trong tập train và người dùng mới.
>
> **Vì sao các độ đo này?** Đây là bốn độ đo chính thức của MIND và của bài giảng L8, L9, nên so sánh được trực
> tiếp. AUC đo khả năng xếp tin click trên tin không click; MRR và nDCG chú trọng các vị trí đầu danh sách, nơi
> người dùng thật sự nhìn vào. **Vì sao xếp hạng toàn bộ tin thay vì lấy mẫu?** Lấy mẫu vài tin âm làm kết quả đẹp
> giả. **Vì sao báo riêng người dùng mới?** Để kiểm chứng yêu cầu cold-start ở slide 4.
>
> Mô hình được so với ba baseline: gợi ý tin phổ biến, gợi ý theo nội dung bằng TF-IDF, và NRMS do nhóm tự
> chạy lại trong cùng điều kiện. **Vì sao ba baseline này?** Tin phổ biến là mốc không cá nhân hoá, và với tin tức
> nó mạnh hơn ta tưởng. TF-IDF là gợi ý theo nội dung cổ điển của bài giảng L4. NRMS là mô hình học sâu chuẩn trong
> L9; nhóm tự chạy lại để so trong cùng điều kiện, thay vì chỉ lấy số trong bài báo.
>
> **Mục tiêu tối thiểu là AUC vượt NRMS, 67,76**; mức cải thiện được kiểm tra bằng paired bootstrap, để biết cải
> thiện có ý nghĩa thống kê hay chỉ do ngẫu nhiên.
>
> Sản phẩm cuối gồm ba thứ: **demo web** gợi ý tin kèm lý do, có bộ lọc chuyên mục và độ mới cho người dùng
> mới; **mã nguồn**; và **báo cáo**. **Vì sao có bộ lọc?** Đây là gợi ý dựa trên ràng buộc của bài giảng L5: người
> chưa có lịch sử tự nói mình muốn gì, hệ thống tự nới lỏng nếu không đủ tin.

## Slide 17 · Tài liệu tham khảo (10 giây)

> Đây là các tài liệu chính nhóm dựa vào, từ bài báo giới thiệu MIND đến các mô hình NRMS, NAML, DKN,
> PLM-NR, MINER, PP-Rec và CL4SRec.

## Slide 18 · Cảm ơn (10 giây)

> Phần trình bày của nhóm em đến đây là kết thúc. Em cảm ơn thầy cô và các bạn đã lắng nghe, nhóm em rất mong
> nhận được góp ý.

---

## Bảng lý do lựa chọn

Dùng để ôn trước khi thuyết trình và trả lời câu hỏi "vì sao chọn X mà không chọn Y".

| Lựa chọn | Phương án khác | Lý do chọn |
|---|---|---|
| Dữ liệu MIND | Adressa, dữ liệu báo tiếng Việt | Có log hiển thị thật (biết tin bị bỏ qua), lớn, có bảng xếp hạng, là dữ liệu của bài giảng L9 |
| Chọn cấu hình trên MIND-small, kết quả trên MIND-large | Làm hết trên MIND-large | Small rẻ hơn khoảng 10 lần; khoảng 20 lần chạy thử không vừa quota GPU nếu chạy trên large |
| Mô hình ngôn ngữ pretrain | GloVe (NRMS, NAML) | Hiểu nghĩa theo ngữ cảnh; PLM-NR cho thấy tăng rõ trên MIND |
| bge-base 768 chiều | bert-base, roberta-base, bản large | Huấn luyện cho so khớp nghĩa câu; bản base vừa GPU miễn phí; vẫn so trên MIND-small trước khi chốt |
| Fine-tune 2–4 tầng trên, cache tầng dưới | Fine-tune toàn bộ, đóng băng toàn bộ | Vừa một phiên Kaggle 12 giờ mà vẫn thích nghi với tin tức; có ablation "PLM đóng băng" |
| Tiêu đề + tóm tắt | Chỉ tiêu đề | Tiêu đề ngắn, giật tít; có ablation "chỉ dùng tiêu đề" |
| View chuyên mục, chuyên mục con, thực thể | Chỉ văn bản | Tín hiệu rẻ khi tiêu đề mơ hồ; thực thể mang kiến thức nền; có ablation bỏ view |
| Attention giữa các view | Ghép cố định | Mỗi tin dựa vào view khác nhau |
| Lịch sử 50 tin | Ngắn hơn hoặc dài hơn | Chuẩn của NRMS, MINER trên MIND; phủ phần lớn người dùng |
| Embedding vị trí (không self-attention, FFN) | SASRec đầy đủ, GRU (LSTUR), không có thứ tự | Đọc tin chỉ tuần tự yếu (Wu 2022) nên đủ nhẹ; có ablation bỏ embedding vị trí |
| MINER 32 sở thích, trộn theo tin ứng viên | Trung bình, NRMS một vector, candidate-aware một vector | Người đọc nhiều chủ đề; MINER thuộc nhóm đầu bảng xếp hạng; vẫn so cả 4 trên MIND-small |
| Không dùng ID người dùng | Embedding ID người dùng | Nhiều người dùng đánh giá không có trong train; người mới có biểu diễn ngay |
| Disagreement regularization | Không có | Tránh 32 vector sở thích giống nhau |
| Học tương phản (CL4SRec), trọng số 0,1 | Không có | Lịch sử có click nhiễu; có ablation bỏ học tương phản |
| Ba phép biến đổi: che 30%, cắt 60%, đảo 30% | Chỉ một phép, hoặc thêm/bớt tin ngẫu nhiên từ kho | Mỗi phép mô phỏng một kiểu nhiễu thật (thiếu click, chỉ thấy một giai đoạn, thứ tự lộn xộn); đúng bộ phép của CL4SRec |
| Lọc cộng tác item-based | User-based, phân rã ma trận | Không cần ID, không cần huấn luyện lại; bắt liên hệ mà nội dung không thấy |
| Đồ thị CF chụp theo ngày | Một đồ thị từ toàn bộ train | Một đồ thị chứa luôn click của lượt đang học, mô hình nhìn thấy đáp án |
| Độ giống tin vừa đọc, hệ số có dấu | Không có, hoặc hệ số dương | Kiểm chứng đọc tiếp hay đổi chủ đề; attention không trừ điểm được |
| Cộng các điểm cá nhân hoá | Nhân, trộn lồi | Thiếu tín hiệu (tin mới) thì không làm hại điểm nội dung |
| Độ phổ biến 1–72 giờ, chỉ dùng quá khứ | Không có, hoặc dùng tổng click | Tin tức sống ngắn; tín hiệu duy nhất cho người mới; không rò rỉ tương lai |
| Cổng η theo từng người | Hằng số chung | Người đọc nhiều và người mới cần mức pha trộn khác nhau |
| Mẫu 1 click + 4 không click cùng lượt | Âm ngẫu nhiên, cả lượt (listwise) | Âm "thật" (đã thấy mà bỏ qua); chuẩn NRMS; vẫn so với listwise trên MIND-small |
| 3 seed + paired bootstrap | Một lần chạy | Tách cải thiện thật khỏi may rủi |
| AUC, MRR, nDCG@5, nDCG@10 trên toàn bộ tin | Lấy mẫu tin âm | Độ đo chính thức của MIND, so được với L9; lấy mẫu làm kết quả đẹp giả |
| Baseline phổ biến, TF-IDF, NRMS tự chạy lại | Chỉ lấy số trong bài báo | Có mốc không cá nhân hoá, mốc nội dung cổ điển, mốc học sâu cùng điều kiện |
| Kaggle GPU + demo CPU | Thuê GPU | Miễn phí; vector tin tính sẵn nên demo không cần GPU |
| Gợi ý theo ràng buộc trong demo (L5) | Chỉ tin phổ biến cho người mới | Người mới tự chọn chuyên mục, độ mới; tự nới lỏng khi không đủ tin |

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
Độ phổ biến chỉ đếm click và lượt hiển thị ở các giờ trước giờ của lượt hiển thị đang chấm. Đồ thị lọc cộng tác
được chụp theo từng ngày: lượt hiển thị ngày d chỉ dùng lịch sử và click của các ngày trước d, nên click của chính
lượt đó không lọt vào đặc trưng. Cả hai đều có test tự động kiểm tra.

**Vì sao đánh giá trên dev mà không phải test?**
Tập test của MIND không công bố nhãn. Số liệu trong slide L9 là kết quả leaderboard trên test, nên nhóm dùng làm
tham chiếu; so sánh chính là với NRMS tự chạy lại trên cùng tập dev.

**Vì sao 50 tin lịch sử, 32 vector sở thích?**
50 tin là độ dài lịch sử thường dùng trên MIND (NRMS, MINER), đủ phủ phần lớn người dùng. 32 vector theo cấu
hình của MINER; con số này có thể điều chỉnh trong thực nghiệm trên MIND-small.

**Học tương phản tạo hai bản biến đổi thế nào?**
Với mỗi người dùng có ít nhất 2 tin trong lịch sử, mỗi bản chọn ngẫu nhiên một trong ba phép: che 30% số tin (luôn
giữ tin gần nhất), cắt giữ một đoạn liên tiếp 60%, hoặc đảo thứ tự một đoạn liên tiếp 30%. Hai bản đi qua user
encoder; loss (nhiệt độ 0,2) kéo hai vector của cùng một người lại gần và đẩy vector của những người khác trong
batch ra xa. Loss này nhân trọng số 0,1 và chỉ dùng khi huấn luyện.

**Phép cắt và đảo có mâu thuẫn với embedding vị trí không?**
Có một phần: hai phép này có thể đụng vào các tin vừa đọc, trong khi embedding vị trí muốn giữ thông tin thứ tự.
CL4SRec gốc cũng dùng embedding vị trí kèm phép đảo; lập luận là đảo một đoạn ngắn chỉ là nhiễu cục bộ, không đổi
sở thích tổng thể. Nhóm dự định cố định vài tin gần nhất khi cắt và đảo, và ablation bỏ học tương phản sẽ cho biết
loss này giúp hay hại.

**Lý do gợi ý được sinh ra thế nào?**
"Vì bạn đã đọc…" lấy 3 tin trong lịch sử có trọng số attention cao nhất khi user encoder chấm tin đó, tức
những tin đã "kéo" tin này lên; "Người đọc … cũng đọc" lấy từ đồ thị đồng-click của lọc cộng tác.
