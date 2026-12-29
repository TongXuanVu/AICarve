# AICarve — carving có AI dẫn đường

Đồ án cộng điểm môn NT212 (An toàn Thông tin – Khôi phục Dữ liệu sau Sự cố).

Câu hỏi của đồ án: khi hệ thống tệp mất metadata, một mô hình học máy nhận dạng
loại tệp từ byte thô có giúp khôi phục được nhiều tệp phân mảnh hơn carver chữ
ký cổ điển không, và đo thế nào cho trung thực.

Toàn bộ pipeline chạy được từ đầu tới cuối, không cần tải dữ liệu ngoài và
không cần cài `mkfs`, `foremost` hay `photorec`.

## Chạy

```bash
pip install -r requirements.txt

python -m aicarve.make_image --out data/images --size-mb 32 --keep-intact
python -m aicarve.train --per-type 200 --filler 80 --blocks-per-file 500
python run_all.py --bgc-budget 3000 --ai-budget 900
python -m aicarve.report
```

Tổng thời gian khoảng 3 phút trên CPU thường. Kết quả nằm ở `data/results.json`,
`data/results.md` và `data/results.png`.

## Các phần

| Tệp | Việc |
| --- | --- |
| `aicarve/fat32.py` | Bộ tạo ảnh đĩa FAT32 tự viết, kiểm soát từng cluster |
| `aicarve/corpus.py` | Sinh corpus JPEG, PDF, ZIP cùng các loại tệp nhiễu |
| `aicarve/layout.py` | Bốn kịch bản bố trí dữ liệu trên đĩa |
| `aicarve/make_image.py` | Dựng ảnh đĩa, xoá metadata, ghi ground truth mức byte |
| `aicarve/features.py` | Trích đặc trưng từ khối 512 byte |
| `aicarve/train.py` | Huấn luyện bộ phân loại khối |
| `aicarve/validators.py` | Validator chặt cho JPEG, PDF, ZIP |
| `aicarve/carver.py` | Ba chiến lược carving đem so với nhau |
| `aicarve/evaluate.py` | Chấm điểm theo ba luật so khớp |
| `aicarve/report.py` | Xuất bảng markdown và biểu đồ |

## Bốn kịch bản bố trí

Cùng một bộ 115 tệp được ghi vào bốn ảnh đĩa khác nhau, trong đó 90 tệp thuộc
ba định dạng mục tiêu.

| Kịch bản | Cách bố trí | Số tệp mục tiêu bị phân mảnh |
| --- | --- | --- |
| `contiguous` | Mỗi tệp nằm liền một khối | 0 / 90 |
| `gap` | Hai mảnh, chen 1–5 cluster lạ ở giữa | 75 / 90 |
| `shuffled` | Hai mảnh, mảnh sau nằm **trước** mảnh đầu trên đĩa | 75 / 90 |
| `both` | 2–4 mảnh, vừa có khoảng trống vừa đảo thứ tự | 72 / 90 |

Sau khi ghi xong, boot sector, cả hai bản FAT và thư mục gốc bị xoá sạch. Vùng
dữ liệu giữ nguyên, đúng tình huống format nhanh hoặc hỏng bảng cấp phát. Mọi
cluster trống được lấp bằng rác cắt từ các tệp khác, đóng vai tàn dư của tệp đã
xoá, nên carver không thể dựa vào vùng trống toàn số không.

Ground truth ghi vị trí byte của từng mảnh và SHA-256 của từng tệp. Có script
kiểm tra lại: ghép theo ground truth phải ra đúng hash, 460/460 tệp đạt.

## Ba chiến lược đem so

**`signature`** — cắt từ header tới footer, không kiểm chứng. Đây là cách
Foremost và Scalpel làm ở mức lõi.

**`bgc`** — thêm fast object validation và bifragment gap carving của Garfinkel
(DFRWS 2007): nếu đoạn liền khối không hợp lệ thì duyệt mọi cách tách làm hai
mảnh với khoảng trống 1–8 cluster.

**`ai`** — hai pha. Pha 1 đi liền khối có kiểm chứng. Pha 2 chỉ chạy cho những
header pha 1 bỏ cuộc, và đó là chỗ mô hình có việc: nó trả lời hai câu hỏi mà
BGC phải dò dẫm duyệt hết, là mảnh đầu kết thúc ở đâu và mảnh sau nằm ở đâu.
Khác biệt về bản chất so với BGC: đích nhảy không bắt buộc nằm sau mảnh đầu,
nên trường hợp đảo thứ tự xử lý được.

## Kết quả đo được

Bộ phân loại khối, kiểm tra trên corpus sinh bằng seed khác hẳn corpus dùng
dựng ảnh đĩa nên không có rò rỉ dữ liệu:

| Lớp | Precision | Recall |
| --- | --- | --- |
| jpg | 1.00 | 0.99 |
| pdf | 0.73 | 0.74 |
| zip | 0.74 | 0.73 |
| khác | 1.00 | 1.00 |

Accuracy tổng 0.866 trên bài bốn lớp cân bằng.

Recall theo luật trùng từng byte:

| Kịch bản | Chữ ký | BGC | AI dẫn đường |
| --- | --- | --- | --- |
| Liền khối | 1.000 | 1.000 | 1.000 |
| Có khoảng trống | 0.167 | **0.211** | 0.156 |
| Đảo thứ tự | 0.167 | 0.044 | 0.100 |
| Cả hai | 0.200 | 0.078 | 0.067 |

Chi phí tìm kiếm, tính bằng số lần gọi validator:

| Kịch bản | BGC | AI dẫn đường |
| --- | --- | --- |
| Có khoảng trống | 2.452 | 9.871 |
| Đảo thứ tự | 48.464 | 9.996 |
| Cả hai | 42.694 | 14.698 |

Ở kịch bản đảo thứ tự, AI cho recall gấp hơn hai lần BGC trong khi gọi
validator ít hơn gần năm lần và chạy nhanh hơn bốn lần (7,0 giây so với 29,5
giây).

## Bốn điều rút ra

**1. Phân mảnh là toàn bộ bài toán.** Khi dữ liệu nằm liền khối, cả ba chiến
lược đều đạt 1.000. Vừa phân mảnh thì tất cả rơi xuống dưới 0.22. Mọi con số
công bố về carving mà không nói rõ dữ liệu có phân mảnh hay không thì không
nói lên điều gì.

**2. Đổi luật so khớp thì đổi thứ hạng.** Ở kịch bản có khoảng trống, BGC thắng
carver chữ ký theo luật trùng từng byte (0.211 so với 0.167) nhưng lại thua
theo luật phủ 90% byte (0.222 so với 0.256). Đây đúng hiện tượng
[Gernot (12/2026)](https://arxiv.org/abs/2612.13225) báo cáo, tái hiện lại trên
dữ liệu của nhóm.

**3. Ghép nhầm hai JPEG vẫn ra một JPEG hợp lệ.** Dữ liệu nén JPEG không có
checksum, nên lấy đầu tệp này ghép với đuôi tệp kia thì trình xem vẫn mở được.
Thử nghiệm riêng: 30/30 bản ghép nhầm qua được validator chỉ kiểm tra cấu trúc.
Phải thêm bước đo vết rách trên ảnh đã giải mã mới loại được 21/30. ZIP thì
ngược lại, CRC32 từng entry chặn sạch 100%. Hệ quả: luật "mở được bằng trình
xem" luôn cho con số đẹp hơn sự thật, và với JPEG thì đẹp hơn rất nhiều.

**4. Precision và khối lượng ghi ra phải báo cùng recall.** Carver chữ ký ở
kịch bản đảo thứ tự ghi ra 0,21 lần kích thước ảnh đĩa với precision 0.167,
trong khi AI ghi 0,10 lần với precision 0.409. Chỉ nhìn recall thì hai bên
ngang nhau.

## Giới hạn, nói thẳng

- **Corpus là tự sinh, không phải govdocs1.** Tệp nhiễu (txt, csv, html, bmp,
  wav) quá dễ phân biệt nên lớp "khác" đạt 1.00, con số này sẽ không giữ được
  trên dữ liệu thật. Muốn đổi thì thay hàm `build_corpus` bằng hàm đọc thư mục,
  giữ nguyên cấu trúc trả về.
- **Mô hình là cây tăng cường trên đặc trưng thủ công, không phải CNN 1D.** Máy
  chạy thử không có PyTorch. FiFTy báo accuracy 77,5% trên 75 loại, bài này
  86,6% trên 4 lớp, hai con số không so trực tiếp được.
- **Carver của nhóm chỉ ghép hai mảnh.** Kịch bản `both` có tệp 3–4 mảnh nên kết
  quả thấp là đúng dự đoán, không phải lỗi cài đặt.
- **Chưa chạy PhotoRec, Foremost, Scalpel thật.** `signature` và `bgc` là bản
  cài lại theo mô tả trong tài liệu, không phải chính các công cụ đó. Muốn so
  với bản thật thì chạy chúng trên cùng ảnh đĩa rồi chấm điểm bằng
  `aicarve/evaluate.py`, vì hàm chấm chỉ cần thư mục kết quả và ground truth.
- **Đơn vị cấp phát 4096 byte được cho sẵn** cho cả ba chiến lược. Công cụ thật
  phải tự ước lượng hoặc dùng đơn vị sector. Cho sẵn như nhau nên so sánh vẫn
  công bằng, nhưng con số tuyệt đối thì lạc quan hơn thực tế.

## Tài liệu tham chiếu

- Garfinkel, *Carving contiguous and fragmented files with fast object
  validation*, DFRWS 2007 — https://dfrws.org/?p=912
- Mittal, Korus, Memon, *FiFTy*, IEEE TIFS 2020 — https://arxiv.org/abs/1908.06148
- *Scalpel3*, 2026 — https://arxiv.org/abs/2608.20363
- Gernot, *The matching rule makes the ranking*, 12/2026 —
  https://arxiv.org/abs/2612.13225
- Govdocs1, Digital Corpora — https://digitalcorpora.org/corpora/file-corpora/
