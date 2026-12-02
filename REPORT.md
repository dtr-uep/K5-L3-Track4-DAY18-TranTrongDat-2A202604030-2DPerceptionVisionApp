# Ứng dụng segmentation để tối giản biểu diễn dữ liệu huấn luyện mô hình thị giác, kết hợp PPO cho ô tô tự lái

## 1. Ý tưởng

Đề tài áp dụng segmentation để chuyển ảnh đường phố nhiều chi tiết thành biểu diễn semantic và silhouette đơn giản, huấn luyện mô hình thị giác trên biểu diễn đó, rồi kết hợp kết quả nhận dạng với PPO để điều khiển ô tô tự lái trong mô phỏng. Phạm vi thực nghiệm gồm hai kịch bản: đô thị đông người, có đèn giao thông và tốc độ thấp; cao tốc ít xe hơn và tốc độ cao hơn.

Quy trình gồm tiền xử lý ảnh bằng mô hình segmentation đã huấn luyện sẵn, ước lượng khoảng cách, độ rộng hình học và dựng lại cảnh MuJoCo, nhận dạng đối tượng từ camera semantic bằng CNN nhỏ, sau đó đưa đặc trưng đối tượng và trạng thái xe vào chính sách PPO. Giao diện web là công cụ xem lại lượt chạy, nhập ảnh kiểm tra và trình bày số liệu của quy trình này.

Trong đề tài, tối giản dữ liệu là tối giản **biểu diễn đầu vào**: loại bớt màu sắc, kết cấu và chi tiết nền khỏi đầu vào CNN, giữ silhouette 32 × 32 và đặc trưng hộp. Chưa có đối chứng với mô hình huấn luyện trực tiếp trên ảnh RGB để kết luận giảm bao nhiêu ảnh huấn luyện, thời gian hoặc chi phí tính toán của toàn bộ quy trình, kể cả bước segmentation.

Mục tiêu ban đầu là F1 nhận dạng trên tập test mô phỏng đạt ít nhất 0,75 tại IoU 0,50, sai số vị trí XY trung bình dưới 2 m trên các đối tượng được ghép đúng, hoàn thành an toàn ít nhất 80% ở mỗi kịch bản. Hai mục tiêu thị giác đã đạt trong phạm vi phép đo hiện tại. PPO v2 đạt 4/4 lượt cao tốc và 1/4 lượt đô thị, nên mục tiêu điều khiển chưa đạt đồng đều.

## 2. Dữ liệu

Dữ liệu do dự án tự sinh từ các cảnh MuJoCo trong `src/simulation.py`, gồm đường, vạch làn, nhà, xe và người đi bộ có khớp. Có 448 ảnh semantic 320 × 192 từ 56 lượt mô phỏng. Ảnh semantic dùng màu quy ước cho từng loại vật thể. ShapeNet không được huấn luyện bằng bộ ảnh thật tải sẵn.

| Tập dữ liệu | Số ảnh | Mã khởi tạo cảnh |
|---|---:|---|
| Huấn luyện | 320 | 1000–1039 |
| Chọn mô hình và ngưỡng | 64 | 2000–2007 |
| Kiểm tra cuối | 64 | 3000–3007 |

Mỗi lượt sinh tám khung hình và chỉ thuộc một tập. Chia theo lượt trước khi sinh ảnh giúp tránh đưa các khung hình gần nhau của cùng cảnh sang các tập khác nhau. Các khung hình trong một lượt vẫn có tương quan; 64 ảnh test không tương đương 64 cảnh độc lập.

Nhãn được tạo từ phần hình học nhìn thấy của từng đối tượng, đối tượng có dưới tám điểm ảnh nhìn thấy không được đưa vào nhãn chuẩn. Mỗi PNG có một JSON ghi lớp, hộp `[trái, trên, phải, dưới]`, mã đối tượng và vị trí trong mô phỏng. Biên phải và dưới không bao gồm điểm ảnh tại biên. Ba lớp trong mã nguồn là `car` - xe, `person` - người, `traffic_light` - đèn giao thông. Hộp không được vẽ vào ảnh huấn luyện.

Bài nộp có đủ 448 ảnh, 448 JSON nhãn, [danh sách chia tập](data/generated/manifest.json) và [mô tả dữ liệu](docs/data-card.json). Hình học, ảnh và nhãn mô phỏng là phần dự án tự xây dựng. Ảnh thật tải lên nằm trong `data/uploads/`, được loại khỏi Git và không tự bổ sung vào huấn luyện. Người dùng phải có quyền sử dụng ảnh trước khi chia sẻ.

## 3. Mô hình và huấn luyện (Model)

### Mô hình thị giác

ShapeNet là CNN nhỏ do dự án xây dựng và **huấn luyện từ đầu**. Mỗi đối tượng ứng viên được biểu diễn bằng một silhouette nhị phân 32 × 32 giữ tỷ lệ hình dạng, cùng bốn đặc trưng hộp đã chuẩn hóa: chiều rộng, chiều cao, tâm x và tâm y. Màu semantic dùng để tách vùng liên thông rồi được loại bỏ trước khi hình dạng đi vào CNN.

Mạng gồm hai lớp tích chập 8 và 16 kênh, các bước gộp đặc trưng, một lớp ẩn 48 phần tử và ba đầu ra phân loại. Hộp ứng viên do phép tách vùng tính ra; CNN học phân loại và trả xác suất lớp. Vị trí ba chiều được ước lượng bằng hình học camera ở bước riêng.

Huấn luyện dùng Adam, tốc độ học 0,002, entropy chéo có trọng số lớp, mã ngẫu nhiên 42, kích thước lô 128 và 24 vòng. Có 1372 mẫu đối tượng huấn luyện và 263 mẫu chọn mô hình. Chọn trọng số có mất mát thấp nhất trên tập chọn mô hình; chọn ngưỡng theo F1 trong các mức 0,35; 0,50; 0,65; 0,80. Thực hiện trên CPU mất 7.52 giây, kể cả thử ngưỡng.

Trọng số: `models/shape_detector.pt`. [Cấu hình và SHA256](models/vision_config.json), [nhật ký huấn luyện](docs/train-log.csv), [kết quả chọn mô hình](docs/vision-validation.json).

### Tiền xử lý ảnh thật

Mask2Former Swin-Tiny đã huấn luyện sẵn trên Cityscapes được giữ nguyên trọng số để phân đoạn ảnh thật. Dự án không huấn luyện lại thành phần này. Luồng hiện tại:

```text
Ảnh thật → Mask2Former phân đoạn → ước lượng hình học cảnh
         → dựng MuJoCo → kết xuất camera semantic
         → ShapeNet nhận dạng → PPO đưa ra điều khiển
```

ShapeNet nhận ảnh semantic sau tái tạo cảnh, cùng loại biểu diễn đã dùng khi huấn luyện. Ảnh gốc được hiển thị riêng để tham chiếu.

### Tác tử PPO v2 trong quy trình điều khiển

Chính sách có hai lớp ẩn, mỗi lớp 64 phần tử. Hai hành động liên tục là tăng tốc/phanh và đánh lái. Đầu vào có 45 phần tử: trạng thái xe, đèn, kịch bản; tối đa sáu đối tượng nhận dạng được chuyển sang đặc trưng hình học; hai lệnh điều khiển trước đó; góc lái thực tế và khoảng cách đến vạch dừng. Tốc độ, sai lệch làn, hướng xe, trạng thái đèn và vạch dừng là thông tin được cung cấp, vì vậy tác tử kết hợp thị giác với trạng thái mô phỏng/bản đồ.

Ngân sách 16,384 bước, mã ngẫu nhiên 73, mỗi đợt thu thập 512 bước, kích thước lô 128, tám vòng tối ưu, tốc độ học 0,0003, hệ số chiết khấu 0,99, hệ số entropy 0,001 và giới hạn KL mục tiêu 0,025. Log độ lệch chuẩn thăm dò ban đầu là −1,8 để giảm nhiễu điều khiển. Huấn luyện và chọn trọng số mất 849.3 giây trên CPU.

Mỗi 4.096 bước, đánh giá trên mã cảnh 150000 và 150001 cho cả hai kịch bản. Mã cảnh huấn luyện bắt đầu từ 110000. Chọn trọng số tại bước **12,288** theo tập chọn mô hình, sau đó kiểm tra một lần trên các cảnh mới 220000–220003. Mô hình khởi tạo chưa huấn luyện chỉ làm mốc quan sát, không được chọn làm kết quả cuối.

Trọng số chính: `models/ppo_progress_v2.zip`; [phiên bản đang dùng](models/active_policy.json). Các tệp [huấn luyện](docs/experiments/ppo_progress_v2/training.json), [chọn mô hình](docs/experiments/ppo_progress_v2/validation.json), [trọng số được chọn](docs/experiments/ppo_progress_v2/selected.json) và [cấu hình](docs/experiments/ppo_progress_v2/config.json) được giữ đầy đủ. PPO ban đầu đã huấn luyện 4.096 bước, được lưu ở `models/ppo_driving.zip` để so sánh.

## 4. Đo trung thực

### Nhận dạng trên dữ liệu mô phỏng

Kết quả test: F1 = 0.765517

| Phép đo | Giá trị |
|---|---:|
| Số ảnh / đối tượng test | 64 / 312 |
| Độ chính xác phát hiện — Precision tại IoU 0,50 | 0.828358 |
| Độ bao phủ — Recall tại IoU 0,50 | 0.711538 |
| F1 tại IoU 0,50 | 0.765517 |
| IoU trung bình của các cặp ghép đúng | 0.918017 |
| mAP50 bị giới hạn bởi ngưỡng đang dùng | 0.684305 |
| Sai số XY trung bình (m) | 1.651160 |
| Đối tượng dùng để đo sai số vị trí | 213 |
| Thời gian nhận dạng trung vị / phân vị 95 (ms) | 10.792 / 28.352 |
| Đúng / nhận nhầm / bỏ sót đối tượng | 222 / 46 / 90 |

Ngưỡng độ tin cậy là 0.5, đã chọn trên tập chọn mô hình. AP dùng 101 mức Recall nhưng chỉ xét dự đoán còn lại sau ngưỡng này; mAP50 trên không phải mAP50–95 theo chuẩn COCO. Sai số vị trí là trung bình khoảng cách Euclid XY, chỉ tính trên xe/người được ghép đúng và có hình học hợp lệ. Thời gian gồm tách vùng và ShapeNet, không gồm Mask2Former; khi đo, máy còn thực hiện công việc khác.

Bằng chứng: [số liệu test đầy đủ](docs/test-metrics.json) và [bản văn bản](docs/test-metrics.txt). Mô hình thị giác không được huấn luyện lại sau khi xem lỗi test.

### Ba lỗi thực tế

1. `test/3000_0.png`: một mảnh silhouette nhỏ bị nhận thành đèn giao thông với độ tin cậy khoảng 0,81. Năm đối tượng chuẩn đều được ghép đúng nhưng xuất hiện thêm một phát hiện nhầm. Một mảnh không đủ diện tích để nằm trong nhãn chuẩn vẫn có thể trở thành vùng ứng viên.

![Phát hiện thêm đèn: bên trái là nhãn chuẩn, bên phải là dự đoán](docs/errors/error-1.png)

2. `test/3000_1.png`: bỏ sót hai đối tượng. Silhouette nhỏ hoặc bị che khuất khiến bước tách vùng không cung cấp đủ đối tượng độc lập; tọa độ chuẩn và dự đoán được lưu trong kết quả để đối chiếu.

![Bỏ sót đối tượng: bên trái là nhãn chuẩn, bên phải là dự đoán](docs/errors/error-2.png)

3. `test/3000_5.png`: hai người gần nhau bị gộp thành một vùng ứng viên, dẫn đến bỏ sót một người dù dự đoán còn lại có độ tin cậy cao. Bộ phân loại lớp không thể tự sửa việc gộp đối tượng ở bước tạo vùng.

![Gộp người đi bộ: bên trái là nhãn chuẩn, bên phải là dự đoán](docs/errors/error-6.png)

Ma trận nhầm lẫn và thống kê từng lớp nằm trong tệp kết quả. Sáu ảnh lỗi được lưu để minh họa; số liệu tổng hợp bao gồm toàn bộ test. Ước lượng vị trí còn nhạy với chân hộp bị che khuất, độ phân giải và việc dùng mặt trước xe nhìn thấy thay cho tâm xe.

### Kết quả điều khiển chính: PPO v2

Mỗi bộ điều khiển chạy bốn cảnh đô thị và bốn cảnh cao tốc với cùng mã cảnh test. Hoàn thành an toàn yêu cầu đi ít nhất 65 m ở đô thị hoặc 160 m ở cao tốc, không va chạm và không vượt đèn đỏ, trong 240 bước, tương đương 36 giây. Cả ba bộ điều khiển dùng cùng giới hạn tăng tốc và cơ cấu lái trong so sánh mới.

| Bộ điều khiển | Kịch bản | Hoàn thành an toàn | Va chạm | Ra khỏi đường | Vượt đèn đỏ | Quãng đường TB (m) | Tốc độ TB (m/s) |
|---|---|---:|---:|---:|---:|---:|---:|
| Bộ điều khiển theo quy tắc | Đô thị | 4/4 (100%) | 0% | 0% | 0 | 65.25 | 2.69 |
| Bộ điều khiển theo quy tắc | Cao tốc | 4/4 (100%) | 0% | 0% | 0 | 160.99 | 13.33 |
| PPO ban đầu | Đô thị | 0/4 (0%) | 0% | 100% | 0 | 5.34 | 3.47 |
| PPO ban đầu | Cao tốc | 0/4 (0%) | 0% | 100% | 0 | 23.46 | 11.39 |
| PPO v2 | Đô thị | 1/4 (25%) | 0% | 75% | 0 | 26.66 | 3.83 |
| PPO v2 | Cao tốc | 4/4 (100%) | 0% | 0% | 0 | 160.72 | 12.35 |

### Độ ổn định và hành vi đứng yên

| Bộ điều khiển | Kịch bản | Sai lệch làn RMS (m) | Góc lái RMS (độ) | Tốc độ đổi góc lái RMS (độ/s) | Đứng yên không cần thiết |
|---|---|---:|---:|---:|---:|
| Bộ điều khiển theo quy tắc | Đô thị | 0.000 | 0.000 | 0.000 | 25.2% |
| Bộ điều khiển theo quy tắc | Cao tốc | 0.000 | 0.000 | 0.000 | 0.0% |
| PPO ban đầu | Đô thị | 0.461 | 9.287 | 13.849 | 0.0% |
| PPO ban đầu | Cao tốc | 0.530 | 0.540 | 0.882 | 0.0% |
| PPO v2 | Đô thị | 0.411 | 1.717 | 8.996 | 0.0% |
| PPO v2 | Cao tốc | 0.375 | 0.070 | 0.289 | 0.0% |

RMS được tính cho từng lượt rồi lấy trung bình. Đứng yên không cần thiết là tốc độ dưới 0,5 m/s khi tốc độ mục tiêu trong hàm thưởng lớn hơn 1 m/s. Tốc độ đổi góc lái phải được xem cùng sai lệch làn và hoàn thành: một góc lái sai được giữ nguyên vẫn có thể làm xe ra khỏi đường.

PPO v2 hoàn thành 4/4 lượt cao tốc và 1/4 lượt đô thị; ba lượt đô thị còn lại ra khỏi đường. Bộ quy tắc hoàn thành 4/4 ở cả hai kịch bản. Kết quả cho thấy cải thiện so với PPO ban đầu trên các cảnh đang đo, nhưng mẫu bốn cảnh mỗi kịch bản còn nhỏ và đô thị chưa đạt mục tiêu.

Bằng chứng: [kết quả từng lượt](docs/experiments/ppo_progress_v2/test.json), [bảng CSV](docs/experiments/ppo_progress_v2/test.csv). Kết quả gốc của PPO ban đầu với thời hạn 15 giây/cơ cấu cũ vẫn ở `docs/driving-metrics.json`. Bảng chính bên trên đánh giá lại cả ba chính sách trong cùng môi trường mới. Không dùng test cuối để chọn lại trọng số.

## 5. Triển khai quy trình và minh họa (App theo mẫu lab)

Phần triển khai nối kết quả nhận dạng với điều khiển tăng tốc/phanh và góc lái, đồng thời ghi lại hành vi của xe để đánh giá. Một giao diện minh họa cục bộ được dựng bằng FastAPI; mã trong `src/app.py` và `web/`. Giao diện cho phép chọn kịch bản/giai đoạn, xem camera trên xe và camera từ trên xuống, hộp, lớp, độ tin cậy, tốc độ, hành động, điểm thưởng và kết quả lượt. Có 559 lượt ghi hình, gồm 354 lượt thuộc v2. Mỗi video có JSON đi kèm; lượt v2 còn lưu nhật ký từng bước, góc lái thực tế và thành phần thưởng. Video lấy mẫu mỗi hai bước, tương đương 0,30 giây.

Demo: docs/demo/overview.png

Video ở `docs/demo/`; các lượt kiểm tra chính sách mới ở `docs/demo/v2_test_ppo_v2/`. Ảnh tổng quan là ảnh mô phỏng minh họa. Kết luận về v2 dựa trên số liệu và video v2 được dẫn ở mục 4.

Trang nhập ảnh dùng `image_to_scene(...)` và `scene_to_mujoco(...)` trong `src/reconstruction.py`. Người dùng cung cấp chiều cao/độ nghiêng/góc nhìn camera, chiều rộng đường, tốc độ và trạng thái đèn. Ảnh được cắt giữa về 320 × 192. Sau phân đoạn, đối tượng được đặt vào MuJoCo; ShapeNet chỉ chạy trên ảnh semantic kết xuất từ cảnh đó. Hộp nhận dạng và quyết định PPO đều dựa trên ảnh sau tái tạo. Giao diện hiển thị riêng ảnh gốc, phân đoạn gốc, camera semantic, kết quả nhận dạng và hai góc nhìn mô phỏng.

Cảnh nhập từ ảnh dùng mặt phẳng cắt gần camera 0,1 m để giữ vật thể gần xe; thiết lập của các cảnh huấn luyện/đánh giá mô phỏng gốc giữ nguyên. Phiên Image lab đang giữ dùng ảnh đường phố `536233dd9f52dfd7bce6215c9bcdb296.jpg` do chủ bài cung cấp, tạo 4 đối tượng có hình học hợp lệ và 5 phát hiện từ mô hình thị giác sau tái tạo. [Ảnh gốc](docs/demo/image-lab/original.jpg), [ảnh nhận dạng](docs/demo/image-lab/detections.png) và [kết quả JSON](docs/demo/image-lab/result.json) được đưa kèm bài nộp. Các ảnh mẫu và phiên cũ đã được loại khỏi thư mục upload. Đây là kiểm tra chức năng, chưa phải phép đo độ chính xác trên bộ ảnh thật có nhãn; các phát hiện có thể bị nhầm lớp hoặc bỏ sót.

Quy trình dùng `models/active_policy.json` để chọn PPO v2. Với ảnh đơn, điều khiển trước đó giả định bằng không; kết quả là một hành động cho trạng thái nhập, có áp dụng giới hạn cơ cấu v2. Nếu thiếu trọng số PPO, giao diện ghi rõ việc dùng bộ quy tắc thay thế. Ảnh tải lên không tự trở thành dữ liệu huấn luyện.

## 6. Thử nghiệm thêm (tùy chọn)

Thí nghiệm thị giác thử bốn ngưỡng trên cùng tập chọn mô hình; ứng viên và F1 ở `models/vision_config.json`. Trọng số được chọn theo mất mát trên tập chọn mô hình, chốt ngưỡng rồi mới đo test.

PPO v2 tăng thưởng theo quãng đường/tốc độ hữu ích, phạt đứng yên không cần thiết, lệch làn/hướng, góc lái và biến thiên điều khiển. Ra khỏi đường trừ 60, va chạm trừ 100, vượt đèn đỏ trừ 80 và hoàn thành cộng 50. Thông tin chuẩn mô phỏng dùng để tính thưởng, giảm tốc độ mục tiêu khi gặp chướng ngại/đèn đỏ và đánh giá. Tác tử nhận đặc trưng thị giác cùng trạng thái xe/đèn/bản đồ đã nêu.

Góc lái có giới hạn thay đổi 0,6 rad/s và giới hạn theo tốc độ để gia tốc ngang thiết kế không vượt 3 m/s². Lệnh tăng tốc thay đổi tối đa 0,3 mỗi bước. Không có bộ giữ làn bên ngoài ghi đè hướng lái PPO. Hàm thưởng, thăm dò, đầu vào, cơ cấu và thời hạn lượt đều đổi cùng nhau nên chưa thể tách riêng cải thiện do hàm thưởng. Mask2Former là thành phần tiền xử lý, chưa có phép đo độc lập trong bài nộp.

## 7. Hạn chế và bước tiếp

- PPO v2 còn yếu ở đô thị: hoàn thành 1/4 lượt kiểm tra, ba lượt còn lại ra khỏi đường. Kết quả cao tốc 4/4 mới dựa trên bốn cảnh, chưa đủ để khẳng định tính ổn định rộng rãi.
- Chưa có bộ kiểm tra định lượng trên ảnh thật; số liệu thị giác trong báo cáo chỉ áp dụng cho dữ liệu mô phỏng.
- Ước lượng vị trí dùng mặt đường phẳng, thông số camera và giả định vỏ đèn cao 0,65 m; chưa đo hoặc học độ sâu theo mét.
- Trạng thái đèn, tốc độ, sai lệch làn, hướng xe và vạch dừng được cung cấp. Đường, làn và nhà trong cảnh nhập từ ảnh dùng hình học mẫu.
- Xe dùng động học xe đạp và kiểm tra va chạm bằng hình bao. MuJoCo dựng hình và cập nhật khớp người đi bộ; chưa mô phỏng đầy đủ lốp và động lực học tiếp xúc.
- Cần chọn demo ngắn, thử chạy từ checkout sạch, hoàn tất commit/push, kiểm tra repo public và nộp URL lên LMS. Nếu làm nhóm cần điền TEAM.md.
- Trọng số Mask2Former tải riêng; cần giữ nguồn trích dẫn và tuân thủ điều khoản của mô hình, dữ liệu và ảnh dùng để minh họa.

Nếu có thêm thời gian, ưu tiên dữ liệu đô thị và vật thể nhỏ/bị che khuất, giữ mã từng cá thể thay cho chỉ tách vùng theo màu, hiệu chỉnh camera và đánh giá độ sâu. Sau đó bổ sung ước lượng vận tốc đối tượng, lịch đèn đa dạng và huấn luyện PPO lâu hơn trên tập chọn mô hình riêng. Phát triển tiếp cần một tập test mới chưa dùng để chỉnh mô hình.

## 8. Cách chạy lại

### Cài đặt và mở giao diện minh họa

Dùng Python 3.11 và `uv`. Các lệnh sau chạy ở gốc repo trên Windows. `requirements.lock.txt` ghi phiên bản thư viện đã kiểm tra. Trên máy hiện tại `.venv` đã có sẵn, có thể chạy trực tiếp `start-app.cmd`.

```powershell
uv venv .venv --python 3.11
uv pip install --python .venv/Scripts/python.exe torch --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m src.pipeline download-segmenter
.venv/Scripts/python.exe -m uvicorn src.app:app --host 127.0.0.1 --port 8765
```

Mở **http://127.0.0.1:8765**. Trọng số nhỏ, dữ liệu gốc, nhật ký và video có trong bài nộp nên không cần huấn luyện lại để xem demo. Mask2Former tải riêng vào `.cache/huggingface/hub/`; cần bộ nhớ đệm này cho chức năng nhập ảnh khi không có mạng. Dự án không dùng khóa API hoặc dịch vụ suy luận đám mây.

### Tái lập bản thí nghiệm đã công bố

Giữ nguyên thư mục hiện tại để bảo toàn bằng chứng. Tạo thư mục thí nghiệm rỗng, sao chép dữ liệu gốc đã nộp và dùng đường dẫn tuyệt đối đến Python của môi trường hiện tại. Các lệnh tạo lại cả PPO ban đầu và v2; huấn luyện/ghi video sẽ mất thời gian.

```powershell
$LabPython = (Resolve-Path .venv/Scripts/python.exe).Path
& $LabPython -m src.experiment tai_lap_ban_cong_bo
New-Item -ItemType Directory -Force experiments/tai_lap_ban_cong_bo/data | Out-Null
Copy-Item -LiteralPath data/generated -Destination experiments/tai_lap_ban_cong_bo/data -Recurse
Copy-Item -LiteralPath docs/data-card.json -Destination experiments/tai_lap_ban_cong_bo/docs
Push-Location experiments/tai_lap_ban_cong_bo
& $LabPython -m src.pipeline train-vision --epochs 24
& $LabPython -m src.pipeline train-rl --timesteps 4096
& $LabPython -m src.retrain train --steps 16384
& $LabPython -m src.pipeline evaluate-test
& $LabPython -m src.pipeline evaluate-driving --episodes 4
& $LabPython -m src.retrain test
& $LabPython -m src.retrain activate
Pop-Location
```

Đây là tái lập bản đã công bố, không tạo ra phép đo test mới độc lập. Nếu điều chỉnh mô hình, cần một thí nghiệm khác và tập test mới chưa xem. Lệnh sinh dữ liệu là `python -m src.pipeline generate --episodes 40 --frames 8`, dùng trong thí nghiệm riêng. Dùng bộ ảnh gốc đã nộp để tránh thay đổi điểm ảnh nền do chỉnh sửa kết xuất sau này. Các lệnh huấn luyện/đo chặn ghi đè kết quả cuối đã tồn tại.

### Kiểm tra bài nộp

```powershell
.venv/Scripts/python.exe -m pytest -q -o cache_dir=.cache/pytest
node --check web/app.js
.venv/Scripts/python.exe -X utf8 verify.py
```

`verify.py` kiểm tra định dạng báo cáo/tệp nộp, không thay thế đánh giá chất lượng mô hình. Ảnh thật trong `data/uploads/`, bộ nhớ đệm, môi trường Python và thí nghiệm tạm bị loại khỏi Git. Kết quả test, log huấn luyện, ảnh lỗi và video được lưu tại các đường dẫn đã dẫn trong báo cáo.

Nguồn tham khảo: [trọng số Mask2Former](https://huggingface.co/facebook/mask2former-swin-tiny-cityscapes-panoptic), [mã nguồn Mask2Former](https://github.com/facebookresearch/Mask2Former), [Cityscapes và điều khoản dữ liệu](https://www.cityscapes-dataset.com/), [tài liệu MuJoCo](https://mujoco.readthedocs.io/en/stable/python.html), [tài liệu PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html). Trợ lý AI hỗ trợ lập trình, sinh nhãn từ mô phỏng và soạn báo cáo. Người nộp cần hiểu và giải thích được các phần của bài làm.
