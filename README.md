# Lab N18 · App thị giác của riêng bạn

> **Đề tài: Ứng dụng segmentation để tối giản biểu diễn dữ liệu huấn luyện mô hình thị giác, kết hợp PPO cho ô tô tự lái.** Giao diện web chỉ dùng để minh họa và kiểm tra kết quả: chạy `start-app.cmd`, mở **http://127.0.0.1:8765**. Xem [REPORT.md](REPORT.md) để đọc phương pháp, số liệu, hạn chế và hướng dẫn cài đặt/chạy lại. Phần dưới giữ nguyên hướng dẫn bài lab gốc.

**K5 · L3 · Track 4 · Day 18.** Làm cá nhân hoặc theo nhóm. Thời lượng trên lớp là 2 giờ.

Tự chuẩn bị một bộ dữ liệu, train hoặc fine-tune mô hình trên bộ đó, rồi làm app dùng mô hình để đếm, cảnh báo hoặc hỗ trợ một quyết định. Xem [checkpoint](CHECKPOINTS.md), [quy định](RULES.md), [cách nộp](SUBMISSION.md) và [rubric](RUBRIC.md).

Bạn chọn chủ đề, công cụ và mục tiêu chất lượng cho app. Rubric chấm cách làm, cách đo và khả năng chạy lại.

![Năm thứ bắt buộc: dataset, model, đo, app, report](assets/journey.svg)

## Bắt đầu

Cài Git và Python 3.10 trở lên. Cài thư viện train và chạy app theo công cụ bạn chọn.

1. Bấm **Fork** trên GitHub và đặt tên theo [mẫu repo bài nộp](SUBMISSION.md#tên-repo).
2. Trong fork, mở **Code** → **HTTPS** và sao chép URL. Thay URL và tên thư mục trong hai lệnh sau bằng thông tin fork của bạn.

   ```sh
   git clone "https://github.com/tai-khoan/ten-fork.git"
   cd "ten-fork"
   ```

3. Mở [`guide/index.html`](guide/index.html) từ thư mục vừa clone bằng trình duyệt. Theo [checkpoint](CHECKPOINTS.md) để làm lần lượt.
4. Trước khi nộp, chạy `python verify.py` từ thư mục chứa `REPORT.md`. Lệnh dùng thư viện chuẩn của Python.

[![Trang đầu của hướng dẫn tương tác](assets/guide-cover.jpg)](guide/index.html)

### Môi trường Python trên Windows

Nếu train hoặc chạy app trên Windows, tạo môi trường ở đường dẫn ngắn ngoài repo. Tên fork dài kết hợp với thư mục cài đặt của PyTorch có thể vượt giới hạn đường dẫn.

```powershell
$LabVenv = Join-Path $env:TEMP "ai20k-day18"
python -m venv $LabVenv
$LabPython = Join-Path $LabVenv "Scripts\python.exe"
& $LabPython --version
```

Dùng `& $LabPython` thay cho `python` trong các lệnh bên dưới và trong guide. Ví dụ, để cài Ultralytics, chạy `& $LabPython -m pip install ultralytics`.

## Năm thứ cần có khi nộp

| # | Cần có | Ý nghĩa |
|---|---|---|
| 1 | **Dataset của bạn** | Bạn tự thu thập hoặc tuyển chọn, rồi gán nhãn: ảnh điện thoại, video, screenshot, ảnh vẽ, ảnh tổng hợp... Được dựa trên dataset công khai nếu bạn thêm phần của mình, và ghi rõ phần nào tự làm, phần nào tải về, nguồn và license. |
| 2 | **Model bạn tự train hoặc fine-tune** trên dataset đó | Framework nào cũng được. Chỉ chạy model pretrained thì chưa đủ. |
| 3 | **Một phép đo trên test** | Giữ test riêng đến khi chốt mô hình. Ghi metric, giá trị và phân tích lỗi theo [mục 4 của báo cáo](REPORT.md#4-đo-trung-thực). |
| 4 | **Một app dùng model, có demo** | Web, mobile, bot chat, CLI, game, Raspberry Pi, extension... Đặt demo trong `docs/demo/` hoặc khai báo ở mục App của báo cáo. |
| 5 | **`REPORT.md`** | Theo khung có sẵn, cộng hướng dẫn để người khác chạy lại được. |

## Mọi thứ khác là tự do

- **Bài toán:** classification, detection, segmentation, keypoint/pose, OCR, tracking, đếm, anomaly detection,
  depth... hoặc ghép vài bài với nhau.
- **Gán nhãn:** bằng tay, auto-label bằng model lớn (open-vocabulary detector, SAM), active learning, nhãn sinh
  từ dữ liệu synthetic...
- **Công cụ:** Ultralytics, torchvision, Hugging Face, timm, Detectron2, MMDetection, Keras, ONNX, Label Studio,
  CVAT, Roboflow... hoặc thứ bạn tự viết.
- **Chạy ở đâu:** Colab, Kaggle, laptop, máy lab.

Không có code mẫu bắt buộc. Trang *Công thức theo công cụ* trong hướng dẫn có điểm bắt đầu ngắn cho Ultralytics,
torchvision, Hugging Face, công cụ không code, và cách dùng model zero-shot để tạo nhãn nháp hoặc làm baseline.

## Vài ý tưởng để khởi động

| Bài toán | Ý tưởng |
|---|---|
| Classification | phân loại rác tái chế · món ăn căng tin → tính tiền · lá cây khoẻ / bệnh · bài viết tay đẹp / xấu |
| Detection | đếm người đi xe máy có / không đội mũ bảo hiểm ở cổng trường · kiểm kê chai trên kệ · tìm chỗ đỗ xe trống · đếm trứng, bánh, linh kiện |
| Segmentation | đo % diện tích lá bị bệnh · vết nứt tường · vùng nước đọng sau mưa · tách nền ảnh sản phẩm |
| Keypoint / pose | đếm squat, hít đất · nhắc ngồi thẳng lưng khi học · kim đồng hồ đo → đọc số · game điều khiển bằng tư thế |
| Ghép nhiều bài | detect biển số rồi OCR · detect rồi tracking để đếm vật đi qua vạch · pose rồi classify động tác |
| Lạ hơn | nhận diện quân cờ → gợi ý nước đi · nhận nốt nhạc trên bản nhạc · đếm khuẩn lạc trên đĩa petri · phát hiện meme trùng |

## Gợi ý thời gian (2 giờ trên lớp)

Xem [lịch và đầu ra từng chặng trong CHECKPOINTS.md](CHECKPOINTS.md). Tự kiểm đầu ra ở cuối mỗi chặng.

## Hai điều quyết định điểm

**1. Đo trên dữ liệu model chưa từng thấy.** Hai frame liền nhau của một video gần như giống hệt. Chia theo *nguồn* (video, buổi chụp, địa điểm). Chọn checkpoint và ngưỡng trên val rồi mới đo test. Nếu báo thêm baseline zero-shot, chốt cả hai cấu hình trên val và đo mỗi cấu hình một lượt trên cùng test.

![Chia ngẫu nhiên theo ảnh dễ rò rỉ; chia theo nguồn tránh được phần lớn](assets/split.svg)

**2. Một con số không đủ: nhìn ảnh sai, và chọn ngưỡng trên val theo cái giá của lỗi.** App an toàn cần recall cao; app
tính tiền cần precision cao. Trên video, đừng để cảnh báo chớp theo từng frame.

- [Thử ngưỡng confidence trên dữ liệu validation minh họa](guide/index.html#measure).
- [Thử bật cảnh báo sau N frame liền nhau](guide/index.html#logic).

## Vài luật nhỏ

- **Riêng tư.** Chụp người khác thì phải được họ đồng ý. Không đưa lên repo khuôn mặt hay biển số nhận diện được của
  người lạ: làm mờ, hoặc chọn chủ đề khác. Dữ liệu tải về phải ghi nguồn và license.
- **Trung thực khi đo.** Dùng val để chọn cấu hình. Giữ test riêng đến khi chốt mô hình. Frame của cùng một video nằm trong cùng một split. Số trong report phải có log hoặc tái tạo được khi chạy lại.
- **Trợ lý AI** được dùng để code. Bạn phải giải thích được mọi phần trong repo của mình.

## Nộp bài

Nộp URL repo GitHub public vào mục Day 18 của Track 4 trên LMS trước **23:59 ngày làm lab, giờ Việt Nam**. Dùng [hướng dẫn nộp bài](SUBMISSION.md) để đặt tên repo, chuẩn bị các file và chạy `python verify.py` trước khi nộp.

## Cách chấm

![Rubric: 100 điểm + 10 bonus, trần 50 nếu đo sai](assets/rubric.svg)

Chi tiết: [`RUBRIC.md`](RUBRIC.md). Tự chấm trước khi nộp: trang *Tự chấm theo rubric* trong hướng dẫn.

## Góp ý bài lab (30 giây)

[Mở form góp ý bài lab](https://docs.google.com/forms/d/e/1FAIpQLSd8Mh7YkGEn-hnaePgbli4KqJ8-rkzCrFOIjr3YyCcrDs1UHA/viewform) và chọn **Track 4**, **L3 · Day18**.
