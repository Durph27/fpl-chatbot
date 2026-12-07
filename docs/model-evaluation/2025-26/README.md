# Đánh giá FPL mùa 2025/26

Bản lưu gồm 29.747 dòng cầu thủ × trận, 380 trận và 38 Gameweek. M5 của lần chấm đạt MAE 0,9943 và RMSE 1,9112. Model sự kiện giữ cấu hình đã chấm ban đầu, trong đó nhánh DefCon sử dụng một phần dữ liệu mùa 2025/26.

| Tệp | Nội dung |
|---|---|
| `matches.csv.gz` | Dữ liệu trận và nhãn gốc từ kho MySQL, có cả lượt 0 phút. |
| `model-inputs.csv.gz` | Biến đầu vào theo deadline, đầu ra các mô hình phụ, nhãn và ngữ cảnh dự báo. |
| `predictions.csv.gz` | Điểm thành phần M2, dự báo M2/M3/M4/M5, xác suất 5/8/10 điểm, điểm thực tế và sai số M5. |
| `metrics.json` | Chỉ số tính lại, gồm MAE và RMSE theo vị trí và Gameweek. |
| `official-comparison.json`, `official-predictions.csv.gz` | Bản tổng hợp đối chiếu với FPL và dự báo từng cầu thủ từ CSV lịch sử. `ep_next_shifted` chuyển xP sau vòng trước sang vòng đích. Cờ `comparable` xác định 7.452 dòng có thể dùng để so sánh ở 10 vòng. |
| `deadline-snapshots.csv.gz` | Kết quả trích xuất bảng snapshot MySQL cho 2025/26. Bảng chưa có dòng mùa này tại lúc lưu. Nguồn cutoff dùng cho mỗi dòng nằm trong `model-inputs.csv.gz`. |
| `player-events.json.gz`, `xpts-ensemble.json.gz` | Hai model đã dùng để dự báo, giữ nguyên JSON và nén gzip. |
| `manifest.json` | Phiên bản mã, thư viện, số dòng và SHA-256 của dữ liệu và model. |

Hai báo cáo HTML trong thư mục mở được trực tiếp bằng trình duyệt. Bản production train sau mốc này sử dụng mùa 2025/26 như dữ liệu huấn luyện.

Có thể tính lại từ CSV bằng Python và pandas mà không cần kết nối MySQL.

```python
import pandas as pd

rows = pd.read_csv("docs/model-evaluation/2025-26/predictions.csv.gz")
error = rows["xpts_ensemble"] - rows["total_points"]
assert len(rows) == 29_747 and rows["gw"].nunique() == 38
assert not rows.duplicated(["season", "element", "fixture"]).any()
print(f"MAE {error.abs().mean():.4f}  RMSE {error.pow(2).mean() ** 0.5:.4f}")
```
