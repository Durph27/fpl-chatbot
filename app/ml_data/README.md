# Dữ liệu dự đoán điểm FPL

MySQL lưu dữ liệu theo mùa. `match_stats` có một dòng cho mỗi `(season, element, fixture)` đã có kết quả. Vòng kép giữ hai trận riêng. Những dòng cầu thủ có 0 phút và nhãn điểm âm được giữ nguyên. Lịch sử đối chiếu danh tính nằm ở `players_master` và `player_seasons`. Dự báo trước vòng nằm ở `deadline_snapshots`, còn `predictions` dành cho kết quả của mô hình sau này.

## Đồng bộ và kiểm tra dữ liệu

Kho lịch sử đã được nhập vào MySQL. Khi cài trên máy mới, khôi phục bản sao lưu MySQL có các bảng lịch sử rồi cấu hình `DB_URL`. Chạy các lệnh sau từ thư mục gốc của repo.

```powershell
.\venv\Scripts\python.exe -m app.ml_data.sync_current
.\venv\Scripts\python.exe -m app.ml_data.deadline_snapshots backfill
.\venv\Scripts\python.exe -m app.ml_data.quality
```

`python -m app.sync` đồng bộ lịch và lịch sử trận của mùa hiện tại, cập nhật kho ML, rồi ghi dự báo cho 5 Gameweek. Mỗi lần sync đọc lại lịch sử từ API FPL để lấy cả điểm đính chính. Lượt đọc có thể mất vài phút. Thêm `--history` để làm mới bản tổng kết cầu thủ qua các mùa. `sync_current` sao chép lịch sử đã có trong MySQL theo khóa cầu thủ–trận–mùa.

Model production được train từ toàn bộ trận hợp lệ đã hoàn tất từ 2020/21, gồm cả mùa 2025/26. Sync dùng SHA-256 của dữ liệu huấn luyện để quyết định khi nào cần fit lại. Nếu dấu vân tay trùng, sync dùng lại version hiện tại để cập nhật dự báo theo lịch và trạng thái cầu thủ mới nhất. Khi fit thành công, hai mô hình sự kiện và ensemble được lưu cùng nhau trong `data/ml-models/production.json`. Nếu làm mới model thất bại, sync thử xuất dự báo từ bản có sẵn và trả mã lỗi để lần chạy sau có thể thử lại.

Bản đánh giá 2025/26 trước khi train production nằm trong [docs/model-evaluation/2025-26](../../docs/model-evaluation/2025-26/README.md). Có thể fit production từ dữ liệu đã đồng bộ bằng `python -m app.ml.production`. Các lệnh đánh giá lịch sử bên dưới dùng bộ chia mùa cố định để tái lập các thí nghiệm cũ.

Các mùa 2016–17 đến 2019–20 thiếu vị trí. Tên đội của bốn mùa này được xác minh bằng cách ghép ngày đá và tỉ số rồi kiểm tra lại toàn bộ 1.520 trận. Từ mùa 2020–21, tên đối thủ được suy ra từ hai phía của mỗi trận trong CSV. [Kết quả Premier League trên Football-Data](https://www.football-data.co.uk/englandm.php)

Cầu thủ có mã FPL khi tên, mùa, tổng điểm và tổng phút khớp `player_history_past`. Khi thiếu mã xác nhận, khóa dựa trên tên chuẩn hóa. Tên trùng có bằng chứng mơ hồ dùng khóa theo mùa và ID để tránh ghép nhầm. Chỉ dùng khóa `code:` khi phân tích cầu thủ qua nhiều mùa mà cần danh tính đã xác nhận.

## Đọc dữ liệu cho bước tạo feature

```python
from app.ml_data.dataset import load_splits

splits = load_splits()
train, validation, test = (splits[key] for key in ("train", "validation", "test"))
```

Mặc định train từ 2020–21 đến 2023–24, validation dùng 2024–25, test cố định ở 2025–26 và `live` gồm các mùa sau test. Kho lịch sử đánh dấu các dòng Assistant Manager bằng `is_manager = TRUE`. Hàm đọc cho ML chỉ trả về cầu thủ. `total_points` là nhãn cấp trận. `value` dùng đơn vị 0,1 triệu bảng.

`load_defcon_splits()` dùng nhãn DefCon của GW1–30 mùa 2025–26 để train, GW31–38 để validation và mùa 2026–27 để test. Ba cột snapshot là ngữ cảnh cho `adjust_xpts_for_availability()`, gọi một lần trên dự báo cuối cùng của đúng cầu thủ và GW.

Cột `xP` của CSV không được nhập vào kho ML. Khi dự đoán trước deadline GW, chỉ tạo feature từ kết quả có sẵn trước deadline đó, kể cả với trận thứ hai trong vòng kép. Các cột số phút, bonus, BPS, tỉ số, xG và điểm là thống kê của chính trận trên dòng đó.

## Huấn luyện mô hình ra sân

Chạy từ thư mục gốc của repo với môi trường Python đã cấu hình `DB_URL`.

```powershell
.\venv\Scripts\python.exe -m pip install -r app/ml/requirements.txt
.\venv\Scripts\python.exe -m app.ml.train_minutes train
.\venv\Scripts\python.exe -m app.ml.train_minutes evaluate-test
```

Lệnh `train` so sánh các phương án trên validation 2024–25 và ghi mô hình vào `data/ml-models/minutes.json`. Có thể dùng `--model` để lưu phiên bản ở đường dẫn khác. Chạy `evaluate-test` sau khi đã cố định lựa chọn. Lệnh đọc mô hình đã lưu, đánh giá trên 2025–26 và in chỉ số dưới dạng JSON.

```python
from app.ml.minutes_model import MinutesModel

probabilities = MinutesModel.load().predict(feature_rows)
```

`feature_rows` có khóa `(season, element, fixture)` và các cột `BASE_FEATURE_COLUMNS` đã tính trước deadline. Kết quả giữ khóa, thứ tự dòng và hai cột `p_play` và `p_60`. Có thể tính điểm ra sân kỳ vọng theo trận bằng `p_play + p_60`. Quy tắc snapshot vẫn áp dụng ở khâu hậu xử lý xPts.

## Huấn luyện mô hình bàn thắng của đội

```powershell
.\venv\Scripts\python.exe -m app.ml.train_team_goals train
.\venv\Scripts\python.exe -m app.ml.train_team_goals evaluate-test
.\venv\Scripts\python.exe -m app.ml.train_team_goals predict
```

Lệnh `train` chọn mô hình trên 2024–25 và lưu vào `data/ml-models/team-goals.json`. Sau khi chốt lựa chọn, `evaluate-test` chấm mùa 2025–26. Dùng `--model` để chỉ định đường dẫn mô hình cho cả ba lệnh.

Lệnh `predict` mặc định lấy GW tiếp theo có deadline chưa qua trong lịch MySQL. Dùng `--gw` để chọn GW khác hoặc `--as-of` với thời điểm ISO 8601 UTC để tái lập mốc dự đoán theo lịch đã lưu. Mỗi dòng trả khóa `(season, fixture)`, GW, bàn kỳ vọng và xác suất sạch lưới của hai đội. Trường `elapsed_fixtures_missing_results` đếm số trận trong lịch mùa hiện tại đã qua giờ đá ít nhất khoảng ba giờ nhưng kho tỷ số chưa có kết quả hợp lệ tại mốc dự đoán.

## Huấn luyện mô hình sự kiện cầu thủ

```powershell
.\venv\Scripts\python.exe -m app.ml.train_player_events train
.\venv\Scripts\python.exe -m app.ml.train_player_events evaluate-test
.\venv\Scripts\python.exe -m app.ml.train_player_events predict --gw 15
```

Lệnh `train` lưu mô hình đã chọn cho từng sự kiện vào `data/ml-models/player-events.json`. Lệnh `evaluate-test` đọc mô hình đã lưu và xuất kết quả test theo sự kiện và vị trí. Có thể dùng `--model` để chọn tệp mô hình và dùng `--element` hoặc `--fixture` để lọc kết quả dự báo. Khi bỏ `--gw`, lệnh lấy GW sắp tới còn mở từ lịch MySQL.

Các biến đầu vào từ mô hình số phút và mô hình đội được tái tạo với một cấu hình cố định cho từng khối 10 GW, dựa trên các kết quả đã biết trước đầu khối. Khi chạy live, quy trình tương tự dùng kết quả trong kho trước mốc dự báo và danh sách cầu thủ trong bộ nhớ đệm MySQL.

Mỗi dòng dự báo có khóa `(season, element, fixture)`, `gw`, hai xác suất số phút, số bàn, kiến tạo FPL và cứu thua kỳ vọng, xác suất đạt các mốc cứu thua, điểm cứu thua kỳ vọng, `p_defcon` và phân phối bonus 0–3. Các đầu ra sự kiện đã tính xác suất ra sân. Bước ghép xPts áp dụng hệ số điểm theo luật mùa và quy tắc khả dụng đúng một lần.

## Tính điểm FPL kỳ vọng theo trận và nhiều GW

```powershell
.\venv\Scripts\python.exe -m app.ml.xpts audit-rules
.\venv\Scripts\python.exe -m app.ml.xpts diagnose
.\venv\Scripts\python.exe -m app.ml.xpts predict --horizon 8
.\venv\Scripts\python.exe -m app.ml.xpts predict --horizon 8 --element 1
```

Lệnh `predict` chạy từ deadline chưa qua đầu tiên hoặc GW chỉ định qua `--gw`. Chọn `--horizon 1`, `5` hoặc `8`. Kết quả JSON gồm phân rã điểm từng trận, xPts từng GW sau khi áp khả dụng và các tổng 1/5/8 GW trong phạm vi yêu cầu. Cờ `complete_*gw` thể hiện độ phủ lịch của tổng đó. Với vòng chưa xác định lịch, xPts có thể là `null` hoặc chỉ gồm các trận đã lên lịch nếu vòng có một phần lịch.

Lệnh `audit-rules` đối chiếu điểm từng trận từ các nhãn trong MySQL. Lệnh `diagnose` báo sai số xPts theo vị trí và thành phần, kèm tập DefCon tương ứng. Tham số `--as-of` cố định mốc kết quả và snapshot trong cache. Việc tái lập một lần dự báo cũ cần cùng phiên bản lịch, danh sách cầu thủ và dữ liệu nguồn.

## Snapshot và chuyển mùa

Tác vụ Windows `FPL Chatbot - Deadline Snapshots` kiểm tra mỗi 10 phút khi tài khoản Windows đăng nhập. Tác vụ xác nhận deadline với API rồi ghi ảnh chụp gần nhất trong giờ cuối trước deadline. Ngoài khung gần deadline đã lưu trong MySQL, tác vụ kiểm tra API mỗi giờ để phát hiện deadline thay đổi. Có thể đăng ký lại tác vụ trên máy khác bằng `app/ml_data/install_deadline_task.ps1`. Tác vụ cần máy đang hoạt động, có MySQL và truy cập được API FPL.

Lệnh `backfill` lấy ảnh chụp hợp lệ gần deadline nhất trong `data/raw` của từng GW. Dùng `captured_at` và `deadline_time` để giới hạn độ cũ của snapshot khi so sánh dự báo. Giá trị `ep_next` luôn thuộc GW được API đánh dấu `is_next` ở thời điểm chụp.

Cuối mùa, chạy `python -m app.sync --history` một lần sau khi FPL đã chốt kết quả và trước khi API chuyển mùa. Khi API công bố mùa mới, chạy `python -m app.ml_data.season_rollover` để xem trước. Thêm `--apply` khi muốn thực hiện. Lệnh kiểm tra độ phủ tất cả trận và tổng điểm, tổng phút của cầu thủ, sau đó lưu mùa cũ và thay dữ liệu cache của mùa mới trong một giao dịch MySQL.
