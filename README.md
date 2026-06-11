# 🛡️ Ứng Dụng Phát Hiện Giao Dịch Gian Lận (Streamlit Web Application)

Hệ thống ứng dụng web thông minh được chuyển đổi từ nền tảng Notebook thử nghiệm Mô hình học máy, phục vụ việc phân loại rủi ro tín dụng và tự động phát hiện các giao dịch gian lận.

## 📌 Các tính năng chính & Cấu trúc Tabs
Ứng dụng được chia làm 4 phân vùng chính để người dùng đầu cuối thao tác:
1. **📊 Tổng quan dữ liệu**: Xem nhanh số lượng bản ghi cấu trúc dữ liệu, 5 hàng đầu tiên dữ liệu thô và phân tích thống kê toán học (Mean, Std, Min, Max) của các biến đặc trưng đầu vào.
2. **📈 Trực quan hóa**: Biểu đồ phân phối trực quan của biến mục tiêu `default` và các đặc trưng dạng biểu đồ Histogram (Tần suất) kết hợp Boxplot biên để phát hiện dị biệt.
3. **🎯 Kết quả & Kiểm định**: Xem các thông số đánh giá mô hình thực tế đã huấn luyện bao gồm: *Accuracy, Precision, Recall, F1-score*, trực quan Ma trận nhầm lẫn (Confusion Matrix) và Đường cong ROC-AUC.
4. **🔮 Sử dụng mô hình**: Cho phép người dùng chạy dự đoán thực tế theo 2 chế độ linh hoạt:
   - *Chế độ 1*: Nhập thủ công chỉ số của 14 trường biến đặc trưng để nhận phản hồi rủi ro lập tức.
   - *Chế độ 2*: Tải tệp danh sách hàng loạt (X_test) chứa 14 cột để chấm điểm tự động và tải về file báo cáo.

## 🛠️ Danh sách các thuật toán học máy hỗ trợ
Ứng dụng cho phép tùy chỉnh cấu hình siêu tham số linh hoạt trực tiếp trên thanh Sidebar đối với 3 lớp mô hình cốt lõi:
- **Random Forest Classifier**: Tùy chọn điều chỉnh số lượng cây (`n_estimators`), chiều sâu tối đa (`max_depth`).
- **Decision Tree Classifier**: Tùy chỉnh tiêu chí phân tách lớp (`criterion`), độ sâu cây (`max_depth`).
- **Logistic Regression**: Điều chỉnh cấu hình phạt chuẩn hóa (`penalty`) và hệ số nghịch đảo cường độ (`C`).

## 📋 Yêu cầu cấu trúc Tệp dữ liệu đầu vào
Để mô hình có thể đọc và hiểu được, cấu trúc file tải lên phải đảm bảo:
- **Định dạng file**: `.csv` hoặc `.xlsx`.
- **Danh sách cột bắt buộc**: Phải bao gồm đủ 14 biến đặc trưng được đặt tên chuẩn hóa là: `X_1`, `X_2`, `X_3`, `X_4`, `X_5`, `X_6`, `X_7`, `X_8`, `X_9`, `X_10`, `X_11`, `X_12`, `X_13`, `X_14`.
- **Biến nhãn mục tiêu (Chỉ dùng cho bước Train)**: Cột `default` nhận 2 giá trị phân loại nhị phân đại diện ($0$: Giao dịch bình thường, $1$: Giao dịch gian lận rủi ro).

## 🚀 Hướng dẫn cài đặt và khởi chạy hệ thống

**Bước 1:** Đảm bảo hệ thống máy tính của bạn đã cài đặt Python (Khuyến nghị phiên bản `>= 3.10`). Di chuyển Terminal hoặc Command Prompt vào thư mục chứa mã nguồn của 3 tệp tin này.

**Bước 2:** Thực hiện cài đặt toàn bộ thư viện cần thiết phụ thuộc thông qua câu lệnh:
```bash
pip install -r requirements.txt
