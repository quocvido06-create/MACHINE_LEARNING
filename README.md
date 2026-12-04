<img width="2574" height="940" alt="softmax_150_chart5_lr_curves" src="https://github.com/user-attachments/assets/f53d97c8-62ca-45bb-abd2-338823508b14" />
#  Phân Loại 3 Loài Hoa Iris Bằng Softmax Regression (Từ Đầu Với NumPy)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Pure%20Implementation-013243?logo=numpy)](https://numpy.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Iris%20(150%20samples)-green)](https://archive.ics.uci.edu/ml/datasets/iris)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.67%25-brightgreen)](#6-đánh-giá-chi-tiết-từng-kết-quả)

> **Đồ án môn Học máy (Machine Learning) — Trường Đại học Giao thông Vận tải TP.HCM (UTH)**  
> Mở rộng mô hình Hồi quy Logistic từ phân loại nhị phân (Sigmoid) sang phân loại đa lớp (Softmax Regression) được cài đặt hoàn toàn từ đầu bằng thư viện **NumPy** trên trọn bộ **150 mẫu chuẩn UCI (`bezdekIris.data`)**, kèm kiểm chứng đối chiếu với **`scikit-learn`**.

---

##  Mục Lục
1. [Bài toán này đang làm gì?](#-1-bài-toán-này-đang-làm-gì)
2. [Lý do cấp thiết sử dụng hàm Softmax](#-2-lý-do-cấp-thiết-sử-dụng-hàm-softmax)
3. [Hàm Softmax & Cơ sở toán học](#-3-hàm-softmax--cơ-sở-toán-học)
4. [Sơ đồ thuật toán (Algorithm Flow)](#-4-sơ-đồ-thuật-toán-algorithm-flow)
5. [Trực quan hóa kết quả thực nghiệm](#-5-trực-quan-hóa-kết-quả-thực-nghiệm)
6. [Đánh giá chi tiết từng kết quả](#-6-đánh-giá-chi-tiết-từng-kết-quả)
7. [Cấu trúc thư mục & Hướng dẫn chạy](#-7-cấu-trúc-thư-mục--hướng-dẫn-chạy)

---

##  1. Bài toán này đang làm gì?

Dự án giải quyết bài toán **Phân loại đa lớp có giám sát (Multi-class Supervised Classification)** nhằm nhận diện tự động **3 loài hoa Iris** (*Iris-setosa*, *Iris-versicolor*, *Iris-virginica*) dựa trên 4 thông số đo lường hình thái (đơn vị `cm`):
* **Sepal Length** (Chiều dài đài hoa)
* **Sepal Width** (Chiều rộng đài hoa)
* **Petal Length** (Chiều dài cánh hoa)
* **Petal Width** (Chiều rộng cánh hoa)

Thay vì sử dụng các thư viện học máy đóng gói sẵn như một "hộp đen", dự án xây dựng toàn bộ quy trình từ gốc bằng **NumPy** trên **2 nhánh thực nghiệm song song**:
1. **Nhánh 4 đặc trưng đầy đủ (`4F`):** Khai thác toàn bộ thông tin đài và cánh hoa để tối đa hóa độ chính xác phân loại.
2. **Nhánh 2 đặc trưng cánh hoa (`2F`):** Sử dụng *Petal Length* và *Petal Width* để trực quan hóa ranh giới quyết định trên mặt phẳng 2D.

---

##  2. Lý do cấp thiết sử dụng hàm Softmax

Trong bài thực hành nền tảng với hàm **Sigmoid**, mô hình chỉ giải quyết được bài toán **phân loại nhị phân (2 lớp)** bằng cách xuất ra một xác suất đơn lẻ $p \in (0, 1)$ (lớp còn lại mặc định là $1 - p$). Khi mở rộng sang bài toán phân loại **3 loài hoa Iris**, việc dùng Sigmoid không còn phù hợp vì các lý do cấp thiết sau:

| Tiêu chí | Hàm Sigmoid (Nhị phân) | Hàm Softmax (Đa lớp — Giải pháp chọn) |
| :--- | :--- | :--- |
| **Số lớp phân loại** | Chỉ hỗ trợ $K = 2$ lớp đối lập. | Hỗ trợ đồng thời $K \ge 3$ lớp ($K = 3$ loài Iris). |
| **Đầu ra mô hình** | 1 giá trị vô hướng $p \in (0, 1)$. | Vector phân phối xác suất $[P_0, P_1, P_2]$ sao cho $\sum_{k=0}^{2} P_k = 1$. |
| **Tính cạnh tranh giữa các lớp** | Không có sự ràng buộc tổng xác suất giữa 3 mô hình Sigmoid rời rạc. | Chuẩn hóa đồng thời qua hàm mũ $\exp(\cdot)$, giúp khuếch đại lớp có điểm số cao nhất và triệt tiêu các lớp nhiễu. |
| **Khả năng tối ưu hóa** | Kết hợp với Binary Cross-Entropy. | Kết hợp hoàn hảo với **Categorical Cross-Entropy**, tạo hàm mất mát lồi trơn có đạo hàm gọn đẹp $\frac{1}{m}\mathbf{X}_{\text{bias}}^{\top}(\hat{\mathbf{Y}} - \mathbf{Y})$. |

---

##  3. Hàm Softmax & Cơ sở toán học

### 3.1. Định nghĩa hàm Softmax (Chống tràn số học)
Cho ma trận đầu vào đã chèn cột hằng số $\text{bias} = 1$ là $\mathbf{X}_{\text{bias}} \in \mathbb{R}^{m \times 5}$ và ma trận trọng số $\mathbf{W} \in \mathbb{R}^{5 \times 3}$, điểm số tuyến tính được tính bởi $\mathbf{Z} = \mathbf{X}_{\text{bias}}\mathbf{W}$. Hàm **Softmax** chuyển đổi vector điểm số $\mathbf{z} = [z_0, z_1, z_2]$ của mỗi mẫu hoa thành xác suất thuộc về từng loài $k \in \{0, 1, 2\}$:

$$P(y = k \mid \mathbf{x}) = \frac{e^{z_k - \max(\mathbf{z})}}{\sum_{j=0}^{2} e^{z_j - \max(\mathbf{z})}}$$

> **Kỹ thuật ổn định số học:** Trừ đi $\max(\mathbf{z})$ trên từng hàng trước khi tính lũy thừa giúp số mũ luôn $\le 0$, triệt tiêu hoàn toàn nguy cơ tràn số (`Overflow / NaN`) mà không làm thay đổi giá trị phân số.

### 3.2. Hàm mất mát Categorical Cross-Entropy
Đo lường sự sai lệch giữa ma trận nhãn thực tế mã hóa One-Hot $\mathbf{Y} \in \{0, 1\}^{m \times 3}$ và ma trận xác suất dự đoán $\hat{\mathbf{Y}}$:

$$J(\mathbf{W}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=0}^{2} y_{ik} \ln(\hat{y}_{ik} + \epsilon), \qquad (\epsilon = 10^{-15})$$

* Tại điểm khởi tạo $\mathbf{W} = \mathbf{0}$, xác suất dự đoán chia đều $\frac{1}{3}$ cho cả 3 loài nên hàm mất mát luôn xuất phát tại giá trị chuẩn xác: $J(\mathbf{0}) = -\ln\left(\frac{1}{3}\right) \approx \mathbf{1.0986}$.

### 3.3. Quy tắc cập nhật Gradient Descent
Đạo hàm riêng của hàm mất mát theo ma trận trọng số $\mathbf{W}$ và bước cập nhật đồng thời qua mỗi epoch:

$$\nabla_{\mathbf{W}} J(\mathbf{W}) = \frac{1}{m} \mathbf{X}_{\text{bias}}^{\top} (\hat{\mathbf{Y}} - \mathbf{Y}), \qquad \mathbf{W} \leftarrow \mathbf{W} - \eta \, \nabla_{\mathbf{W}} J(\mathbf{W})$$

---

##  4. Sơ đồ thuật toán (Algorithm Flow)

Quy trình xử lý dữ liệu, tối ưu siêu tham số và huấn luyện mô hình được thiết kế khép kín theo 6 giai đoạn chuẩn Học máy:

```mermaid
flowchart TD
    A["1. Dữ liệu gốc UCI (150 mẫu × 4 đặc trưng)<br/>Setosa (50) | Versicolor (50) | Virginica (50)"] --> B["2. Chia tập phân tầng 8:2 (SEED = 42)<br/>120 mẫu Train (40/loài) & 30 mẫu Test (10/loài)"]
    B --> C["3. Tiền xử lý ma trận (Chống rò rỉ dữ liệu)<br/>• Chuẩn hóa Z-score: Fit (μ, σ) chỉ trên Train<br/>• Chèn cột bias = 1 → X_bias (120×5)<br/>• Mã hóa nhãn One-Hot → Y (120×3)"]
    C --> D["4. Chọn Learning Rate bằng 5-Fold CV<br/>• Quét 10 mức lr ∈ {0.01 ... 5} (300 epochs)<br/>• Biên an toàn 1.02× → Chốt lr = 2"]
    D --> E["5. Vòng lặp huấn luyện Gradient Descent (300 epochs)<br/>[Khởi tạo W = 0] → [Z = X_bias·W] → [Ŷ = softmax(Z)]<br/>→ [Tính Loss J(W)] → [W ← W - lr·∇J(W)]"]
    E --> F["6. Đánh giá độc lập & Dự đoán mẫu mới<br/>• Đối chiếu nghiệm với scikit-learn (L-BFGS)<br/>• Đánh giá trên 30 mẫu Test & Suy luận New Data"]
```

---

##  5. Trực quan hóa kết quả thực nghiệm

> *(Lưu ý: Hãy tải 6 tệp ảnh biểu đồ `.png` lên thư mục `images/` trong repository này để GitHub hiển thị đầy đủ hình ảnh dưới đây)*

### 5.1. Tối ưu tốc độ học (`5-Fold CV`) & So sánh quỹ đạo hội tụ với `scikit-learn`
| Chọn Learning Rate qua 5-Fold CV | Quỹ đạo hội tụ 10 mức `lr` vs `scikit-learn` |
| :---: | :---: |
| ![Chọn Learning Rate]<img width="1357" height="953" alt="softmax_150_chart4_lr" src="https://github.com/user-attachments/assets/7df78cd3-2f99-400d-ada6-a636f873f558" />
 | ![So sánh LR Curves]!<img width="2574" height="940" alt="softmax_150_chart5_lr_curves" src="https://github.com/user-attachments/assets/f8fab8f4-b50d-4057-91c0-3c39a2a72dfe" />|

### 5.2. Đường cong giảm hàm mất mát & Không gian vùng quyết định 2D
| Giảm hàm mất mát qua 300 Epochs | Vùng quyết định 3 loài (2 đặc trưng cánh hoa) |
| :---: | :---: |
| ![Đường cong Loss]<img width="1314" height="951" alt="softmax_150_chart2_loss" src="https://github.com/user-attachments/assets/4befc9ec-6aaa-4e6f-b652-db2f4ea282d6" />
 | ![Vùng quyết định 2D]<img width="1316" height="1030" alt="softmax_150_chart1_regions" src="https://github.com/user-attachments/assets/65c659fc-5a91-46b2-94a4-9a7b2b8de2d9" />
 |

### 5.3. Ma trận nhầm lẫn & Tổng hợp 4 chỉ số đánh giá trên tập Test (30 mẫu)
| Ma trận nhầm lẫn ($3 \times 3$) | Tổng hợp Accuracy, Precision, Recall, F1-score |
| :---: | :---: |
| ![Ma trận nhầm lẫn]<img width="1108" height="953" alt="softmax_150_chart3_cm" src="https://github.com/user-attachments/assets/fbee8fdd-1a4e-48c8-b903-84936b8e447d" />
 | ![Chỉ số đánh giá]<img width="2475" height="1006" alt="softmax_150_chart6_metrics" src="https://github.com/user-attachments/assets/92cef7f2-133e-4868-b315-2a6ff6458e2f" />
 |

---

## 📈 6. Đánh giá chi tiết từng kết quả

### 6.1. Đánh giá quá trình chọn siêu tham số (`lr = 2`)
* **Kết quả:** Qua 5-Fold Cross-Validation trên tập Train, thuật toán tự động chọn **`lr = 2`** cho cả mô hình 4 đặc trưng (`Loss CV = 0.084`) và 2 đặc trưng (`Loss CV = 0.090`).
* **Nhận xét:** Dù trên tập Train mức `lr = 5` cho Loss thấp hơn (`0.048`), nhưng trên tập Validation đường cong tại `lr = 5` bắt đầu có dấu hiệu nhích ngược đi lên (*Overfitting*). Quy tắc biên an toàn $1.02 \times \text{Loss}_{\min}$ giúp chốt `lr = 2` — điểm đạt tốc độ hội tụ nhanh nhất mà vẫn giữ được tính tổng quát hóa tối ưu.

### 6.2. Đánh giá độ hội tụ & Đối chiếu chuẩn `scikit-learn`
| Mô hình / Phương pháp | Epoch 1 (Khởi tạo) | Epoch 100 | Epoch 300 | Loss tối ưu (20,000 epochs) | Accuracy (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GD thuần NumPy (2 đặc trưng)** | `1.0986` | `0.0973` | `0.0758` | `0.0731` | `93.33%` (28/30) |
| **GD thuần NumPy (4 đặc trưng)** | `1.0986` | `0.0860` | **`0.0588`** | **`0.0400`** | **`96.67%` (29/30)** |
| **Tham chiếu `scikit-learn` (L-BFGS)** | — | — | `0.0400` | `0.0400` | **`96.67%` (29/30)** |

* **Nhận xét:**
  * Bổ sung 2 đặc trưng đài hoa (*Sepal*) giúp giảm sâu hàm mất mát từ `0.0758` xuống `0.0588` (giảm **94.6%** sai số ban đầu) và nâng độ chính xác thêm `+3.34%`.
  * Khi mở rộng lên 20,000 epochs, nghiệm ma trận trọng số $\mathbf{W}$ tự lập trình hội tụ về đúng đáy toàn cục `0.0400` của `scikit-learn` với sai khác xác suất $\vert{}\Delta P\vert{} < 0.001$, chứng minh tính chính xác tuyệt đối về mặt toán học.

### 6.3. Đánh giá hiệu năng phân loại trên tập Test độc lập (30 mẫu)
| Lớp phân loại / Tổng hợp | Số mẫu Test | Accuracy | Precision | Recall | F1-Score | Phân tích thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Iris-setosa (Nhãn 0)** | 10 | `100.0%` | `100.0%` | `100.0%` | `100.0%` | Tách biệt tuyến tính hoàn toàn, không nhầm mẫu nào. |
| **Iris-versicolor (Nhãn 1)** | 10 | `90.00%` | `100.0%` | `90.00%` | `94.74%` | Đúng 9/10 mẫu; 1 mẫu sát biên bị đoán nhầm sang Virginica. |
| **Iris-virginica (Nhãn 2)** | 10 | `100.0%` | `90.91%` | `100.0%` | `95.24%` | Tìm đúng đủ 10/10 mẫu thực tế, nhận thêm 1 mẫu nhầm từ Versicolor. |
| **Tổng hợp toàn mô hình (4F - Macro)** | **30** | **`96.67%`** | **`96.97%`** | **`96.67%`** | **`96.66%`** | **Đạt độ chính xác rất cao và cân bằng giữa Precision & Recall.** |

### 6.4. Đánh giá khả năng suy luận trên dữ liệu mới (`New Data`)
Sử dụng lại đúng tham số $(\mu, \sigma)$ từ 120 mẫu Train và ma trận $\mathbf{W}$ đã học để kiểm thử trên 3 mẫu hoa mới hoàn toàn:

| Mẫu đầu vào `[Sepal L, Sepal W, Petal L, Petal W]` | Phân phối xác suất Softmax $[P_0, P_1, P_2]$ | Kết luận loài (`argmax`) | Mức độ tự tin |
| :--- | :---: | :---: | :---: |
| `[5.0, 3.4, 1.5, 0.2]` | `[99.8%, 0.2%, 0.0%]` | **Iris-setosa (0)** | Rất cao (`99.8%`) |
| `[6.1, 2.8, 4.4, 1.3]` | `[0.4%, 96.4%, 3.2%]` | **Iris-versicolor (1)** | Cao (`96.4%`) |
| `[6.8, 3.1, 5.7, 2.2]` | `[0.0%, 1.1%, 98.9%]` | **Iris-virginica (2)** | Rất cao (`98.9%`) |

---

## 💻 7. Cấu trúc thư mục & Hướng dẫn chạy

```text
MACHINE_LEARNING/
├── data/
│   └── bezdekIris.data                  # Bộ dữ liệu gốc 150 mẫu chuẩn UCI
├── images/
│   ├── softmax_150_chart1_regions.png   # Biểu đồ vùng quyết định 2D
│   ├── softmax_150_chart2_loss.png      # Biểu đồ giảm hàm mất mát 300 epochs
│   ├── softmax_150_chart3_cm.png        # Ma trận nhầm lẫn 3x3
│   ├── softmax_150_chart4_lr.png        # Biểu đồ quét 5-Fold CV chọn lr = 2
│   ├── softmax_150_chart5_lr_curves.png # Đối chiếu 10 mức lr với scikit-learn
│   └── softmax_150_chart6_metrics.png   # Biểu đồ cột 4 chỉ số đánh giá
├── softmax_iris_150.py                  # Mã nguồn huấn luyện & đánh giá từ đầu bằng NumPy
└── README.md                            # Tài liệu báo cáo tổng quan dự án
```

### Cách chạy chương trình
```bash
# 1. Cài đặt các thư viện cần thiết
pip install numpy matplotlib scikit-learn

# 2. Chạy kịch bản huấn luyện, đánh giá và xuất biểu đồ
python softmax_iris_150.py
```
