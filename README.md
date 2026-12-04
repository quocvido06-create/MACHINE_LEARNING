# 🌸 Phân Loại 3 Loài Hoa Iris Bằng Softmax Regression (Từ Đầu Với NumPy)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-From%20Scratch-013243?logo=numpy)](https://numpy.org/)
[![Dataset](https://img.shields.io/badge/Dataset-UCI%20Iris%20%28150%20samples%29-green)](https://archive.ics.uci.edu/ml/datasets/iris)
[![Accuracy](https://img.shields.io/badge/Test%20Accuracy-96.67%25-brightgreen)](#-6-đánh-giá-chi-tiết-từng-kết-quả)

> **Đồ án môn Học máy (Machine Learning) — Trường Đại học Giao thông Vận tải TP.HCM (UTH)**  
> Mở rộng mô hình Hồi quy Logistic từ phân loại nhị phân (Sigmoid) sang phân loại đa lớp (Softmax Regression), được cài đặt hoàn toàn từ đầu bằng thư viện **NumPy** trên bộ dữ liệu chuẩn UCI gồm **150 mẫu (`bezdekIris.data`)**, chia thành tập huấn luyện và tập kiểm tra, kèm đối chiếu kết quả với **`scikit-learn`**.

---

## 📌 Mục Lục
1. [Bài toán này đang làm gì?](#-1-bài-toán-này-đang-làm-gì)
2. [Lý do cấp thiết sử dụng hàm Softmax](#-2-lý-do-cấp-thiết-sử-dụng-hàm-softmax)
3. [Hàm Softmax & Cơ sở toán học](#-3-hàm-softmax--cơ-sở-toán-học)
4. [Sơ đồ thuật toán (Algorithm Flow)](#-4-sơ-đồ-thuật-toán-algorithm-flow)
5. [Trực quan hóa kết quả thực nghiệm](#-5-trực-quan-hóa-kết-quả-thực-nghiệm)
6. [Đánh giá chi tiết từng kết quả](#-6-đánh-giá-chi-tiết-từng-kết-quả)
7. [Cấu trúc thư mục & Hướng dẫn chạy](#-7-cấu-trúc-thư-mục--hướng-dẫn-chạy)

---

## 🎯 1. Bài toán này đang làm gì?

Dự án giải quyết bài toán **Phân loại đa lớp có giám sát (Multi-class Supervised Classification)** nhằm nhận diện tự động **3 loài hoa Iris** (*Iris-setosa*, *Iris-versicolor*, *Iris-virginica*) dựa trên 4 thông số đo lường hình thái (đơn vị `cm`):
* **Sepal Length** (Chiều dài đài hoa)
* **Sepal Width** (Chiều rộng đài hoa)
* **Petal Length** (Chiều dài cánh hoa)
* **Petal Width** (Chiều rộng cánh hoa)

Thay vì dùng các thư viện học máy đóng gói sẵn như một "hộp đen", dự án xây dựng toàn bộ quy trình huấn luyện bằng **NumPy** (scikit-learn chỉ dùng để đối chiếu kết quả) trên **2 nhánh thực nghiệm song song**:
1. **Nhánh 4 đặc trưng đầy đủ (`4F`):** Khai thác toàn bộ thông tin đài và cánh hoa để tối đa hóa độ chính xác phân loại.
2. **Nhánh 2 đặc trưng cánh hoa (`2F`):** Sử dụng *Petal Length* và *Petal Width* để trực quan hóa ranh giới quyết định trên mặt phẳng 2D.

---

## 🚨 2. Lý do cấp thiết sử dụng hàm Softmax

Trong bài thực hành nền tảng với hàm **Sigmoid**, mô hình trực tiếp chỉ giải quyết được bài toán **phân loại nhị phân (2 lớp)** bằng cách xuất ra một xác suất đơn lẻ $p \in (0, 1)$ (lớp còn lại mặc định là $1 - p$). Khi mở rộng sang bài toán phân loại **3 loài hoa Iris**, việc dùng Sigmoid không còn phù hợp vì các lý do sau:

| Tiêu chí | Hàm Sigmoid (Nhị phân) | Hàm Softmax (Đa lớp — Giải pháp chọn) |
| :--- | :--- | :--- |
| **Số lớp phân loại** | Hỗ trợ trực tiếp $K = 2$ lớp đối lập. | Hỗ trợ đồng thời $K \ge 3$ lớp ($K = 3$ loài Iris). |
| **Đầu ra mô hình** | 1 giá trị vô hướng $p \in (0, 1)$. | Vector phân phối xác suất $[P_0, P_1, P_2]$ sao cho $\sum_{k=0}^{2} P_k = 1$. |
| **Tính cạnh tranh giữa các lớp** | Nếu ghép 3 mô hình Sigmoid rời rạc (One-vs-Rest), tổng xác suất không bị ràng buộc bằng 1. | Chuẩn hóa đồng thời qua hàm mũ $\exp(\cdot)$, khuếch đại lớp có điểm số cao nhất, làm xác suất các lớp còn lại rất nhỏ và đảm bảo tổng bằng 1. |
| **Khả năng tối ưu hóa** | Kết hợp với Binary Cross-Entropy. | Kết hợp tự nhiên với **Categorical Cross-Entropy**, tạo hàm mất mát lồi, trơn, có gradient gọn $\frac{1}{m}\mathbf{X}_{\text{bias}}^{\top}(\hat{\mathbf{Y}} - \mathbf{Y})$. |

---

## 🧮 3. Hàm Softmax & Cơ sở toán học

### 3.1. Định nghĩa hàm Softmax (Chống tràn số học)

Cho ma trận đầu vào đã chèn cột hằng số bias = 1 là $`\mathbf{X}_{\text{bias}} \in \mathbb{R}^{m \times (n+1)}`$ và ma trận trọng số $`\mathbf{W} \in \mathbb{R}^{(n+1) \times 3}`$, trong đó $`n`$ là số đặc trưng:

* Nhánh `4F`: $`n = 4`$, tức $`\mathbf{X}_{\text{bias}}`$ có kích thước $`m \times 5`$ và $`\mathbf{W}`$ có kích thước $`5 \times 3`$.
* Nhánh `2F`: $`n = 2`$, tức $`m \times 3`$ và $`3 \times 3`$.

Điểm số tuyến tính được tính bởi:

```math
\mathbf{Z} = \mathbf{X}_{\text{bias}} \, \mathbf{W}
```

Hàm **Softmax** chuyển vector điểm số $`\mathbf{z} = [z_0, z_1, z_2]`$ của mỗi mẫu hoa thành xác suất thuộc về từng loài $`k \in \{0, 1, 2\}`$:

```math
P(y = k \mid \mathbf{x}) = \frac{e^{\,z_k - \max(\mathbf{z})}}{\sum_{j=0}^{2} e^{\,z_j - \max(\mathbf{z})}}
```

Ghi chú: Kỹ thuật ổn định số học:** Trừ đi $`\max(\mathbf{z})`$ trên từng hàng trước khi tính lũy thừa giúp số mũ luôn $`\le 0`$, loại bỏ nguy cơ tràn số (`Overflow` / `NaN`) mà không làm thay đổi giá trị xác suất, vì tử và mẫu cùng được nhân với $`e^{-\max(\mathbf{z})}`$. Phần tử lớn nhất luôn cho $`e^{0} = 1`$ nên mẫu số không bao giờ bằng 0.

### 3.2. Hàm mất mát Categorical Cross-Entropy

Đo lường sự sai lệch giữa ma trận nhãn thực tế mã hóa One-Hot $`\mathbf{Y} \in \{0, 1\}^{m \times 3}`$ và ma trận xác suất dự đoán $`\hat{\mathbf{Y}}`$:

```math
J(\mathbf{W}) = -\frac{1}{m} \sum_{i=1}^{m} \sum_{k=0}^{2} y_{ik} \, \ln\left(\hat{y}_{ik} + \epsilon\right), \qquad \epsilon = 10^{-15}
```

* Tại điểm khởi tạo $`\mathbf{W} = \mathbf{0}`$, xác suất dự đoán chia đều $`\frac{1}{3}`$ cho cả 3 loài nên hàm mất mát xuất phát tại $`J(\mathbf{0}) = -\ln\left(\frac{1}{3}\right) \approx 1.0986`$.

### 3.3. Quy tắc cập nhật Gradient Descent

Đạo hàm riêng của hàm mất mát theo ma trận trọng số $`\mathbf{W}`$:

```math
\nabla_{\mathbf{W}} J(\mathbf{W}) = \frac{1}{m} \, \mathbf{X}_{\text{bias}}^{\top} \left(\hat{\mathbf{Y}} - \mathbf{Y}\right)
```

Bước cập nhật đồng thời toàn bộ ma trận trọng số qua mỗi epoch, với $`\eta`$ là learning rate (`lr`):

```math
\mathbf{W} \leftarrow \mathbf{W} - \eta \; \nabla_{\mathbf{W}} J(\mathbf{W})
```

### 3.4. Sơ đồ cập nhật ma trận W trong một epoch (nhánh `4F`, tập Train $`m = 120`$)

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart TD
    X["X_bias<br/>kích thước 120 × 5"]
    W["W hiện tại<br/>kích thước 5 × 3"]
    Y["Y (One-Hot)<br/>kích thước 120 × 3"]
    Z["Z = X_bias · W<br/>kích thước 120 × 3"]
    P["Ŷ = softmax(Z)<br/>kích thước 120 × 3"]
    D["Sai số: Ŷ − Y<br/>kích thước 120 × 3"]
    G["Gradient:<br/>∇J = (1/m) · X_biasᵀ · (Ŷ − Y)<br/>(5×120) · (120×3) = 5 × 3"]
    N["W mới = W − lr · ∇J<br/>kích thước 5 × 3"]

    X --> Z
    W --> Z
    Z --> P
    P --> D
    Y --> D
    D --> G
    X -. "dùng lại X_bias" .-> G
    G --> N
    W -. "trừ đi lr · ∇J" .-> N
```

> Ma trận $`\mathbf{W}`$ mới (5 × 3) có đúng kích thước của $`\mathbf{W}`$ cũ nên được dùng làm đầu vào cho epoch kế tiếp. Mỗi cột của $`\mathbf{W}`$ ứng với một loài hoa, mỗi hàng ứng với một đặc trưng (hàng đầu là bias).

---

## 🔄 4. Sơ đồ thuật toán (Algorithm Flow)

### 4.1. Quy trình tổng thể 6 giai đoạn

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "nodeSpacing": 40, "rankSpacing": 50}}}%%
flowchart TD
    A["1. Dữ liệu gốc UCI<br/>150 mẫu × 4 đặc trưng<br/>Setosa 50 | Versicolor 50 | Virginica 50"]
    B["2. Chia tập phân tầng 8:2<br/>SEED = 42<br/>Train 120 mẫu (40 mỗi loài)<br/>Test 30 mẫu (10 mỗi loài)"]
    C["3. Tiền xử lý<br/>Z-score: fit μ, σ chỉ trên Train<br/>Chèn cột bias = 1<br/>One-Hot nhãn → Y"]
    D["4. Chọn Learning Rate<br/>5-Fold CV, 10 mức lr<br/>từ 0.01 đến 5, 300 epochs<br/>Biên an toàn 1.02× → lr = 2"]
    E["5. Huấn luyện Gradient Descent<br/>300 epochs<br/>(xem sơ đồ 4.2 bên dưới)"]
    F["6. Đánh giá và dự đoán<br/>Đối chiếu scikit-learn<br/>Đánh giá trên 30 mẫu Test<br/>Suy luận mẫu mới"]

    A --> B --> C --> D --> E --> F
```

### 4.2. Vòng lặp huấn luyện Gradient Descent (cập nhật W)

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "nodeSpacing": 40, "rankSpacing": 50}}}%%
flowchart TD
    S(["Bắt đầu<br/>Khởi tạo W = 0<br/>epoch = 1"])
    F["Bước 1: Lan truyền thẳng<br/>Z = X_bias · W<br/>Ŷ = softmax(Z)"]
    L["Bước 2: Tính hàm mất mát<br/>J(W) = −(1/m) ΣΣ y · ln(ŷ + ε)"]
    G["Bước 3: Tính gradient<br/>∇J = (1/m) · X_biasᵀ · (Ŷ − Y)"]
    U["Bước 4: Cập nhật đồng thời<br/>W ← W − lr · ∇J"]
    C{"epoch &lt; 300 ?"}
    E(["Kết thúc<br/>Dự đoán nhãn: argmax(Ŷ)"])

    S --> F --> L --> G --> U --> C
    C -- "Có: epoch = epoch + 1" --> F
    C -- "Không" --> E
```

### 4.3. Quy trình suy luận trên mẫu mới

```mermaid
%%{init: {"flowchart": {"htmlLabels": false, "nodeSpacing": 40, "rankSpacing": 45}}}%%
flowchart TD
    N1["Nhập mẫu mới X_new"]
    N2["Chuẩn hóa Z-score<br/>dùng μ, σ của tập Train"]
    N3["Chèn cột bias = 1"]
    N4["Tính xác suất<br/>P = softmax(X_bias · W)"]
    N5["Chọn loài: argmax(P)"]

    N1 --> N2 --> N3 --> N4 --> N5
```

## 📊 5. Trực quan hóa kết quả thực nghiệm

### 5.1. Tối ưu tốc độ học (`5-Fold CV`) & So sánh quỹ đạo hội tụ với `scikit-learn`
| Chọn Learning Rate qua 5-Fold CV | Quỹ đạo hội tụ 10 mức `lr` vs `scikit-learn` |
| :---: | :---: |
| ![Chọn Learning Rate](images/softmax_150_chart4_lr.png) | ![So sánh LR Curves](images/softmax_150_chart5_lr_curves.png) |

### 5.2. Đường cong giảm hàm mất mát & Không gian vùng quyết định 2D
| Giảm hàm mất mát qua 300 Epochs | Vùng quyết định 3 loài (2 đặc trưng cánh hoa) |
| :---: | :---: |
| ![Đường cong Loss](images/softmax_150_chart2_loss.png) | ![Vùng quyết định 2D](images/softmax_150_chart1_regions.png) |

### 5.3. Ma trận nhầm lẫn & Tổng hợp các chỉ số đánh giá trên tập Test (30 mẫu)
| Ma trận nhầm lẫn ($3 \times 3$) | Tổng hợp Accuracy, Precision, Recall, F1-score |
| :---: | :---: |
| ![Ma trận nhầm lẫn](images/softmax_150_chart3_cm.png) | ![Chỉ số đánh giá](images/softmax_150_chart6_metrics.png) |

---

## 📈 6. Đánh giá chi tiết từng kết quả

### 6.1. Đánh giá quá trình chọn siêu tham số (`lr = 2`)
* **Kết quả:** Qua 5-Fold Cross-Validation trên tập Train, thuật toán chọn **`lr = 2`** cho cả mô hình 4 đặc trưng (`Loss CV = 0.084`) và 2 đặc trưng (`Loss CV = 0.090`).
* **Nhận xét:** Trên tập Train, `lr = 5` cho Loss thấp hơn (`0.048`) vì với số epoch cố định, `lr` lớn tối ưu được "xa" hơn. Tuy nhiên, Loss trên tập Validation tại `lr = 3` và `lr = 5` không thấp hơn đáng kể so với `lr = 2`. Quy tắc biên an toàn chọn `lr` nhỏ nhất có $\text{Loss}_{CV} \le 1.02 \times \text{Loss}_{\min}$, nên chốt `lr = 2`: gần như tốt nhất trên Validation nhưng thận trọng hơn các mức `lr` lớn.

### 6.2. Đánh giá độ hội tụ & Đối chiếu chuẩn `scikit-learn`
| Mô hình / Phương pháp | Epoch 1 (Khởi tạo) | Epoch 100 | Epoch 300 | Loss tối ưu (20,000 epochs) | Accuracy (Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **GD thuần NumPy (2 đặc trưng)** | `1.0986` | `0.0973` | `0.0758` | `0.0731` | `93.33%` (28/30) |
| **GD thuần NumPy (4 đặc trưng)** | `1.0986` | `0.0860` | **`0.0588`** | **`0.0400`** | **`96.67%` (29/30)** |
| **Tham chiếu `scikit-learn` (L-BFGS, 4 đặc trưng)** | — | — | — | `0.0400` | **`96.67%` (29/30)** |

* **Nhận xét:**
  * Bổ sung 2 đặc trưng đài hoa (*Sepal*) giảm Loss huấn luyện tại epoch 300 từ `0.0758` xuống `0.0588` (giảm khoảng **22.4%**) và nâng Accuracy từ `93.33%` lên `96.67%` (**+3.33 điểm phần trăm**, tức đúng thêm 1/30 mẫu). So với điểm khởi tạo `1.0986`, Loss của mô hình 4F đã giảm **94.6%**.
  * Khi mở rộng lên 20,000 epochs, nghiệm $\mathbf{W}$ tự lập trình hội tụ về cực tiểu `0.0400` của `scikit-learn` với sai khác xác suất $\vert{}\Delta P\vert{} < 0.001$. Vì bài toán lồi nên đây là cực tiểu toàn cục, cho thấy cài đặt NumPy **trùng khớp số học** với nghiệm tham chiếu.

### 6.3. Đánh giá hiệu năng phân loại trên tập Test độc lập (30 mẫu)
| Lớp phân loại / Tổng hợp | Số mẫu Test | Precision | Recall | F1-Score | Phân tích thực nghiệm |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Iris-setosa (Nhãn 0)** | 10 | `100.0%` | `100.0%` | `100.0%` | Tách biệt tuyến tính hoàn toàn, không nhầm mẫu nào. |
| **Iris-versicolor (Nhãn 1)** | 10 | `100.0%` | `90.00%` | `94.74%` | Đúng 9/10 mẫu; 1 mẫu sát biên bị đoán nhầm sang Virginica. |
| **Iris-virginica (Nhãn 2)** | 10 | `90.91%` | `100.0%` | `95.24%` | Tìm đúng đủ 10/10 mẫu thực tế, nhận thêm 1 mẫu nhầm từ Versicolor. |
| **Macro trung bình (4F)** | **30** | **`96.97%`** | **`96.67%`** | **`96.66%`** | Precision và Recall cân bằng. |

**Accuracy tổng thể (4F): `96.67%` (29/30).** Recall của từng lớp chính là tỉ lệ đoán đúng trong lớp đó.

> **Lưu ý:** Tập Test chỉ có 30 mẫu nên chỉ cần lệch 1 mẫu là Accuracy thay đổi `3.33%`. Kết quả phụ thuộc vào cách chia dữ liệu (`SEED = 42`) và nên được xem là ước lượng tham khảo.

### 6.4. Đánh giá khả năng suy luận trên dữ liệu nhập tay (`New Data`)
Sử dụng lại đúng tham số $(\mu, \sigma)$ từ 120 mẫu Train và ma trận $\mathbf{W}$ đã học để kiểm thử trên 3 mẫu hoa nhập thủ công:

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
│   └── softmax_150_chart6_metrics.png   # Biểu đồ cột các chỉ số đánh giá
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
