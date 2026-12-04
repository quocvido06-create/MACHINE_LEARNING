from pickle import FALSE
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split

# Cấu hình UTF-8 cho console Windows để in được tiếng Việt có dấu
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ------------------------------ CẤU HÌNH -----------------------------------
SEED = 42          # cố định cách chia để kết quả giống nhau mỗi lần chạy
TEST_SIZE = 0.2    # chia 8:2 -> 120 train, 30 test
EPOCHS = 300
LR_GRID = [0.01, 0.03, 0.05, 0.1, 0.25, 0.5, 1, 2, 3, 5]  # thang log, không có 0; 1 và 2 để kiểm tra lr tối ưu có nằm sát biên không
EPOCHS_DAI = 20000 # số epoch dài để kiểm tra GD có hội tụ về nghiệm của scikit-learn không
N_FOLDS = 5        # số fold khi chọn lr (chỉ dùng dữ liệu Train)
HIEN_BIEU_DO = False  # True: hiện 3 cửa sổ biểu đồ trên màn hình (VS Code); False: chỉ lưu PNG
TEN_LOAI = ["Setosa", "Versicolor", "Virginica"]
MAU = ["#4C78C8", "#E39A2D", "#3FA36B"]
COT = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
TEN_THONG_KE = {"count": "Số mẫu", "mean": "Trung bình", "std": "Độ lệch chuẩn", "min": "Nhỏ nhất",
                "25%": "Q1 (25%)", "50%": "Trung vị (50%)", "75%": "Q3 (75%)", "max": "Lớn nhất"}


# --------------------------- ĐỌC VÀ TIỀN XỬ LÝ -----------------------------
def doc_du_lieu(path):
    """Đọc bezdekIris.data thành DataFrame (4 cột đặc trưng + cột species), bỏ dòng thiếu."""
    return pd.read_csv(path, header=None, names=COT + ["species"]).dropna()


def load_iris_data(path):
    """Đọc bezdekIris.data -> X (150 x 4), y (150,) với nhãn 0/1/2."""
    df = doc_du_lieu(path)
    nhan = {"Iris-setosa": 0, "Iris-versicolor": 1, "Iris-virginica": 2}
    X = df[COT].to_numpy(dtype=float)
    y = df["species"].map(nhan).to_numpy(dtype=int)
    return X, y


def thong_ke_mo_ta(df):
    """Thống kê mô tả dữ liệu bằng pandas: describe() toàn bộ và theo từng loài."""
    with pd.option_context("display.float_format", "{:.2f}".format, "display.width", 120,
                           "display.max_columns", None):
        print("\n===== THỐNG KÊ DỮ LIỆU (pandas) =====")
        print(f"Kích thước: {df.shape[0]} dòng x {df.shape[1]} cột | Số ô thiếu: {int(df.isna().sum().sum())}"
              f" | Số dòng trùng lặp: {int(df.duplicated().sum())}")
        print("\nSố mẫu mỗi loài:")
        print(df["species"].value_counts().to_string())

        print("\n--- describe() toàn bộ 150 mẫu (đơn vị cm) ---")
        print(df[COT].describe().rename(index=TEN_THONG_KE))

        print("\n--- describe() theo từng loài ---")
        for loai, nhom in df.groupby("species", sort=False):
            print(f"\n[{loai}]  ({len(nhom)} mẫu)")
            print(nhom[COT].describe().rename(index=TEN_THONG_KE))

        print("\n--- Trung bình theo loài (so sánh nhanh) ---")
        print(df.groupby("species", sort=False)[COT].mean())


def add_bias(X):
    """Thêm cột bias = 1 vào đầu ma trận."""
    return np.hstack((np.ones((X.shape[0], 1)), X))


def fit_scaler(X):
    """Tính mean và độ lệch chuẩn từ Train (tránh rò rỉ dữ liệu Test)."""
    return X.mean(axis=0), X.std(axis=0)


def transform(X, scaler):
    mu, sd = scaler
    return (X - mu) / sd


def one_hot(y, k=3):
    """Mã hóa nhãn One-Hot: (m,) -> (m x 3)."""
    return np.eye(k)[y]


# ------------------------------ MÔ HÌNH ------------------------------------
def softmax(Z):
    """Chuyển điểm số thành xác suất (trừ max mỗi hàng để tránh tràn số)."""
    Z = Z - Z.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)
def compute_loss(P, Y):
    """Categorical Cross-Entropy: J = -(1/m) * sum(y * log(y_hat))."""
    return float(-np.mean(np.sum(Y * np.log(P + 1e-15), axis=1)))
def train_softmax(Xb, Y, lr, epochs=EPOCHS):
    """Gradient Descent theo 6 bước của lưu đồ."""
    W = np.zeros((Xb.shape[1], Y.shape[1]))     # [1] Khởi tạo W = 0
    history = []
    for _ in range(epochs):                     # [6] Lặp đủ epochs vòng
        P = softmax(Xb @ W)                     # [2] Xác suất 3 lớp
        history.append(compute_loss(P, Y))      # [3] Mất mát (tại W hiện tại)
        grad = Xb.T @ (P - Y) / len(Y)          # [4] Gradient
        W = W - lr * grad                       # [5] Cập nhật W
    return W, history
def select_lr(X, y, grid=LR_GRID, n_folds=N_FOLDS, epochs=EPOCHS):
    """Chọn lr bằng Stratified K-Fold CV trên Train.
    Mỗi fold: chuẩn hóa theo phần train của fold -> huấn luyện -> đo Loss trên phần validation.
    Quy tắc chọn: lr nhỏ nhất có Loss validation <= 1.02 x Loss nhỏ nhất (ổn định, tránh lr quá sát biên).
    """
    skf = StratifiedKFold(n_folds, shuffle=True, random_state=SEED)
    val_loss, val_acc = [], []
    for lr in grid:
        ls, ac = [], []
        for a, b in skf.split(X, y):
            sc = fit_scaler(X[a])
            Xa, Xb_ = add_bias(transform(X[a], sc)), add_bias(transform(X[b], sc))
            W, _ = train_softmax(Xa, one_hot(y[a]), lr, epochs)
            P = softmax(Xb_ @ W)
            ls.append(compute_loss(P, one_hot(y[b])))
            ac.append((P.argmax(axis=1) == y[b]).mean())
        val_loss.append(np.mean(ls))
        val_acc.append(np.mean(ac))
    val_loss, val_acc = np.array(val_loss), np.array(val_acc)
    ok = np.where(val_loss <= val_loss.min() * 1.02)[0]
    best = grid[ok[0]]            # grid tăng dần -> phần tử đầu tiên là lr nhỏ nhất
    return best, val_loss, val_acc
def sklearn_reference(Xb_tr, y_tr, Xb_te):
    """Mô hình tham chiếu của scikit-learn: multinomial, không regularization (C = vô cùng).
    Nhận X đã chuẩn hóa + cột bias (bỏ cột bias vì sklearn tự có intercept)."""
    clf = LogisticRegression(C=np.inf, solver="lbfgs", max_iter=20000, tol=1e-10)
    clf.fit(Xb_tr[:, 1:], y_tr)
    return clf, clf.predict_proba(Xb_tr[:, 1:]), clf.predict_proba(Xb_te[:, 1:])
def predict_proba(Xb, W):
    return softmax(Xb @ W)
def predict(Xb, W):
    return predict_proba(Xb, W).argmax(axis=1)
def confusion_matrix(y_true, y_pred, k=3):
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm
def tinh_chi_so(cm):
    """Tính Precision, Recall, F1 từng lớp + Accuracy, macro, weighted từ ma trận nhầm lẫn.
    cm[i, j] = số mẫu thực tế lớp i bị dự đoán thành lớp j.
      Precision_k = TP_k / (tổng cột k)   : trong các mẫu dự đoán là k, bao nhiêu % đúng
      Recall_k    = TP_k / (tổng hàng k)  : trong các mẫu thực sự là k, bao nhiêu % tìm được
      F1_k        = 2·P·R / (P + R)       : trung bình điều hòa của Precision và Recall"""
    tp = np.diag(cm).astype(float)
    du_doan = cm.sum(axis=0).astype(float)      # số mẫu được dự đoán là lớp k
    thuc_te = cm.sum(axis=1).astype(float)      # số mẫu thực tế là lớp k (support)
    chia = lambda a, b: np.divide(a, b, out=np.zeros_like(a), where=b > 0)
    prec, rec = chia(tp, du_doan), chia(tp, thuc_te)
    f1 = chia(2 * prec * rec, prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1, "support": thuc_te.astype(int),
            "accuracy": tp.sum() / cm.sum(),
            "macro": (prec.mean(), rec.mean(), f1.mean()),
            "weighted": tuple(np.average(v, weights=thuc_te) for v in (prec, rec, f1))}


def in_chi_so(ten, m):
    """In bảng Precision / Recall / F1 giống classification_report."""
    print(f"\n--- {ten} ---")
    print(f"{'':<14}{'Precision':>10}{'Recall':>9}{'F1-score':>10}{'Support':>9}")
    for k in range(len(TEN_LOAI)):
        print(f"{TEN_LOAI[k]:<14}{m['precision'][k]:>10.4f}{m['recall'][k]:>9.4f}"
              f"{m['f1'][k]:>10.4f}{m['support'][k]:>9d}")
    print(f"{'Accuracy':<14}{'':>10}{'':>9}{m['accuracy']:>10.4f}{m['support'].sum():>9d}")
    print(f"{'Macro avg':<14}{m['macro'][0]:>10.4f}{m['macro'][1]:>9.4f}{m['macro'][2]:>10.4f}{m['support'].sum():>9d}")
    print(f"{'Weighted avg':<14}{m['weighted'][0]:>10.4f}{m['weighted'][1]:>9.4f}{m['weighted'][2]:>10.4f}{m['support'].sum():>9d}")


# ------------------------------ BIỂU ĐỒ ------------------------------------
plt.rcParams.update({
    "text.color": "#222222", "axes.labelcolor": "#222222",
    "xtick.color": "#222222", "ytick.color": "#222222",
    "axes.edgecolor": "#555555", "font.size": 11,
})


def ve_vung_quyet_dinh(W2, sc2, X_tr2, y_tr, X_te2, y_te, duong_dan):
    """Biểu đồ 1: vùng quyết định 3 loài (mô hình 2 đặc trưng cánh hoa)."""
    xx, yy = np.meshgrid(np.linspace(0.5, 7.5, 400), np.linspace(-0.1, 2.9, 400))
    luoi = add_bias(transform(np.c_[xx.ravel(), yy.ravel()], sc2))  # vẽ theo đơn vị cm, chuẩn hóa trước khi dự đoán
    vung = predict(luoi, W2).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.contourf(xx, yy, vung, levels=[-0.5, 0.5, 1.5, 2.5], colors=MAU, alpha=0.28)
    for k in range(3):
        ax.scatter(X_tr2[y_tr == k, 0], X_tr2[y_tr == k, 1], s=28, color=MAU[k],
                   edgecolor="white", linewidth=0.6, label=f"{TEN_LOAI[k]} (Train)")
    for k in range(3):
        ax.scatter(X_te2[y_te == k, 0], X_te2[y_te == k, 1], s=60, marker="D",
                   color=MAU[k], edgecolor="#222222", linewidth=1.0,
                   label=f"{TEN_LOAI[k]} (Test)")
    ax.set_xlim(0.5, 7.5)
    ax.set_ylim(-0.1, 2.9)
    ax.set_xlabel("Chiều dài cánh hoa - Petal length (cm)")
    ax.set_ylabel("Chiều rộng cánh hoa - Petal width (cm)")
    ax.set_title("Vùng quyết định 3 loài (Softmax, 2 đặc trưng cánh hoa)", fontweight="bold")
    ax.legend(fontsize=8, ncol=2, loc="upper left", framealpha=0.85)
    fig.savefig(duong_dan, dpi=200, transparent=True, bbox_inches="tight")
    if not HIEN_BIEU_DO:
        plt.close(fig)


def ve_duong_cong_loss(h4, h2, lr4, lr2, duong_dan):
    """Biểu đồ 2: đường cong giảm Loss 300 epochs."""
    ep = np.arange(1, len(h4) + 1)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.plot(ep, h2, color="#E39A2D", linewidth=2.5, label=f"2 đặc trưng cánh hoa (lr = {lr2})")
    ax.plot(ep, h4, color="#4C78C8", linewidth=2.5, label=f"4 đặc trưng đầy đủ (lr = {lr4})")
    ax.axhline(np.log(3), color="#888888", linestyle="--", linewidth=1)
    ax.text(EPOCHS * 0.98, np.log(3) + 0.02, "ln(3) = 1.0986 (W = 0)", ha="right",
            va="bottom", fontsize=9, color="#555555")
    # nhãn giá trị cuối: đường cao hơn đặt nhãn phía trên, đường thấp hơn đặt phía dưới (tránh chồng nhau)
    for h, mau, ten in ((h2, "#B8741A", "2"), (h4, "#2F55A0", "4")):
        cao = h[-1] >= min(h2[-1], h4[-1]) and (h is h2) == (h2[-1] >= h4[-1])
        ax.annotate(f"{h[-1]:.4f}", (EPOCHS, h[-1]), textcoords="offset points",
                    xytext=(-8, 10 if cao else -10), ha="right", va="bottom" if cao else "top",
                    color=mau, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (Categorical Cross-Entropy)")
    ax.set_ylim(-0.12, np.log(3) * 1.15)
    ax.set_title("Đường cong giảm hàm mất mát qua 300 epochs", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.savefig(duong_dan, dpi=200, transparent=True, bbox_inches="tight")
    if not HIEN_BIEU_DO:
        plt.close(fig)


def ve_quet_lr(grid, vl4, vl2, lr4, lr2, duong_dan):
    """Biểu đồ 4: Loss validation (CV) theo learning rate, đánh dấu lr được chọn."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for vl, lr, mau, ten, sz in ((vl2, lr2, "#E39A2D", "2 đặc trưng cánh hoa", 420),
                                 (vl4, lr4, "#4C78C8", "4 đặc trưng đầy đủ", 200)):
        ax.plot(grid, vl, "o-", color=mau, linewidth=2.2, markersize=6, label=ten)
        ax.scatter([lr], [vl[grid.index(lr)]], s=sz, marker="*", color=mau,
                   edgecolor="#222222", linewidth=1.2, zorder=5)
    if lr4 == lr2:
        ax.annotate(f"lr chọn = {lr4}", (lr4, vl4[grid.index(lr4)]), textcoords="offset points",
                    xytext=(-10, 40), ha="center", fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color="#444444"))
    else:
        for vl, lr in ((vl4, lr4), (vl2, lr2)):
            ax.annotate(f"lr = {lr}", (lr, vl[grid.index(lr)]), textcoords="offset points",
                        xytext=(0, 30), ha="center", fontweight="bold",
                        arrowprops=dict(arrowstyle="->", color="#444444"))
    ax.set_xscale("log")
    ax.set_xticks(grid)
    ax.set_xticklabels([str(x) for x in grid])
    ax.set_xlabel("Learning rate (thang log)")
    ax.set_ylabel(f"Loss validation trung bình ({N_FOLDS}-fold CV)")
    ax.set_title("Chọn learning rate bằng Cross-Validation (★ = lr được chọn)", fontweight="bold")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    fig.savefig(duong_dan, dpi=200, transparent=True, bbox_inches="tight")
    if not HIEN_BIEU_DO:
        plt.close(fig)


def ve_so_sanh_lr(hist, lr_best, loss_ref, duong_dan):
    """Biểu đồ 5: (trái) đường cong Loss của TỪNG lr; (phải) Loss cuối theo lr.
    Đường nét đứt đen = Loss tối ưu của scikit-learn (mức thấp nhất có thể đạt được)."""
    grid = list(hist)
    cmap = plt.get_cmap("viridis")
    mau = {lr: cmap(i / (len(grid) - 1)) for i, lr in enumerate(grid)}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1.35, 1]})
    for lr in grid:
        h = hist[lr]
        a1.plot(np.arange(1, len(h) + 1), h, color=mau[lr], linewidth=3.2 if lr == lr_best else 1.4,
                alpha=1 if lr == lr_best else 0.85, zorder=5 if lr == lr_best else 2,
                label=f"lr = {lr}" + ("  ★ chọn" if lr == lr_best else ""))
    a1.axhline(loss_ref, color="#222222", linestyle="--", linewidth=1.4,
               label=f"scikit-learn (tối ưu) = {loss_ref:.4f}")
    a1.set_yscale("log")
    a1.set_xlabel("Epoch")
    a1.set_ylabel("Loss Train (thang log)")
    a1.set_title("Đường cong Loss theo từng lr (4 đặc trưng)", fontweight="bold")
    a1.grid(True, which="both", linestyle=":", alpha=0.5)
    a1.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))

    cuoi = [hist[lr][-1] for lr in grid]
    bars = a2.bar(range(len(grid)), cuoi, color=[mau[lr] for lr in grid],
                  edgecolor=["#222222" if lr == lr_best else "none" for lr in grid],
                  linewidth=2)
    for i, v in enumerate(cuoi):
        a2.text(i, v + 0.01, f"{v:.3f}", ha="center", va="bottom", fontsize=8.5,
                fontweight="bold" if grid[i] == lr_best else "normal")
    a2.axhline(loss_ref, color="#222222", linestyle="--", linewidth=1.4)
    a2.set_xticks(range(len(grid)))
    a2.set_xticklabels([str(lr) for lr in grid])
    a2.set_xlabel("Learning rate")
    a2.set_ylabel(f"Loss Train sau {len(hist[grid[0]])} epoch")
    a2.set_title("Loss cuối theo lr (càng gần nét đứt càng tốt)", fontweight="bold")
    a2.grid(True, axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(duong_dan, dpi=200, transparent=True, bbox_inches="tight")
    if not HIEN_BIEU_DO:
        plt.close(fig)


def ve_chi_so_danh_gia(m4, m2, duong_dan):
    """Biểu đồ 6: Precision / Recall / F1 của từng loài trên 30 mẫu Test (2 mô hình)."""
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5), sharey=True)
    mau_cot = {"Precision": "#4C78C8", "Recall": "#E39A2D", "F1-score": "#3FA36B"}
    for ax, m, ten in ((axs[0], m4, "4 đặc trưng"), (axs[1], m2, "2 đặc trưng cánh hoa")):
        x = np.arange(len(TEN_LOAI))
        for i, (nhan, v) in enumerate((("Precision", m["precision"]), ("Recall", m["recall"]),
                                       ("F1-score", m["f1"]))):
            thanh = ax.bar(x + (i - 1) * 0.26, v, 0.26, color=mau_cot[nhan], label=nhan,
                           edgecolor="white")
            for t, val in zip(thanh, v):
                ax.text(t.get_x() + t.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center",
                        va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(TEN_LOAI)
        ax.set_ylim(0, 1.18)
        ax.set_title(f"{ten}\nAccuracy = {m['accuracy'] * 100:.2f}%  |  Macro-F1 = {m['macro'][2]:.3f}",
                     fontweight="bold")
        ax.grid(True, axis="y", linestyle=":", alpha=0.6)
    axs[0].set_ylabel("Giá trị (0 → 1)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=10, frameon=False)
    fig.suptitle("Chỉ số đánh giá trên 30 mẫu Test", fontweight="bold", fontsize=13)
    fig.tight_layout(rect=[0, 0.06, 1, 1])
    fig.savefig(duong_dan, dpi=200, transparent=True, bbox_inches="tight")
    if not HIEN_BIEU_DO:
        plt.close(fig)


def ve_ma_tran_nham_lan(cm, duong_dan):
    """Biểu đồ 3: ma trận nhầm lẫn 3x3 trên 30 mẫu Test."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=cm.max() * 1.15)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=18,
                    fontweight="bold", color="white" if cm[i, j] > cm.max() / 2 else "#222222")
    ax.set_xticks(range(3))
    ax.set_yticks(range(3))
    ax.set_xticklabels(TEN_LOAI)
    ax.set_yticklabels(TEN_LOAI)
    ax.set_xlabel("Loài dự đoán")
    ax.set_ylabel("Loài thực tế")
    ax.set_title("Ma trận nhầm lẫn (30 mẫu Test, 4 đặc trưng)", fontweight="bold")
    fig.savefig(duong_dan, dpi=200, transparent=True, bbox_inches="tight")
    if not HIEN_BIEU_DO:
        plt.close(fig)


# ------------------------------ CHẠY CHÍNH ----------------------------------
if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "bezdekIris.data"

    # 1. Đọc dữ liệu 150 mẫu + thống kê mô tả bằng pandas describe()
    thong_ke_mo_ta(doc_du_lieu(path))
    X, y = load_iris_data(path)
    print(f"Đã đọc {X.shape[0]} mẫu, {X.shape[1]} đặc trưng, số mẫu mỗi loài: {np.bincount(y)}")

    # 2. Chia phân tầng 8:2
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    print(f"Train: {len(y_tr)} mẫu {np.bincount(y_tr)} | Test: {len(y_te)} mẫu {np.bincount(y_te)}")

    # 3. Chọn learning rate bằng CV trên Train (KHÔNG dùng Test)
    lr4, vl4, va4 = select_lr(X_tr, y_tr)
    lr2, vl2, va2 = select_lr(X_tr[:, 2:], y_tr)
    print(f"\n===== QUÉT LEARNING RATE ({N_FOLDS}-fold CV trên Train, {EPOCHS} epochs) =====")
    print(f"{'lr':>7}{'Loss(4F)':>10}{'Acc(4F)':>9}{'Loss(2F)':>10}{'Acc(2F)':>9}")
    for i, lr in enumerate(LR_GRID):
        c4 = " <-- chọn" if lr == lr4 else ""
        c2 = " <-- chọn" if lr == lr2 else ""
        print(f"{lr:>7}{vl4[i]:>10.4f}{va4[i]:>9.3f}{vl2[i]:>10.4f}{va2[i]:>9.3f}"
              f"{'  [4F]' + c4 if c4 else ''}{'  [2F]' + c2 if c2 else ''}")
    print(f"=> lr tốt nhất: 4 đặc trưng = {lr4} | 2 đặc trưng = {lr2}")

    # 4. Chuẩn hóa (fit trên Train) + huấn luyện lại trên toàn bộ 120 mẫu Train với lr đã chọn
    sc4, sc2 = fit_scaler(X_tr), fit_scaler(X_tr[:, 2:])
    Xtr4, Xte4 = add_bias(transform(X_tr, sc4)), add_bias(transform(X_te, sc4))
    Xtr2, Xte2 = add_bias(transform(X_tr[:, 2:], sc2)), add_bias(transform(X_te[:, 2:], sc2))
    Y_tr = one_hot(y_tr)
    print(f"\nX_bias (Train): {Xtr4.shape} | Y one-hot: {Y_tr.shape}")
    W4, h4 = train_softmax(Xtr4, Y_tr, lr4)
    W2, h2 = train_softmax(Xtr2, Y_tr, lr2)

    # 5. Bảng hội tụ
    print("\n===== BẢNG HỘI TỤ (Loss) =====")
    print(f"{'Epoch':>6}{'4 đặc trưng':>16}{'2 đặc trưng':>16}")
    for e in (1, 50, 100, 150, 200, 250, 300):
        print(f"{e:>6}{h4[e - 1]:>16.4f}{h2[e - 1]:>16.4f}")
    giam = (h4[0] - h4[-1]) / h4[0] * 100
    tang = int((np.diff(h4) > 1e-12).sum())
    print(f"Mô hình 4 đặc trưng giảm {giam:.1f}% sai số so với lúc W = 0 | số epoch Loss tăng: {tang}")

    # 6. Đánh giá trên 30 mẫu Test (chỉ chạy 1 lần, sau khi đã chốt lr)
    pred4, pred2 = predict(Xte4, W4), predict(Xte2, W2)
    acc4, acc2 = (pred4 == y_te).mean(), (pred2 == y_te).mean()
    print("\n===== ĐÁNH GIÁ TRÊN 30 MẪU TEST =====")
    print(f"4 đặc trưng: Accuracy = {acc4 * 100:.2f}% ({(pred4 == y_te).sum()}/30)")
    print(f"2 đặc trưng: Accuracy = {acc2 * 100:.2f}% ({(pred2 == y_te).sum()}/30)")

    cm = confusion_matrix(y_te, pred4)
    print("\nMa trận nhầm lẫn (4 đặc trưng; hàng = thực tế, cột = dự đoán):")
    print(cm)
    cm2 = confusion_matrix(y_te, pred2)
    print("\nMa trận nhầm lẫn (2 đặc trưng; hàng = thực tế, cột = dự đoán):")
    print(cm2)

    # 6b. Precision, Recall, F1 trên tập Test (tính từ ma trận nhầm lẫn, tự cài đặt bằng NumPy)
    print("\n===== PRECISION / RECALL / F1 TRÊN 30 MẪU TEST =====")
    m4, m2 = tinh_chi_so(cm), tinh_chi_so(cm2)
    in_chi_so("4 đặc trưng", m4)
    in_chi_so("2 đặc trưng", m2)
    # kiểm tra chéo với scikit-learn: kết quả tự tính phải trùng khớp
    khop = True
    for m, pred in ((m4, pred4), (m2, pred2)):
        p, r, f, _ = precision_recall_fscore_support(y_te, pred, labels=[0, 1, 2], zero_division=0)
        khop &= bool(np.allclose(p, m["precision"]) and np.allclose(r, m["recall"]) and np.allclose(f, m["f1"]))
    print(f"\nĐối chiếu sklearn.metrics.precision_recall_fscore_support: {'KHỚP' if khop else 'KHÔNG KHỚP'}")

    # 7. Đối chiếu với scikit-learn (cùng dữ liệu đã chuẩn hóa, cùng Train/Test)
    print("\n===== ĐỐI CHIẾU VỚI scikit-learn (LogisticRegression, không regularization) =====")
    loss_ref4 = None
    for ten, Xa, Xb_, lr_, W_, h_ in (("4 đặc trưng", Xtr4, Xte4, lr4, W4, h4),
                                      ("2 đặc trưng", Xtr2, Xte2, lr2, W2, h2)):
        clf, Ptr_sk, Pte_sk = sklearn_reference(Xa, y_tr, Xb_)
        W_dai, h_dai = train_softmax(Xa, Y_tr, lr_, EPOCHS_DAI)
        Pte_dai = predict_proba(Xb_, W_dai)
        Pte_gd = predict_proba(Xb_, W_)
        loss_sk = compute_loss(Ptr_sk, Y_tr)
        if ten.startswith("4"):
            loss_ref4 = loss_sk
        print(f"\n--- {ten} (lr = {lr_}) ---")
        print(f"{'Mô hình':<26}{'Loss Train':>11}{'Acc Test':>10}{'Trùng dự đoán sk':>18}{'TB |ΔP| vs sk':>15}")
        for nhan, ls, P in ((f"GD của bạn, {EPOCHS} epoch", h_[-1], Pte_gd),
                            (f"GD của bạn, {EPOCHS_DAI} epoch", h_dai[-1], Pte_dai),
                            ("scikit-learn (lbfgs)", loss_sk, Pte_sk)):
            acc_ = (P.argmax(axis=1) == y_te).mean()
            khop = (P.argmax(axis=1) == Pte_sk.argmax(axis=1)).mean()
            dp = np.abs(P - Pte_sk).mean()
            print(f"{nhan:<26}{ls:>11.4f}{acc_ * 100:>9.2f}%{khop * 100:>17.1f}%{dp:>15.4f}")

    # 8. Vector xác suất cho 3 mẫu đại diện (mô hình 2 đặc trưng)
    print("\n===== VECTOR XÁC SUẤT 3 LOÀI (mô hình 2 đặc trưng) =====")
    for ten, mau in (("Setosa", [1.4, 0.2]), ("Versicolor", [4.5, 1.5]), ("Virginica", [6.0, 2.5])):
        p = predict_proba(add_bias(transform(np.array([mau]), sc2)), W2)[0]
        print(f"Mẫu {ten} {mau}: P = {np.round(p * 100, 1)} => {TEN_LOAI[p.argmax()]} (nhãn {p.argmax()})")

    # 9. Xuất 6 biểu đồ PNG nền trong suốt
    hist_lr = {lr: train_softmax(Xtr4, Y_tr, lr)[1] for lr in LR_GRID}   # Loss Train của từng lr (4 đặc trưng)
    ve_vung_quyet_dinh(W2, sc2, X_tr[:, 2:], y_tr, X_te[:, 2:], y_te, "softmax_150_chart1_regions.png")
    ve_duong_cong_loss(h4, h2, lr4, lr2, "softmax_150_chart2_loss.png")
    ve_ma_tran_nham_lan(cm, "softmax_150_chart3_cm.png")
    ve_quet_lr(LR_GRID, vl4, vl2, lr4, lr2, "softmax_150_chart4_lr.png")
    ve_so_sanh_lr(hist_lr, lr4, loss_ref4, "softmax_150_chart5_lr_curves.png")
    ve_chi_so_danh_gia(m4, m2, "softmax_150_chart6_metrics.png")
    print("\nĐã lưu: chart1_regions, chart2_loss, chart3_cm, chart4_lr, chart5_lr_curves, chart6_metrics (.png)")

    # 10. Hiện biểu đồ trên màn hình (đóng các cửa sổ để chương trình kết thúc)
    if HIEN_BIEU_DO:
        plt.show()