import numpy as np
import scipy
import matplotlib.pyplot as plt
from hw3_124 import generate_normal_point

def generate_data(n, mx1, vx1, my1, vy1, mx2, vx2, my2, vy2):
    X = []
    Y = []

    #用 mu1,var1生成一群資料(x, y) ,label=0
    for _ in range(n):
        x = generate_normal_point(mx1, vx1)
        y = generate_normal_point(my1, vy1)
        X.append([x, y])
        Y.append(0)

    #用 mu2,var2生成一群資料(x, y) ,label=1
    for _ in range(n):
        x = generate_normal_point(mx2, vx2)
        y = generate_normal_point(my2, vy2)
        X.append([x, y])
        Y.append(1)

    return np.array(X), np.array(Y)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# y^ = Xw
def predict(X, w): 
    z = np.dot(X, w)
    return sigmoid(z)

def add_bias(X):
    # 增加 bias 項：在 X 前加一列常數 1
    return np.hstack([np.ones((X.shape[0], 1)), X])

def compute_confusion_matrix(y_true, y_pred):
    y_pred_label = (y_pred >= 0.5).astype(int)  # >0.5就label=1 <0.5->0
    tp = np.sum((y_true == 1) & (y_pred_label == 1))    # TP
    tn = np.sum((y_true == 0) & (y_pred_label == 0))    # TN
    fp = np.sum((y_true == 0) & (y_pred_label == 1))    # FP
    fn = np.sum((y_true == 1) & (y_pred_label == 0))    # FN
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0    # TP/ (TP+FN)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0    # TN/ (TN+FP)
    return tp, tn, fp, fn, sensitivity, specificity

## Gradient Descent Training
def train_logistic_gd(X, y, lr=0.01, max_iter=1000, tol=1e-6):
    X = add_bias(X)
    w = np.zeros(X.shape[1])
    
    for i in range(max_iter):
        y_pred = predict(X, w)
        grad = np.dot(X.T, (y_pred - y)) / X.shape[0] #loss 對w的一階導數
        w_new = w - lr * grad

        if np.linalg.norm(w_new - w) < tol:
            break
        w = w_new

    return w

## Newton's Method Training
def train_logistic_newton(X, y, max_iter=100, tol=1e-6):
    X = add_bias(X)
    w = np.zeros(X.shape[1])
    # J(x) = - sigma[y^* logy^ + (1-y^)log(1-y^)]
    for i in range(max_iter):
        y_pred = predict(X, w)
        R = np.diag(y_pred * (1 - y_pred))  # 對角矩陣Ｒ= y(1-y)
        grad = np.dot(X.T, y_pred - y)
        H = np.dot(X.T, np.dot(R, X))       # 二階導數（Hessian）H = X^T R X

        try:
            delta = np.linalg.solve(H, grad)    
        except np.linalg.LinAlgError:   # 如果發生錯誤就用gradient
            print("Hessian is singular. Switching to gradient descent.")
            return train_logistic_gd(X[:, 1:], y)  # 用原始X，去除bias項，重訓

        w_new = w - delta
        if np.linalg.norm(w_new - w) < tol:
            break
        w = w_new

    return w


def plot_result(X, Y, w, title):
    plt.figure(figsize=(6, 6))
    plt.scatter(X[Y==0][:, 0], X[Y==0][:, 1], color='red', label='Class 0')
    plt.scatter(X[Y==1][:, 0], X[Y==1][:, 1], color='blue', label='Class 1')
    # 畫 decision boundary
    
    if w is not None and w[2] != 0 and w.shape[0] == 3:
        x_vals = np.linspace(np.min(X[:, 0]), np.max(X[:, 0]), 100)
        y_vals = -(w[0] + w[1] * x_vals) / w[2] #logistic regression: w_0 + w_1x + w_2y = 0
        plt.plot(x_vals, y_vals, 'k--', label='Decision Boundary')
    
    plt.title(title)
    plt.xlabel("x")
    plt.ylabel("y")
    #plt.xlim(-4, 8)   # x 軸範圍
    #plt.ylim(-3, 8)  # y 軸範圍
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{title}.png")
    plt.show()

if __name__ == "__main__":
    X, Y = generate_data(        #二維 兩群資料 D1 → label = 0，D2 → label = 1
        n=50,
        mx1=1, my1=1, vx1=2, vy1=2,
        mx2=3, my2=3, vx2=4, vy2=4
    )
    # 畫出 Ground Truth
    plot_result(X, Y, w=None, title="Ground Truth2")

    # 訓練兩種模型
    w_gd = train_logistic_gd(X, Y)
    w_newton = train_logistic_newton(X, Y)

    # 預測
    y_pred_gd = predict(add_bias(X), w_gd)
    y_pred_nt = predict(add_bias(X), w_newton)

    # 混淆矩陣與指標tp, tn, fp, fn
    tp_gd, tn_gd, fp_gd, fn_gd, sens_gd, spec_gd = compute_confusion_matrix(Y, y_pred_gd)
    tp_nt, tn_nt, fp_nt, fn_nt, sens_nt, spec_nt = compute_confusion_matrix(Y, y_pred_nt)

    print("=== Gradient Descent ===")
    print("w:", w_gd)
    print("   	   Predict cluster 1	Predict cluster 2 ")
    print(f"Is cluster1  {tp_gd}	,   {fn_gd}")
    print(f"Is cluster2  {fp_gd}	,   {tn_gd}")
    print("GD sensitivity:", sens_gd, "specificity:", spec_gd)

    print("\n=== Newton's Method ===")
    print("w:", w_newton)
    print("   	   Predict cluster 1	Predict cluster 2 ")
    print(f"Is cluster1  {tp_nt}	,   {fn_nt}")
    print(f"Is cluster2  {fp_nt}	,   {tn_nt}")
    print("Newton sensitivity:", sens_nt, "specificity:", spec_nt)

    # 繪圖
    plot_result(X, Y, w_gd, "Prediction Result2: Gradient Descent")
    plot_result(X, Y, w_newton, "Prediction Result2: Newton's Method")
    