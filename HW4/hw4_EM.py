import numpy as np
import scipy
import matplotlib.pyplot as plt


def load_data(image_file, label_file):
    with open(label_file, 'rb') as label:
        label.read(8)   #跳過前8個bytes的header
        labels = np.frombuffer(label.read(), dtype=np.uint8)
        #讀取二進制檔案並轉換為NumPy數值陣列
    with open(image_file, 'rb') as img:
        img.read(16)    #跳過前16個bytes
        images = np.frombuffer(img.read(), dtype=np.uint8)
        images = images.reshape(-1,28*28)   #X.shape = (60000, 28, 28) -> (60000, 784)
    
    return (images >= 128).astype(int), labels # ≥ 128 → 1，否為 0. Bernoulli 

## prior
def initialize_parameters(K, D):
    # pi每群被選到的機率，先設每群機率一樣大
    # p_{k,j}每群每個pixel為1的機率，是Bernoulli裡的機率參數
    pi = np.full(K, 1/K)
    p = np.random.rand(K, D) * 0.5 + 0.25  # 每個 pixel 的機率初始化在 0.25 ~ 0.75
    return pi, p

def e_step(X ,pi , p): #X這裡已經binarize
    # Bernoulli likelihood # p(k|x)= ∏ [ p^x * (1-p)^1-x ]
    #posterior =  log p(x|k) = ∑ x(logp)+ (1-x)(log(1-p)) + log(pi)
    log_prob = X @ np.log(p.T + 1e-10) + (1-X) @ np.log(1 - p.T + 1e-10) + np.log(pi + 1e-10)
    log_prob -= log_prob.max(axis=1, keepdims=True) # 防止數值太大而爆炸 overflow
    w = np.exp(log_prob) # 從log轉回機率 w[i, k]   # w.shape = (N, K)
    w /= w.sum(axis=1, keepdims=True)   #每一列是該筆資料屬於各群k的機率  
    return w    

def m_step(X, w):
    pi = w.sum(axis=0) /  len(X)
    p = (w.T @ X) / w.sum(axis=0)[:, None]
    return pi, p

def em(X, K, max_iter, tol):
    N, D = X.shape
    pi, p = initialize_parameters(K, D)#每群先驗機率pi_k, 每群第j個像素為 1 的機率 p_{k,j}

    for i in range(max_iter):
        w = e_step(X, pi, p)   #每個樣本屬於哪個類別的機率
        pi_new, p_new = m_step(X, w) 

        diff = np.abs(p_new - p).mean()

        # 每次迭代時顯示未對應分群圖像
        print(f"\n=== Unlabeled Cluster Visualization after Iteration {i+1} ===")
        for k in range(10):
            print(f"Class {k}:")
            img = (p_new[k] >= 0.5).astype(int).reshape(28, 28)
            for row in img:
                print("".join(str(px) for px in row))
            print()
        print(f"No. of Iteration: {i+1}, Difference: {diff}\n")

        if diff < tol:
            break

        pi, p = pi_new, p_new

    return w, pi, p

def label(w, true_labels):  # 哪個 cluster 編號（EM 分的）最有可能代表哪個實際數字（MNIST 的 label）
    pred_cluster = w.argmax(axis=1)
    cluster_to_digit = {}
    used_digits = set() #記錄已被分配過的 digit，避免重複

    for k in range(10): #找每個類別k最常出現的真實數字
        mask = (pred_cluster == k)
        if np.sum(mask) == 0:   #如果k類群沒有資料，標-1
            cluster_to_digit[k] = -1

        counts = np.bincount(true_labels[mask], minlength=10)
        sorted_digits = counts.argsort()[::-1]

        for d in sorted_digits:
            if d not in used_digits:
                cluster_to_digit[k] = d
                used_digits.add(d)
                break
        else:
            cluster_to_digit[k] = np.bincount(true_labels[mask]).argmax() #每個位置的數值代表每個位置數字出現次數，然後取最大
    
    predicted_digits = np.array([cluster_to_digit[k] for k in pred_cluster])
    
    print("Cluster → Digit mapping (no duplication):")
    for k in range(10):
        print(f"Cluster {k} → Digit {cluster_to_digit[k]}")

    return predicted_digits, cluster_to_digit


def generate_imagination(p):
    print("\n=== Labeled Cluster Visualization ===")
    for k in range(10):
        print(f"Labeled Class {k}:")
        img = (p[k] >= 0.5).astype(int).reshape(28, 28)
        for row in img:
            print("".join(str(px) for px in row))
        print()

def compute_confusion_matrix(true_label, pred_label, target_digit):
    tp = np.sum((true_label == target_digit) & (pred_label == target_digit))    # TP
    tn = np.sum((true_label != target_digit) & (pred_label != target_digit))    # TN
    fp = np.sum((true_label != target_digit) & (pred_label == target_digit))    # FP
    fn = np.sum((true_label == target_digit) & (pred_label != target_digit))    # FN
    
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0    # TP/ (TP+FN)
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0    # TN/ (TN+FP)

    print(f"Confusion Matrix for digit {target_digit}:")
    print(f"   	 Predict number {target_digit}	 Predict not number {target_digit} ")
    print(f"Is number    {target_digit}:    {tp}	     {fn}")
    print(f"Isn't number {target_digit}:    {fp}	     {tn}")
    print(f"Sensitivity:, {sens:.4f},    Specificity:, {spec:.4f}\n")


if __name__ == "__main__":
    #step1 upload data(X:60000x 784，Y: label)
    X, Y = load_data('./train-images.idx3-ubyte_', './train-labels.idx1-ubyte_')
    print("X.shape =", X.shape)
    #step2 : 對 X 做 binarize（灰階值 > 0.5 → 1，否則 0）
    #step3 : EM 演算法， 是Bernoulli 混合模型，K=10類
    w, pi, p = em(X, K=10, max_iter=20, tol= 1e-4)
    # 初始化 pi_k 和 p_{k,j}，第k類的第j個pixel=1的機率
    # 重複E/M step直到收斂
    y_pred, cluster_to_digit = label(w, Y)

    error_rate = np.mean(y_pred != Y)
    print(f"Total error rate: {error_rate:.4f}\n")

    #step4 : 計算 Confusion Matrix
    for digit in range(10):
        compute_confusion_matrix(Y, y_pred, digit)

    #step5 : 印每群的 pixel 估計圖（28×28）
    generate_imagination(p)


