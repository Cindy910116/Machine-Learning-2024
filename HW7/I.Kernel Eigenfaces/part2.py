import numpy as np
import os
from scipy.spatial import distance

from part1 import load_images, compute_pca, compute_lda

# 1. KNN 分類器（K = 1）
def knn_predict(X_train, y_train, X_test, k=1):
    y_pred = []
    for x in X_test:
        dists = np.linalg.norm(X_train - x, axis=1)
        nearest_indices = np.argsort(dists)[:k]
        nearest_labels = y_train[nearest_indices]
        counts = np.bincount(nearest_labels)
        y_pred.append(np.argmax(counts))
    return np.array(y_pred)


# 2. 評估函式
def compute_accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

def save_accuracy_result(acc, method, save_path='results'):
    os.makedirs(save_path, exist_ok=True)
    with open(os.path.join(save_path, f"{method}_accuracy.txt"), 'w') as f:
        f.write(f"{method} Accuracy: {acc:.4f}\n")


# 3. 主流程：PCA / PCA+LDA 辨識與儲存結果
def run_pca_classification(X_train, y_train, X_test, y_test, mean_face, eigenfaces, dim, method_name):
    # 投影到前 dim 維
    proj_train = np.dot(X_train - mean_face, eigenfaces[:dim].T)
    proj_test = np.dot(X_test - mean_face, eigenfaces[:dim].T)
    
    # KNN 預測
    y_pred = knn_predict(proj_train, y_train, proj_test)
    acc = compute_accuracy(y_test, y_pred)

    # 儲存結果
    save_accuracy_result(acc, method=method_name)
    print(f"[{method_name}] Accuracy: {acc:.4f}")

def run_lda_classification(X_train, y_train, X_test, y_test, mean_face, eigenfaces, lda_vectors, dim, method_name):
    # PCA 投影
    X_train_pca = np.dot(X_train - mean_face, eigenfaces[:dim].T)
    X_test_pca = np.dot(X_test - mean_face, eigenfaces[:dim].T)

    # LDA 再投影（降至 c-1 維）
    proj_train = np.dot(X_train_pca, lda_vectors.T)
    proj_test = np.dot(X_test_pca, lda_vectors.T)

    # KNN 預測
    y_pred = knn_predict(proj_train, y_train, proj_test)
    acc = compute_accuracy(y_test, y_pred)

    # 儲存結果
    save_accuracy_result(acc, method=method_name)
    print(f"[{method_name}] Accuracy: {acc:.4f}")

if __name__== '__main__':
    # Step 1: 載入資料
    X_train, y_train, img_shape, label_map = load_images("/data/chingyuwang/ML/HW7/Yale_Face_Database/Training")
    X_test, y_test, _, _ = load_images("/data/chingyuwang/ML/HW7/Yale_Face_Database/Testing")

    # Step 2: PCA
    eigenfaces, mean_face = compute_pca(X_train, num_components=100)  # 保留較多維度做 PCA+LDA
    run_pca_classification(X_train, y_train, X_test, y_test, mean_face, eigenfaces, dim=25, method_name="PCA")

    # Step 3: LDA（先 PCA 再 LDA）
    X_train_pca = np.dot(X_train - mean_face, eigenfaces[:25].T)
    fisherfaces = compute_lda(X_train_pca, y_train, num_components=14)  # c=15 類最多有 c-1 個方向
    run_lda_classification(X_train, y_train, X_test, y_test, mean_face, eigenfaces, fisherfaces, dim=25, method_name="PCA_LDA")
