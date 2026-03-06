import numpy as np
import os
from scipy.spatial import distance
import matplotlib.pyplot as plt

from part1 import load_images, compute_lda
from part2 import knn_predict, compute_accuracy, save_accuracy_result
#, compute_pca, compute_lda

# 1. RBF 核函數 & Kernel 矩陣計算（含中心化）
def linear_kernel(X1, X2):
    return np.dot(X1, X2.T)

def rbf_kernel(X1, X2, gamma=1e-5):
    sq_dists = np.sum(X1**2, axis=1, keepdims=True) + \
               np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T)
    return np.exp(-gamma * sq_dists)

def poly_kernel(X1, X2, degree=5, coef=1):
    return (np.dot(X1, X2.T) + coef) ** degree


 # 計算 kernel 矩陣 K（Gram matrix）
def center_kernel_matrix(K):
    N = K.shape[0]
    one_n = np.ones((N, N)) / N
    return K - one_n @ K - K @ one_n + one_n @ K @ one_n

# 2. Kernel PCA 主成分投影
def kernel_pca(K_train_centered, num_components):
    eigvals, eigvecs = np.linalg.eigh(K_train_centered)
    top_eigvecs = eigvecs[:, -num_components:]
    top_eigvals = eigvals[-num_components:]
    return top_eigvecs, top_eigvals  # 每列是 1 個樣本的低維表徵

# 3. 測試資料投影（到 kernel 主成分空間）
def project_kernel(X_train, X_test, gamma, eigvecs, eigvals):
    K_test = rbf_kernel(X_test, X_train, gamma)
    N = X_train.shape[0]
    one_n = np.ones((N, N)) / N
    K_train = rbf_kernel(X_train, X_train, gamma)
    K_train_centered = center_kernel_matrix(K_train)
    K_test_centered = K_test - np.mean(K_train, axis=0) - np.mean(K_test, axis=1, keepdims=True) + np.mean(K_train)
    
    # 依據 kernelPCA 原理轉換
    projection = np.dot(K_test_centered, eigvecs / np.sqrt(eigvals + 1e-10))
    return projection


# 投影可視化
def visualize_projection(X_proj, y, title, save_path):
    plt.figure(figsize=(8, 6))
    for label in np.unique(y):
        idx = y == label
        plt.scatter(X_proj[idx, 0], X_proj[idx, 1], label=f"Class {label}", s=20)
    plt.title(title)
    plt.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


# 4. 整合訓練與測試流程（Kernel PCA）
def run_kernel_pca_classification(X_train, y_train, X_test, y_test, gamma, kernel_name, num_components=25, method='KernelPCA'):
    if kernel_name == 'linear':
        K_train = linear_kernel(X_train, X_train)
    elif kernel_name == 'rbf':
        K_train = rbf_kernel(X_train, X_train, gamma)
    elif kernel_name == 'poly':
        K_train = poly_kernel(X_train, X_train, degree=3, coef=1)
    else:
        raise ValueError("Unsupported kernel")

    K_train_centered = center_kernel_matrix(K_train)
    
    eigvecs, eigvals = kernel_pca(K_train_centered, num_components)
    proj_train = np.dot(K_train_centered, eigvecs / np.sqrt(eigvals + 1e-10))

    if kernel_name == 'linear':
        K_test = linear_kernel(X_test, X_train)
    elif kernel_name == 'rbf':
        K_test = rbf_kernel(X_test, X_train, gamma)
    elif kernel_name == 'poly':
        K_test = poly_kernel(X_test, X_train, degree=3, coef=1)
    else:
        raise ValueError("Unsupported kernel")
    N = K_train.shape[0]
    one_n = np.ones((N, N)) / N
    K_test_centered = K_test - K_test @ one_n - np.mean(K_train, axis=0) + np.mean(K_train)

    proj_test = np.dot(K_test_centered, eigvecs / np.sqrt(eigvals + 1e-10))

    y_pred = knn_predict(proj_train, y_train, proj_test)
    acc = compute_accuracy(y_test, y_pred)
    save_accuracy_result(acc, method,  save_path='results/part3')
    print(f"[{method}: {kernel_name}] Accuracy: {acc:.4f}")

    if proj_train.shape[1] >= 2:
        visualize_projection(proj_train[:, :2], y_train, f"{method} - {kernel_name} 2D Projection (γ={gamma})", f"results/{method}-{kernel_name}_projection.png")


# 5. Kernel LDA（在 kernel PCA 空間中執行）
def run_kernel_lda_classification(X_train, y_train, X_test, y_test, gamma, kernel_name, pca_components=25, lda_components=14, method='KernelPCA_LDA'):
    # Kernel PCA
    if kernel_name == 'linear':
        K_train = linear_kernel(X_train, X_train)
    elif kernel_name == 'rbf':
        K_train = rbf_kernel(X_train, X_train, gamma)
    elif kernel_name == 'poly':
        K_train = poly_kernel(X_train, X_train, degree=3, coef=1)
    else:
        raise ValueError("Unsupported kernel")

    K_train_centered = center_kernel_matrix(K_train)
    eigvecs, eigvals = kernel_pca(K_train_centered, pca_components)
    proj_train = np.dot(K_train_centered, eigvecs / np.sqrt(eigvals + 1e-10))

    # LDA
    lda_vecs = compute_lda(proj_train, y_train, lda_components)

    # 測試資料投影
    if kernel_name == 'linear':
        K_test = linear_kernel(X_test, X_train)
    elif kernel_name == 'rbf':
        K_test = rbf_kernel(X_test, X_train, gamma)
    elif kernel_name == 'poly':
        K_test = poly_kernel(X_test, X_train, degree=3, coef=1)
    else:
        raise ValueError("Unsupported kernel")
    N = K_train.shape[0]
    one_n = np.ones((N, N)) / N
    K_test_centered = K_test - K_test @ one_n - np.mean(K_train, axis=0) + np.mean(K_train)
    proj_test = np.dot(K_test_centered, eigvecs / np.sqrt(eigvals + 1e-10))

    # LDA 投影
    proj_train_lda = np.dot(proj_train, lda_vecs.T)
    proj_test_lda = np.dot(proj_test, lda_vecs.T)

    y_pred = knn_predict(proj_train_lda, y_train, proj_test_lda)
    acc = compute_accuracy(y_test, y_pred)
    save_accuracy_result(acc, method)
    print(f"[{method}: {kernel_name}] Accuracy: {acc:.4f}")

    if proj_train.shape[1] >= 2:
        visualize_projection(proj_train[:, :2], y_train, f"{method} - {kernel_name} 2D Projection (γ={gamma})", f"results/{method}-{kernel_name}_projection.png")



if __name__ == '__main__':
    # 資料準備
    X_train, y_train, img_shape, label_map = load_images("/data/chingyuwang/ML/HW7/I.Kernel Eigenfaces/Yale_Face_Database/Training")
    X_test, y_test, _, _ = load_images("/data/chingyuwang/ML/HW7/I.Kernel Eigenfaces/Yale_Face_Database/Testing")

    # 參數設定
    gamma = 1e-5
    #gamma = 1 / X_train.shape[1]
    #3,5,7 ,9,1

    # Kernel PCA 辨識
    for kernel_name in ['linear', 'rbf', 'poly']:
        run_kernel_pca_classification(X_train, y_train, X_test, y_test, gamma, kernel_name, num_components=25, method='KernelPCA')

    # Kernel PCA + LDA 辨識
    for kernel_name in ['linear', 'rbf', 'poly']:
        run_kernel_lda_classification(X_train, y_train, X_test, y_test, gamma, kernel_name, pca_components=25, lda_components=14, method='KernelPCA_LDA')

