# part1
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt
from collections import defaultdict

# === 1. 載入圖像資料並轉為向量格式 ===
def load_images(folder_path, img_size=(100, 100), normalize=True):
    X = []          # save 影像向量
    y = []          # save 對應的 label（subject num）
    label_map = {}  # 將 subject01、subject02 映射成數值
    label_id = 0
    for filename in sorted(os.listdir(folder_path)):
        if filename.endswith('.pgm'):
            img_path = os.path.join(folder_path, filename)
            img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            img = cv2.resize(img, img_size)
            img_flat = img.flatten().astype(np.float32) #normalize
            # 做 normalization（zero-mean & unit-std）
            if normalize:
                img_flat = (img_flat - np.mean(img_flat)) / (np.std(img_flat) + 1e-8)   #normalize
            X.append(img_flat)
            # 依檔名取出 subject，例如 "subject01"
            subject = filename.split('.')[0]   # e.g., subject01
            if subject not in label_map:
                label_map[subject] = label_id
                label_id += 1
            y.append(label_map[subject])
    return np.array(X), np.array(y), img_size, label_map


# === 2. 計算 PCA（Eigenfaces） ===
def compute_pca(X, num_components):
    mean_face = np.mean(X, axis=0)  # 計算平均臉（mean vector）
    X_centered = X - mean_face      # 所有圖像減去平均臉
    cov_matrix = np.dot(X_centered, X_centered.T)   # 計算cov矩陣（低維版）
    eigvals, eigvecs = np.linalg.eigh(cov_matrix)   # 做 eigen decomposition，取得特徵向量與特徵值
    eigvecs = np.dot(X_centered.T, eigvecs.T).T     # 投影回原始空間，取得真正的 eigenfaces
    eigvecs = eigvecs / np.linalg.norm(eigvecs, axis=1, keepdims=True)  # 正規化每個特徵向量
    top_eigvecs = eigvecs[::-1][:num_components]    # 取前幾大 eigenvalues 的向量
    return top_eigvecs, mean_face

# === 3. 將多張臉圖組合成一張網格圖並儲存 (前 N 個 Eigenfaces) ===
def save_faces(vectors, img_shape, title, save_path, rows=5, cols=5):
    assert vectors.shape[1] == img_shape[0] * img_shape[1], "Vector dimension does not match image shape"
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2))

    total_slots = rows * cols
    available = vectors.shape[0]
    for i, ax in enumerate(axes.flat):

        if i < available:
            face = vectors[i].reshape(img_shape)
            ax.imshow(face, cmap='gray')
        else:
            ax.imshow(np.ones(img_shape) * 0.5, cmap='gray')  # 顯示灰底
            ax.text(0.5, 0.5, "N/A", fontsize=12, color='white',
                    ha='center', va='center', transform=ax.transAxes)
        ax.axis('off')
    plt.suptitle(title)
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
    print("save!!!")

# === 4. 隨機選出數張圖像進行 PCA 重建，並與原圖並排顯示 ===
def save_reconstructed_images(X, eigvecs, mean_face, img_shape, save_path, num_images=10):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    idx = np.random.choice(len(X), size=num_images, replace=False)
    fig, axes = plt.subplots(num_images, 2, figsize=(4, 2 * num_images))
    for i, img_idx in enumerate(idx):
        original = X[img_idx]
        coeffs = np.dot(eigvecs, original - mean_face)          # 投影係數
        reconstruction = np.dot(coeffs, eigvecs) + mean_face    # 反投影還原

        axes[i, 0].imshow(original.reshape(img_shape), cmap='gray')
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')

        axes[i, 1].imshow(reconstruction.reshape(img_shape), cmap='gray')
        axes[i, 1].set_title('Reconstructed')
        axes[i, 1].axis('off')

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()



# === 5. LDA，用於計算 Fisherfaces（需先做 PCA） ===
def compute_lda(X_pca, y, num_components):
    class_labels = np.unique(y)
    num_components = min(num_components, len(class_labels) - 1)
    mean_total = np.mean(X_pca, axis=0)
    Sw = np.zeros((X_pca.shape[1], X_pca.shape[1])) # 類內散佈矩陣
    Sb = np.zeros((X_pca.shape[1], X_pca.shape[1])) # 類間散佈矩陣
    
    for c in class_labels:
        X_c = X_pca[y == c]
        mean_c = np.mean(X_c, axis=0)
        Sw += np.dot((X_c - mean_c).T, (X_c - mean_c))  # 類內變異
        n_c = X_c.shape[0]
        mean_diff = (mean_c - mean_total).reshape(-1, 1)
        Sb += n_c * np.dot(mean_diff, mean_diff.T)      # 類間變異

    eigvals, eigvecs = np.linalg.eig(np.linalg.pinv(Sw).dot(Sb))    # 解廣義特徵值問題
    sorted_indices = np.argsort(-eigvals.real)                      # 按照 eigenvalue 排序
    top_eigvecs = eigvecs[:, sorted_indices[:num_components]].real
    return top_eigvecs.T  # 每一列是一個 fisherface


if __name__ == '__main__':
    X_train, y_train, img_shape, label_map = load_images('Yale_Face_Database/Training')
    X_test, y_test, _, _ = load_images('Yale_Face_Database/Testing')
    
    # 1. 計算 PCA 主成分（Eigenfaces）
    eigenfaces, mean_face = compute_pca(X_train, num_components=25)
    #save_faces(eigenfaces, img_shape, "Top 25 Eigenfaces", "results/eigenfaces_grid.png")

    # 2. 重建圖像並與原圖比較
    #save_reconstructed_images(X_train, eigenfaces, mean_face, img_shape, "results/part1/reconstruction_grid.png")# 重建並儲存 10 張圖片

    # 3. 將圖像投影到 PCA 子空間
    X_centered = X_train - mean_face
    X_pca = np.dot(X_centered, eigenfaces.T)

    # 4. 計算 LDA（Fisherfaces）
    fisherfaces = compute_lda(X_pca, y_train, num_components=25)

    # 5. 為了能視覺化，要將 Fisherfaces 投影回原圖空間
    fisherfaces_projected = np.dot(fisherfaces, eigenfaces)  # shape: (25, D)
    save_faces(fisherfaces_projected, img_shape, "Top 25 Fisherfaces", "results/fisherfaces_grid.png")

    save_reconstructed_images(X_train, eigenfaces, mean_face, img_shape, "results/part1/reconstruction_lda_grid.png")# 重建並儲存 10 張圖片
