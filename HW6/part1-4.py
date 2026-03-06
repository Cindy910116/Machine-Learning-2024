import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import imageio
from scipy.spatial.distance import cdist

# load image + prerocess: 將每個像素當作一筆資料點，回傳像素座標與 RGB
def load_image_data(image_path):
    image = Image.open(image_path).convert("RGB") # 用 PIL 開啟影像並轉為 RGB
    img_array = np.array(image)    # image -> numpy 陣列，shape:(H, W, 3)
    h, w, _ = img_array.shape
    coords = np.array([[i, j] for i in range(h) for j in range(w)]) # 每個像素的位置 (i, j) 當作空間座標資訊，展平成 (h*w, 2) 的陣列
    colors = img_array.reshape(-1, 3)   # -> (h*w, 2)
    return coords, colors

# 建立 kernel：空間 + 顏色的雙 RBF kernel，回傳 Gram matrix
def compute_kernel(coords, colors, gamma_s=1e-4, gamma_c=1e-4):
    # 計算空間座標之間的平方距離矩陣（每個像素與其他所有像素）
    coord_diff = cdist(coords, coords, metric='sqeuclidean')
    # 計算 RGB 之間的平方距離矩陣
    color_diff = cdist(colors, colors, metric='sqeuclidean')
    # 計算 kernel matrix
    return np.exp(-gamma_s * coord_diff) * np.exp(-gamma_c * color_diff)


# Kernel K-means，包含 random 與 k-means++ 初始化
def kernel_kmeans(K, num_clusters=2, max_iter=20, init='random'):
    n = K.shape[0]  # 資料點數（Gram matrix 的大小）

    if init == 'random': # random：隨機指派初始群集label
        labels = np.random.randint(0, num_clusters, size=n)

    elif init == 'kmeans++': # k-means++: 根據距離機率挑選初始中心
        centers = []
        centers.append(np.random.choice(n)) # randomly pick first point
        for _ in range(1, num_clusters):    # 依照 kernel 距離遠近挑後續中心點
            dist = np.array([min([K[i, i] - 2 * K[i, c] + K[c, c] for c in centers]) for i in range(n)])
            prob = dist / dist.sum()
            centers.append(np.random.choice(n, p=prob))

        # assign labels based on closest kernel distance
        labels = np.array([
            np.argmin([K[i, i] - 2 * K[i, c] + K[c, c] for c in centers])
            for i in range(n)
        ])

    else:
        raise ValueError("init must be 'random' or 'kmeans++'")

    history = []

    for _ in range(max_iter):
        dist = np.zeros((n, num_clusters)) # save 每個點對各群的 kernel 距離
        for k in range(num_clusters):
            idx = np.where(labels == k)[0] # 取出屬於第 k 群的點
            if len(idx) == 0: continue     # 跳過
            K_kk = K[np.ix_(idx, idx)]     # 該群內部的子矩陣
            K_xk = K[:, idx]               # 所有點對該群點的 kernel 值
            # kernel 距離：d(x,C_k)^2 = K(x,x) - 2avg(K(x,x')) + avg(K(x',x''))
            dist[:, k] = K.diagonal() - 2 * np.mean(K_xk, axis=1) + np.mean(K_kk)
        new_labels = np.argmin(dist, axis=1) # update label
        history.append(new_labels.copy())
        
        if np.all(new_labels == labels): # 若群label不再變化，提早終止
            break
        labels = new_labels
    return history


# Laplacian 特徵向量 + k-means 分群（kernel k-means）
def spectral_clustering(K, cut_type='normalized', num_clusters=4, init='random'):
    W = K.copy()              # 鄰接矩陣 W: 相似度矩陣
    D = np.diag(W.sum(axis=1))# degree 矩陣 D（對角矩陣）

    # 建立 graph Laplacian
    if cut_type == 'normalized': 
        # Normalized Cut 用的 Laplacian: L = I - D^{-1/2} W D^{-1/2}
        D_inv_sqrt = np.diag(1.0 / np.sqrt(W.sum(axis=1) + 1e-8))
        L = np.eye(K.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt
    elif cut_type == 'ratio':
        # Ratio Cut 用的 Unnormalized Laplacian: L = D - W
        L = D - W
    else:
        raise ValueError("cut_type must be 'normalized' or 'ratio'")

    eigvals, eigvecs = np.linalg.eigh(L) # Laplacian 的特徵值與特徵向量（可用 eigh）
    U = eigvecs[:, :num_clusters]   # 取前 num_clusters 個最小特徵值對應的特徵向量，作為低維 eigenspace
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-8)  # 對每一列 L2 norm
    return kernel_kmeans(U @ U.T, num_clusters, init=init)


def save_cluster_gif(history, h, w, filename):
    color_palette = np.array([
        [255, 0, 0],       # 紅
        [0, 255, 0],       # 綠
        [0, 0, 255],       # 藍
        [255, 255, 0],     # 黃
        [128, 0, 255],     # 紫
        [255, 0, 255],     # 桃紅
        [255, 128, 0],     # 橘
        [0, 128, 255]      # 天藍
    ], dtype=np.uint8)

    images = []
    for labels in history:
        img = np.zeros((h, w, 3), dtype=np.uint8) # 初始化一張空白影像
        for i in range(h):
            for j in range(w):
                idx = i * w + j # 將 2D 座標對應到 1D index
                img[i, j] = color_palette[labels[idx]] #對應顏色
        images.append(img)
    # save GIF，fps=2
    imageio.mimsave(filename, images, fps=2)


# 作圖!
def plot_eigenspace(U, labels, filename):
    x, y = U[:, 0], U[:, 1] # 取出每個點的前兩個特徵向量作為 2D 座標
    num_clusters = np.max(labels) + 1  # 群數（label 最大值 + 1）
    color_palette = np.array([
        [255, 0, 0],       # 紅
        [0, 255, 0],       # 綠
        [0, 0, 255],       # 藍
        [255, 255, 0],     # 黃
        [0, 255, 255],     # 青
        [255, 0, 255],     # 品紅
        [128, 128, 128],   # 灰
        [0, 128, 255]      # 天藍
    ], dtype=np.uint8) / 255.0

    plt.figure(figsize=(6, 6))
    for i in range(num_clusters):
        idx = labels == i
        plt.scatter(x[idx], y[idx], s=5, color=color_palette[i % len(color_palette)], label=f'Cluster {i}')
    plt.title("Spectral Clustering - Eigenspace Projection")
    plt.xlabel("1st Eigenvector")
    plt.ylabel("2nd Eigenvector")
    plt.legend()
    plt.grid(True)
    plt.savefig(filename)
    plt.close()

# 主程式
if __name__ == "__main__":
    # === part 1 ====
    coords, colors, h, w = load_image_data("image1.png")    # ← 改成 image2.png
    K = compute_kernel(coords, colors, gamma_s=1e-5, gamma_c=1e-4)
    # Kernel K-means
    kmeans_history = kernel_kmeans(K)
    save_cluster_gif(kmeans_history, h, w, "image1_kmeans.gif")
    # Spectral Clustering - Normalized Cut
    ncut_history = spectral_clustering(K, cut_type='normalized')
    save_cluster_gif(ncut_history, h, w, "image1_ncut.gif")
    # Spectral Clustering - Ratio Cut
    rcut_history = spectral_clustering(K, cut_type='ratio')
    save_cluster_gif(rcut_history, h, w, "image1_rcut.gif")

    # === part 2 ====
    NUM_CLUSTERS = 4
    coords, colors, h, w = load_image_data("image1.png")  # ← 改成 image2.png
    K = compute_kernel(coords, colors, gamma_s=1e-5, gamma_c=1e-4)
    # Kernel K-means (4 clusters)
    kmeans_history = kernel_kmeans(K, num_clusters=NUM_CLUSTERS)
    save_cluster_gif(kmeans_history, h, w, "image1_kmeans_4clusters.gif")
    # Spectral Clustering - Normalized Cut (4 clusters)
    ncut_history = spectral_clustering(K, cut_type='normalized', num_clusters=NUM_CLUSTERS)
    save_cluster_gif(ncut_history, h, w, "image1ncut_4clusters.gif")
    # Spectral Clustering - Ratio Cut (4 clusters)_
    rcut_history = spectral_clustering(K, cut_type='ratio', num_clusters=NUM_CLUSTERS)
    save_cluster_gif(rcut_history, h, w, "image1_rcut_4clusters.gif")

    # === part 3 ====
    NUM_CLUSTERS = 4
    Init = 'kmeans++'

    coords, colors, h, w = load_image_data("image1.png")  # ← 改成 image2.png
    K = compute_kernel(coords, colors, gamma_s=1e-5, gamma_c=1e-4)
    # Kernel K-means (4 clusters)
    kmeans_history = kernel_kmeans(K, num_clusters=NUM_CLUSTERS, init=Init)
    save_cluster_gif(kmeans_history, h, w, "image1_kmeans_init.gif")
    # Spectral Clustering - Normalized Cut (4 clusters)
    ncut_history = spectral_clustering(K, cut_type='normalized', num_clusters=NUM_CLUSTERS, init=Init)
    save_cluster_gif(ncut_history, h, w, "image1_ncut_init.gif")
    # Spectral Clustering - Ratio Cut (4 clusters)_
    rcut_history = spectral_clustering(K, cut_type='ratio', num_clusters=NUM_CLUSTERS, init=Init)
    save_cluster_gif(rcut_history, h, w, "image1_rcut_init.gif")

    # === part 4 ====
    coords, colors = load_image_data("image1.png")  # ← 改成 image2.png
    K = compute_kernel(coords, colors)

    # Normalized cut 的 eigenspace
    history = spectral_clustering(K, cut_type='normalized', num_clusters=4)
    final_labels = history[-1]
    plot_eigenspace(U, labels[-1], "image1_eigenspace_ncut.png")

    # Ratio cut 的 eigenspace
    history = spectral_clustering(K, cut_type='ratio', num_clusters=4)
    final_labels = history[-1]
    plot_eigenspace(U, labels[-1], "image1_eigenspace_rcut.png")



