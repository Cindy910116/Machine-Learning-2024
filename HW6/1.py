import numpy as np
from PIL import Image
import imageio
import matplotlib.pyplot as plt

def load_image_data(image_path):
    image = Image.open(image_path).convert("RGB")
    img_array = np.array(image)
    h, w, _ = img_array.shape
    coords = np.array([[i, j] for i in range(h) for j in range(w)])  # 10000x2
    colors = img_array.reshape(-1, 3)  # 10000x3
    return coords, colors, h, w

def compute_kernel(coords, colors, gamma_s=1e-4, gamma_c=1e-4):
    coord_diff = np.sum((coords[:, None, :] - coords[None, :, :])**2, axis=2)
    color_diff = np.sum((colors[:, None, :] - colors[None, :, :])**2, axis=2)
    return np.exp(-gamma_s * coord_diff) * np.exp(-gamma_c * color_diff)

def kernel_kmeans(K, num_clusters=2, max_iter=20):
    n = K.shape[0]
    labels = np.random.randint(0, num_clusters, size=n)
    history = []

    for _ in range(max_iter):
        dist = np.zeros((n, num_clusters))
        for k in range(num_clusters):
            idx = np.where(labels == k)[0]
            if len(idx) == 0: continue
            K_kk = K[np.ix_(idx, idx)]
            K_xk = K[:, idx]
            dist[:, k] = K.diagonal() - 2 * np.mean(K_xk, axis=1) + np.mean(K_kk)

        new_labels = np.argmin(dist, axis=1)
        history.append(new_labels.copy())
        if np.all(new_labels == labels):
            break
        labels = new_labels
    return history


def spectral_clustering(K, cut_type='normalized', num_clusters=2):
    W = K.copy()
    D = np.diag(W.sum(axis=1))

    if cut_type == 'normalized':
        D_inv_sqrt = np.diag(1.0 / np.sqrt(W.sum(axis=1) + 1e-8))
        L = np.eye(K.shape[0]) - D_inv_sqrt @ W @ D_inv_sqrt
    elif cut_type == 'ratio':
        L = np.diag(W.sum(axis=1)) - W
    else:
        raise ValueError("cut_type must be 'normalized' or 'ratio'")

    eigvals, eigvecs = np.linalg.eigh(L)
    U = eigvecs[:, :num_clusters]
    U = U / (np.linalg.norm(U, axis=1, keepdims=True) + 1e-8)  # normalize rows
    return kernel_kmeans(U @ U.T, num_clusters)  # 使用 kernel k-means on embedding


def save_cluster_gif(history, h, w, filename):
    colors = np.array([[255, 0, 0], [0, 255, 0]], dtype=np.uint8)
    images = []
    for labels in history:
        img = np.zeros((h, w, 3), dtype=np.uint8)
        for i in range(h):
            for j in range(w):
                idx = i * w + j
                img[i, j] = colors[labels[idx]]
        images.append(img)
    imageio.mimsave(filename, images, fps=2)


if __name__ == "__main__":
    # === part 1 ====
    coords, colors, h, w = load_image_data("image1.png")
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

    coords, colors, h, w = load_image_data("image2.png")
    K = compute_kernel(coords, colors, gamma_s=1e-5, gamma_c=1e-4)
    # Kernel K-means
    kmeans_history = kernel_kmeans(K)
    save_cluster_gif(kmeans_history, h, w, "image2_kmeans.gif")
    # Spectral Clustering - Normalized Cut
    ncut_history = spectral_clustering(K, cut_type='normalized')
    save_cluster_gif(ncut_history, h, w, "image2_ncut.gif")
    # Spectral Clustering - Ratio Cut
    rcut_history = spectral_clustering(K, cut_type='ratio')
    save_cluster_gif(rcut_history, h, w, "image2_rcut.gif")
