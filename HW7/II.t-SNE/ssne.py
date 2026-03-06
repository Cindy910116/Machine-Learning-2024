import numpy as np
import pylab
import matplotlib.pyplot as plt
import os
import imageio.v2 as imageio

def Hbeta(D=np.array([]), beta=1.0):
    # Compute P-row and corresponding perplexity
    P = np.exp(-D.copy() * beta)
    sumP = sum(P)
    H = np.log(sumP) + beta * np.sum(D * P) / sumP
    P = P / sumP
    return H, P


def x2p(X=np.array([]), tol=1e-5, perplexity=30.0):
    # Initialize some variables
    print("Computing pairwise distances...")
    (n, d) = X.shape
    sum_X = np.sum(np.square(X), 1)
    D = np.add(np.add(-2 * np.dot(X, X.T), sum_X).T, sum_X)
    P = np.zeros((n, n))
    beta = np.ones((n, 1))
    logU = np.log(perplexity)

    # Loop over all datapoints
    for i in range(n):

        # Print progress
        if i % 500 == 0:
            print("Computing P-values for point %d of %d..." % (i, n))

        # Compute the Gaussian kernel and entropy for the current precision
        betamin = -np.inf
        betamax = np.inf
        Di = D[i, np.concatenate((np.r_[0:i], np.r_[i+1:n]))]
        (H, thisP) = Hbeta(Di, beta[i])

        # Evaluate whether the perplexity is within tolerance
        Hdiff = H - logU
        tries = 0
        while np.abs(Hdiff) > tol and tries < 50:

            # If not, increase or decrease precision
            if Hdiff > 0:
                betamin = beta[i].copy()
                if betamax == np.inf or betamax == -np.inf:
                    beta[i] = beta[i] * 2.
                else:
                    beta[i] = (beta[i] + betamax) / 2.
            else:
                betamax = beta[i].copy()
                if betamin == np.inf or betamin == -np.inf:
                    beta[i] = beta[i] / 2.
                else:
                    beta[i] = (beta[i] + betamin) / 2.

            # Recompute the values
            (H, thisP) = Hbeta(Di, beta[i])
            Hdiff = H - logU
            tries += 1

        # Set the final row of P
        P[i, np.concatenate((np.r_[0:i], np.r_[i+1:n]))] = thisP

    # Return final P-matrix
    print("Mean value of sigma: %f" % np.mean(np.sqrt(1 / beta)))
    return P


def pca(X=np.array([]), no_dims=50):
    print("Preprocessing the data using PCA...")
    (n, d) = X.shape
    X = X - np.tile(np.mean(X, 0), (n, 1))
    (l, M) = np.linalg.eig(np.dot(X.T, X))
    Y = np.dot(X, M[:, 0:no_dims])
    return Y


def tsne(X, labels, no_dims=2, initial_dims=50, perplexity=30.0, frame_dir="tsne_frames"):
    # Check inputs
    if isinstance(no_dims, float):
        print("Error: array X should have type float.")
        return -1
    if round(no_dims) != no_dims:
        print("Error: number of dimensions should be an integer.")
        return -1

    # Initialize variables
    X = pca(X, initial_dims).real
    (n, d) = X.shape
    max_iter = 1000
    initial_momentum = 0.5
    final_momentum = 0.8
    eta = 500
    min_gain = 0.01
    Y = np.random.randn(n, no_dims)
    dY = np.zeros((n, no_dims))
    iY = np.zeros((n, no_dims))
    gains = np.ones((n, no_dims))

    # Compute P-values
    P = x2p(X, 1e-5, perplexity)
    P = P + np.transpose(P)
    P = P / np.sum(P)
    P = P * 4.	# early exaggeration
    P = np.maximum(P, 1e-12)

    os.makedirs(frame_dir, exist_ok=True)
    # Run iterations
    for iter in range(max_iter):

        # Compute pairwise affinities
        sum_Y = np.sum(np.square(Y), 1)
        num = -2. * np.dot(Y, Y.T)
        num = 1. / (1. + np.add(np.add(num, sum_Y).T, sum_Y))
        num[range(n), range(n)] = 0.
        Q = num / np.sum(num)
        Q = np.maximum(Q, 1e-12)

        # Compute gradient
        PQ = P - Q
        for i in range(n):
            dY[i, :] = np.sum(np.tile(PQ[:, i] * num[:, i], (no_dims, 1)).T * (Y[i, :] - Y), 0)

        # Perform the update
        if iter < 20:
            momentum = initial_momentum
        else:
            momentum = final_momentum
        gains = (gains + 0.2) * ((dY > 0.) != (iY > 0.)) + \
                (gains * 0.8) * ((dY > 0.) == (iY > 0.))
        gains[gains < min_gain] = min_gain
        iY = momentum * iY - eta * (gains * dY)
        Y = Y + iY
        Y = Y - np.tile(np.mean(Y, 0), (n, 1))

        # Compute current value of cost function
        if (iter + 1) % 10 == 0:
            C = np.sum(P * np.log(P / Q))
            print("Iteration %d: error is %f" % (iter + 1, C))

        # Stop lying about P-values
        if iter == 100:
            P = P / 4.

        # ===== 50 儲存 frame =====
        if iter % 50 == 0:
            plt.figure(figsize=(6, 5))
            plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
            plt.title(f"t-SNE Iter {iter}")
            plt.xticks([])
            plt.yticks([])
            plt.savefig(os.path.join(frame_dir, f"frame_{iter:04d}.png"))
            plt.close()
        
    #final
    plt.figure(figsize=(6, 5))
    plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
    plt.title("Final t-SNE")
    plt.xticks([])
    plt.yticks([])
    plt.savefig(os.path.join(frame_dir, "final_tsne.png"))
    plt.close()

    P_all = P.flatten()
    Q_all = Q.flatten()   
    return Y, P_all, Q_all


def symmetric_sne(X, labels, no_dims=2, initial_dims=50, perplexity=30.0, frame_dir="ssne_frames"):
    # Initialize variables
    X = pca(X, initial_dims).real
    (n, d) = X.shape
    max_iter = 1000
    eta = 500
    initial_momentum = 0.5
    final_momentum = 0.8
    min_gain = 0.01

    Y = np.random.randn(n, no_dims)
    dY = np.zeros((n, no_dims))
    iY = np.zeros((n, no_dims))
    gains = np.ones((n, no_dims))

    P = x2p(X, 1e-5, perplexity)
    P = P / np.sum(P)
    P = np.maximum(P, 1e-12)

    os.makedirs(frame_dir, exist_ok=True)

    for iter in range(max_iter):
        # Compute Gaussian-based Q
        D = np.sum(np.square(Y[:, np.newaxis] - Y[np.newaxis, :]), axis=2)
        Q = np.exp(-D)
        np.fill_diagonal(Q, 0.)
        Q = Q / np.sum(Q)
        Q = np.maximum(Q, 1e-12)

        # Compute gradient
        PQ = P - Q
        for i in range(n):
            dY[i, :] = np.sum((PQ[:, i][:, np.newaxis] * (Y[i, :] - Y)), axis=0)

        # Update
        momentum = initial_momentum if iter < 20 else final_momentum
        gains = (gains + 0.2) * ((dY > 0.) != (iY > 0.)) + \
                (gains * 0.8) * ((dY > 0.) == (iY > 0.))
        gains[gains < min_gain] = min_gain
        iY = momentum * iY - eta * (gains * dY)
        Y += iY
        Y -= np.mean(Y, axis=0)

        if (iter + 1) % 10 == 0:
            C = np.sum(P * np.log(P / Q))
            print(f"Iteration {iter + 1}: error is {C:.6f}")
        
        # ===== 50 儲存 frame =====
        if iter % 50 == 0:
            plt.figure(figsize=(6, 5))
            plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
            plt.title(f"s-SNE Iter {iter}")
            plt.xticks([])
            plt.yticks([])
            plt.savefig(os.path.join(frame_dir, f"frame_{iter:04d}.png"))
            plt.close()
    #final
    plt.figure(figsize=(6, 5))
    plt.scatter(Y[:, 0], Y[:, 1], c=labels, cmap="tab10", s=10)
    plt.title("Final s-SNE")
    plt.xticks([])
    plt.yticks([])
    plt.savefig(os.path.join(frame_dir, "final_ssne.png"))
    plt.close()

    P_all = P.flatten()
    Q_all = Q.flatten()
    return Y, P_all, Q_all

def create_gif(image_dir, output_gif):
    images = []
    files = sorted([f for f in os.listdir(image_dir) if f.endswith(".png")])
    for filename in files:
        img = imageio.imread(os.path.join(image_dir, filename))
        images.append(img)
    imageio.mimsave(output_gif, images, fps=5)

def plot_similarity_histogram(P, Q, title_prefix="t-SNE"):
    # 過濾掉接近 0 的極小值與無意義項
    P = P[P > 1e-6]
    Q = Q[Q > 1e-6]
    # 若數據過少，避免畫出空白圖
    if len(P) == 0 or len(Q) == 0:
        print(f"[WARNING] {title_prefix} - Too few nonzero values to plot histogram.")
        return

    plt.figure(figsize=(10, 4))    
    plt.subplot(1, 2, 1)
    plt.hist(P, bins=100, color='blue', alpha=0.7)
    plt.title(f"{title_prefix} - High-D (P_ij)")
    plt.xlabel("Similarity (> 1e-6)")
    plt.ylabel("Frequency")
    plt.yscale('log')   #加上 y 軸 log scale

    plt.subplot(1, 2, 2)
    plt.hist(Q, bins=100, color='red', alpha=0.7)
    plt.title(f"{title_prefix} - Low-D (Q_ij)")
    plt.xlabel("Similarity (> 1e-6)")
    plt.yscale('log')   #加上 y 軸 log scale

    plt.tight_layout()
    plt.savefig(f"sne_result/{title_prefix}_similarity_hist.png")
    plt.close()
    print("Finish similarity histogram!")

#part4
def run_perplexity_experiments(X, labels, perplexity_list, output_dir="part4_results"):
    os.makedirs(output_dir, exist_ok=True)

    for perp in perplexity_list:
        print(f"Running t-SNE with perplexity = {perp}")
        Y_t, _, _ = tsne(X, labels, no_dims=2, initial_dims=50, perplexity=perp)

        plt.figure(figsize=(6, 6))
        plt.scatter(Y_t[:, 0], Y_t[:, 1], c=labels, cmap="tab10", s=10)
        plt.title(f"t-SNE (perplexity = {perp})")
        plt.xticks([])
        plt.yticks([])
        plt.savefig(os.path.join(output_dir, f"tsne_p{perp}.png"))
        plt.close()

        print(f"Running s-SNE with perplexity = {perp}")
        Y_s, _, _ = symmetric_sne(X, labels, no_dims=2, initial_dims=50, perplexity=perp)

        plt.figure(figsize=(6, 6))
        plt.scatter(Y_s[:, 0], Y_s[:, 1], c=labels, cmap="tab10", s=10)
        plt.title(f"s-SNE (perplexity = {perp})")
        plt.xticks([])
        plt.yticks([])
        plt.savefig(os.path.join(output_dir, f"ssne_p{perp}.png"))
        plt.close()

if __name__ == "__main__":
    print("Loading data...")
    X = np.loadtxt("/data/chingyuwang/ML/HW7/II.t-SNE/tsne_python/mnist2500_X.txt")
    labels = np.loadtxt("/data/chingyuwang/ML/HW7/II.t-SNE/tsne_python/mnist2500_labels.txt")
    # === Part1 ===    
    
    #tsne
    Y = tsne(X, labels, 2, 50, 20.0, frame_dir="tsne_frames")
    #ssne
    Y = symmetric_sne(X, labels, 2, 50, 20.0, frame_dir="ssne_frames")
    
    # === Part2 ===
    create_gif("tsne_frames", "tsne.gif")
    create_gif("ssne_frames", "ssne.gif")

    # === Part3 ===
    #tsne
    Y_tsne, P_tsne, Q_tsne = tsne(X, labels, 2, 50, 20.0, frame_dir="tsne_frames")
    plot_similarity_histogram(P_tsne, Q_tsne, "t-SNE")    
    #ssne
    Y_ssne, P_ssne, Q_ssne = symmetric_sne(X, labels, 2, 50, 20.0, frame_dir="ssne_frames")
    plot_similarity_histogram(P_ssne, Q_ssne, "Symmetric SNE")
    
    # === Part4 ===
    run_perplexity_experiments(X, labels, perplexity_list=[5, 20, 50, 100])

