import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize

def load_data(path):
    data = np.loadtxt(path)
    X_train = data[:, 0:1]  # (34, 1)
    Y_train = data[:, 1:2]
    return X_train, Y_train

# Rational Quadratic Kernel
def rational_quadratic_kernel(x1, x2, alpha, length_scale, sigma_f):
    # x1 : shape(n1, d)
    # 算距離平方
    d = np.sum((x1[:, None, :] - x2[None, :, :])**2, axis=2)    # x1: 在第1維插入一個新軸，shape(n1, 1, d), x2:(1, n2, d)
    k = sigma_f**2 * (1 + d / (2 * alpha * length_scale**2 ))** (-alpha)
    return k

# Gaussian Process Prediction
def predict_GPR(X_train, Y_train , X_test, kernel_param, beta):
    
    K1 = rational_quadratic_kernel(X_train, X_train, **kernel_param)
    #記得把雜訊加進來K1
    I = np.eye(len(X_train))
    K1 = K1 + (1.0/beta) * I

    K2 = rational_quadratic_kernel(X_train, X_test, **kernel_param)
    K3 = rational_quadratic_kernel(X_test, X_test, **kernel_param)
    
    K1_inv = np.linalg.inv(K1)
    # 預測mean
    mu = K2.T @ K1_inv @ Y_train
    mu = mu.ravel()             #多維矩陣攤平成一維陣列

    # 預測var
    cov = K3 - K2.T @ K1_inv @ K2
    std = np.sqrt(np.diag(cov))

    return mu, std

def plot_gp(X_train, Y_train, X_test, mu, std, save_path='gp_output.png', title = 'Gaussian Process Regression'):
    print("X_test shape:", X_test.shape, X_test.dtype)
    print("X_test.ravel() shape:", X_test.ravel().shape)
    print("mu:", mu.shape, mu.dtype)
    print("std:", std.shape, std.dtype)

    plt.figure(figsize=(10,6))
    plt.plot(X_test.ravel(), mu, 'r', label='Mean Prediction')

    plt.fill_between(X_test.ravel(), 
                     mu - 1.96 * std,   # 95%信賴區間
                    mu + 1.96 * std, 
                    alpha=0.3, label='95% Confidence Interval')
    plt.scatter(X_train, Y_train, c='k', marker='o', label='Training Points')
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.grid()
    plt.savefig(save_path)
    plt.show()

# Marginal Likelihood: GP 的超參數學習
def log_likelihood(X_train, Y_train,alpha, length, sigma, beta):
    kernel_param = {
        'alpha': alpha,             # α（控制 Rational Quadratic 的 shape）
        'length_scale': length,     # l：length scale
        'sigma_f': sigma            # σf​：kernel 放大的強度
    }
    
    K = rational_quadratic_kernel(X_train, X_train, **kernel_param)
    #雜訊加進來K
    I = np.eye(len(X_train))
    K = K + (1.0/beta) * I

    L = np.linalg.cholesky(K)
    alpha_vec = np.linalg.solve(L.T, np.linalg.solve(L, Y_train))
    #logP(y|X)= -1/2 y.T (K+B-1I)-1y -1/2log|K+B-1I| -n/2log2π
    log_likelihood = -0.5 * Y_train.T @ alpha_vec
    log_likelihood -= np.sum(np.log(np.diag(L)))
    log_likelihood -= (len(X_train) / 2) * np.log(2 * np.pi)

    return -log_likelihood.item()   #把 np.array 中的單一元素 轉成 float數字

if __name__== "__main__":
    data_path = '/data/chingyuwang/ML/HW5/data/input.data'

    X_train, Y_train = load_data(data_path)

    X_test = np.linspace(-60, 60, 500).reshape(-1,1)

    ## Task 1: 使用初始 kernel 參數
    initial_kernel_params = {
        'alpha': 1.0,
        'length_scale': 1.0,
        'sigma_f': 1.0
    }
    beta = 5  #控制 observation noise：𝜎𝑛^2 = 1/𝛽

    #預測分佈
    mean, std = predict_GPR(X_train, Y_train, X_test, initial_kernel_params, beta)
    print("mean shape:", mean.shape)
    print("std shape:", std.shape)  
    
    plot_gp(X_train, Y_train, X_test, mean, std, title = 'Gaussian Process Regression', save_path='gp_initial.png')

    ## Task 2: 優化 kernel 參數
    init_log_params = np.log([1.0, 1.0, 1.0])

    def wrapped_log_likelihood(log_params, X_train, Y_train, beta):
        alpha = np.exp(log_params[0])
        length = np.exp(log_params[1])
        sigma = np.exp(log_params[2])
        return log_likelihood(X_train, Y_train, alpha, length, sigma, beta=5)

    res = minimize(wrapped_log_likelihood, init_log_params, args=(X_train, Y_train, 5), method='L-BFGS-B')
    #要最小化 負的 log-likelihood
    optimized_params = np.exp(res.x)
    optimized_kernel_params = {
        'alpha': optimized_params[0],
        'length_scale': optimized_params[1],
        'sigma_f': optimized_params[2]
    }
    print(f"alpha: {optimized_params[0]:.6f}, length_scale: {optimized_params[1]:.6f}, sigma_f: {optimized_params[2]:.6f}")
    #預測分佈
    mean, std = predict_GPR(X_train, Y_train, X_test, optimized_kernel_params, beta)
    plot_gp(X_train, Y_train, X_test, mean, std, save_path='gp_optimize1.png', title = 'Gaussian Process Regression: Optimized Parameters')

"""
讀取資料（input.data）
寫 Rational Quadratic Kernel function
計算 K(X, X)、K(X, X_)、K(X_, X_*)
GPR 預測
畫圖：訓練點、均值曲線、95%信賴區間
寫 Marginal Likelihood function
用 minimize 找最好的 kernel 參數
重新畫圖
"""