import numpy as np
import matplotlib.pyplot as plt
import scipy
import scipy.stats as stats

# 1a. 單變數高斯資料生成器（Box-Muller）    # Z0 = (−2 * logU1)^1/2 *cos(2π * U2)
def generate_normal_point(mu, sigma):
    u1, u2 = np.random.rand(2)      # 產生兩個 [0, 1) 區間的均勻隨機變數
    z = np.sqrt(-2 * np.log(u1)) * np.cos(2 * np.pi * u2)   #u1 u2轉成常態分佈z
    return mu + np.sqrt(sigma) * z  # 用指定的 m 與var，輸出一筆高斯分布資料  #X=m+ (s)^1/2 ⋅Z0 

# 1b. 多項式基底線性模型資料生成器  # 模擬資料點 (x, y)
def generate_polynomial_point(n, a, w): 
    x = np.random.uniform(-1.0, 1.0)            # 自變數 x 均勻抽樣於 [-1, 1]
    phi_x = np.array([x**i for i in range(n)])  # ϕ(x) 是多項式基底展開，
    noise = generate_normal_point(0, a) # 從常態分佈 N(0, a)抽一個雜訊e
    y = np.dot(w, phi_x) + noise        # y = (w^T @ ϕ(x)) + e
    return x, y

# 生成一整組資料（for 可視化）
def generate_polynomial_dataset(n, a, w, num_points=100):
    X, Y = [], []
    for _ in range(num_points):
        x, y = generate_polynomial_point(n, a, w)
        X.append(x)
        Y.append(y)
    return np.array(X), np.array(Y)

def plot_polynomial_data(n, a, w, num_points=200):
    X, Y = generate_polynomial_dataset(n, a, w, num_points=num_points)
    sorted_indices = np.argsort(X)
    X_sorted = X[sorted_indices]
    Y_sorted = Y[sorted_indices]
    
    plt.figure(figsize=(8, 5))
    plt.scatter(X, Y, alpha=0.4, label="Generated Points")
    plt.plot(X_sorted, Y_sorted, color='r', linewidth=1, label="Sorted Curve")
    plt.title("Polynomial Basis Linear Model Data")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# 2. Sequential Estimator（估計 mean 與 variance）
def sequential_estimator(m, s, max_iter=1000, tol=1e-3):
    mean = 0.0
    M2 = 0.0    #累計 平方偏差和
    n = 0
    prev_mean = None
    prev_var = None

    for _ in range(max_iter):
        x = generate_normal_point(m, s) # 每加一筆資料
        n += 1
        delta = x - mean
        mean += delta / n       #新平均 = 舊平均 + 誤差的一小部分（隨著 n 變大，調整幅度變小）
        delta2 = x - mean
        M2 += delta * delta2    # 累加變異數的累積
        var = M2 / (n - 1) if n > 1 else 0.0
        print(f"Add data point: {x}")
        print(f"Mean = {mean}    Variance = {var}\n")

        # 收斂條件: 本次更新後的 mean, var 跟上一次的差距是否夠小。tolerance：變動非常小就視為收斂，ex:0.0001
        if prev_mean is not None and prev_var is not None:
            if abs(mean - prev_mean) < tol and abs(var - prev_var) < tol:
                break

        prev_mean = mean
        prev_var = var

# 4. Bayesian Linear Regression
def phi(x, n): #desin matrix
    return np.array([x**i for i in range(n)])

def bayesian_update(mu, sigma, phi_x, y, a):
    phi_x = phi_x.reshape(-1, 1)    # 橫的變直的
    ## sigma'_inv = sigma_inv + a * (ϕ(x) @ ϕ(x).T)
    sigma_inv = np.linalg.inv(sigma) 
    sigma_new_inv = sigma_inv + 1/a * (phi_x @ phi_x.T)
    sigma_new = np.linalg.inv(sigma_new_inv)
    # posterior u'公式： u'= sigma' * (sigma^-1 * u + a * y * ϕ(x))
    mu_new = sigma_new @ (sigma_inv @ mu.reshape(-1, 1) + 1/a * y * phi_x)
    return mu_new.flatten(), sigma_new

# 預測平均 = phi_x.T @ mu，預測變異數 = 1/a + phi_x.T @ sigma @ phi_x
def predictive_distribution(phi_x, mu, sigma, a):
    #phi_x = phi_x.reshape(1, -1)    # row vector (1, n)
    #mu = mu.reshape(-1, 1)          # column vector (n, 1)
    # mean = ϕ(x)^T * mu
    mean = (phi_x @ mu)      # scalar
    # var = 1/a + ϕ(x)* sigma * ϕ(x).T
    var = a + (phi_x @ sigma @ phi_x.T)

    return mean, var


plot_storage = {}
def plot_predictions(mu, sigma, a, w_true, seen_x, seen_y, title):
    x_plot = np.linspace(-1.5, 1.5, 200)
    y_mean, y_var, y_true = [], [], []

    for x in x_plot:
        phi_x = phi(x, len(mu))
        m, v = predictive_distribution(phi_x, mu, sigma, a)
        y_mean.append(m)
        y_var.append(v)
        y_true.append(np.dot(w_true, phi_x))

    y_mean = np.array(y_mean, dtype=float)
    y_var = np.array(y_var, dtype=float)
    x_plot = np.array(x_plot, dtype=float)

    plot_storage[title] = (x_plot, y_mean, y_var, y_true, seen_x.copy(), seen_y.copy())

    if title > 100:
        fig, axs = plt.subplots(2, 2, figsize=(12, 10))

        x_plot, y_mean, y_var, y_true, seen_x, seen_y = plot_storage[title]
        axs[0, 0].plot(x_plot, y_true, 'k', label='Ground Truth')
        axs[0, 0].fill_between(x_plot, y_true - y_var, y_true + y_var, color='r', alpha=0.3, label='±1 Var')
        axs[0, 0].set_title("Ground truth")

        x_plot, y_mean, y_var, y_true, seen_x, seen_y = plot_storage[title]
        axs[0, 1].plot(x_plot, y_true, 'k', label='Ground Truth')
        axs[0, 1].fill_between(x_plot, y_mean - y_var, y_mean + y_var, color='r', alpha=0.3, label='±1 Var')
        axs[0, 1].plot(x_plot, y_mean, 'b', label='Predictive Mean')
        #axs[0, 1].scatter(seen_x, seen_y, c='blue', s=30, label='Seen Data')
        axs[0, 1].set_title("Predict result")

        x_plot, y_mean, yvar, y_true, seen_x, seen_y = plot_storage[10]
        axs[1, 0].plot(x_plot, y_true, 'k', label='Ground Truth')
        axs[1, 0].fill_between(x_plot, y_mean - yvar, y_mean + yvar, color='r', alpha=0.3, label='±1 Var')
        axs[1, 0].plot(x_plot, y_mean, 'b', label='Predictive Mean')
        axs[1, 0].scatter(seen_x, seen_y, c='blue', s=30, label='Seen Data')
        axs[1, 0].set_title("After 10 incomes")

        x_plot, y_mean, y_var, y_true, seen_x, seen_y = plot_storage[50]
        axs[1, 1].plot(x_plot, y_true, 'k', label='Ground Truth')
        axs[1, 1].fill_between(x_plot, y_mean - y_var, y_mean + y_var, color='r', alpha=0.3, label='±1 Var')
        axs[1, 1].plot(x_plot, y_mean, 'b', label='Predictive Mean')
        axs[1, 1].scatter(seen_x, seen_y, c='blue', s=30, label='Seen Data')
        axs[1, 1].set_title("After 50 incomes")

        for ax in axs.flat:
            ax.set_xlabel('x')
            ax.set_ylabel('y')
            ax.grid(True)
            ax.legend()

        plt.tight_layout()
        plt.savefig(f"Bayesian_Regression7.png")
        plt.close()


def run_bayesian_regression(n, a, b, w_true=None, tol=1e-5):
    final = None
    prev_pred_var = None
    prev_pred_mean = None
    if w_true is None:
        w_true = np.array([i + 1 for i in range(n)])

    # p(w) ~ N(0, 1/b * I)
    prior_mu = np.zeros(n)                    # 先驗平均 m0
    prior_sigma = (1 / b) * np.identity(n)    # 先驗協方差 sigma= (1/b)I
    seen_x, seen_y = [], [] # update data


    for i in range(0, 1000):
        if final is not None and i == final + 1:
            break
        x, y = generate_polynomial_point(n, a, w_true)  # 1b.多項式基底線性模型資料生成器
        #print(f"x: {x}\n")
        #print(f"y: {y}\n")
        seen_x.append(x)
        seen_y.append(y)

        phi_x = phi(x, n)
        #print(f"phi_x: {phi_x}\n")

        # 貝氏更新 (poterior)
        mu, sigma = bayesian_update(prior_mu, prior_sigma, phi_x, y, a)
        # 預測
        pred_mean, pred_var = predictive_distribution(phi_x, mu, sigma, a)

        # 判斷收斂
        if prev_pred_var is not None and prev_pred_mean is not None:
            if abs(pred_var - prev_pred_var) < tol and abs(pred_mean - prev_pred_mean) < tol:
                print(f"收斂：{i}")
                final = i
        
        prev_pred_var = pred_var
        prev_pred_mean = pred_mean
        prior_sigma = sigma

        print(f"Add data point ({x:.5f}, {y:.5f})")
        print("Posterior mean:")
        print(mu)
        print("Posterior variance:")
        print(sigma)
        print(f"Predictive distribution ~ N({pred_mean:.5f}, {pred_var:.5f})\n")
        
        if i in [10, 50]:
            plot_predictions(mu, sigma, a, w_true, seen_x.copy(), seen_y.copy(), i)

        if final is not None and i == final:
            plot_predictions(mu, sigma, a, w_true, seen_x.copy(), seen_y.copy(), i)

# 主程式
if __name__ == "__main__":
    print("=== Sequential Estimation from N(3.0, 5.0) ===")
    sequential_estimator(m=3.0, s=5.0)

    print("\n=== Polynomial Basis Data Generator ===")
    n = 4
    a = 0.1
    w = np.array([1.0, 2.0, -1.5, 0.5])
    print(generate_polynomial_point(n, a, w))

    print("\n=== Bayesian Linear Regression ===")
    n_4 = 3
    a_4 = 3.0
    b_4 = 1.0
    w_true = np.array([1, 2, 3])
    #run_bayesian_regression(n_4, a_4, b_4, w_true)
