import numpy as np
import matplotlib.pyplot as plt

def load_data(file_path):
    data = np.loadtxt(file_path, delimiter=",")
    x, y = data[:, 0], data[:, 1]
    return x, y

# Gauss-Jordan 消去法計算矩陣逆
def gauss_jordan_inverse(A):
    n = len(A) #nxn
    #增廣矩陣
    #n x 2n
    ai_array = np.zeros((n, 2*n))
    for x in range(n):
        for y in range(2*n):
            if y < n:
                ai_array[x, y] = A[x,y]
            elif (y - n) == x:
                ai_array[x, y] = 1
    
    for i in range(n):
        #對角線變1
        div = ai_array[i][i]
        for j in range(2*n):
            ai_array[i][j] /= div

        for k in range(n):
            if k != i:
                f =  ai_array[k][i]
                for j in range(2*n):
                    ai_array[k][j] = ai_array[k][j] - (f * ai_array[i][j])
    return ai_array[:, n:] #取後面

#轉置矩陣
def matrix_transpose(A): 
    row = len(A)
    col = len(A[0])

    transposed = np.zeros((col,row)) # 創建空的轉置矩陣

    for i in range(col):
        for j in range(row):
            transposed[i][j] = A[j][i] # 交換 row & col
    
    return transposed

#矩陣乘法
def matrix_multiply(A, B):
    row_A = len(A)
    col_A = len(A[0])   #等於row_B
    col_B = len(B[0])

    multiply = np.zeros((row_A, col_B))
    for i in range(row_A):
        for j in range(col_B):
            sum_value = 0
            for k in range(col_A):
                sum_value += A[i][k] * B[k][j] #內積
            multiply[i,j] = sum_value  
    return multiply

# Polynomial Basis Function
def design_matrix(x, degree): 
    design_matrix = []
    for x_i in x:
        row = []
        for d in range(degree +1):
            row.append(x_i ** d) # 計算x_i的d次方
        design_matrix.append(row)
    return design_matrix

# 計算誤差
def compute_error(x, y, w):
    X = design_matrix(x, len(w) - 1)
    Y_pred = matrix_multiply(X,w)
    error = 0
    y = y.reshape(-1,1)
    for i in range(len(y)):
        error += (Y_pred[i,0] - y[i,0])**2
    return error

#幫助將多項式係數 w_list 組合成字串
def get_polynomial_str(w_list):
    terms = []
    for i, coef in enumerate(w_list):
        if abs(coef) < 1e-9:
            continue
        if i == 0:
            # 常數項
            terms.append(f"{coef:.8f}")
        elif i == 1:
            # 一次項
            terms.append(f"{coef:.8f} x")
        else:
            # i 次項
            terms.append(f"{coef:.8f} x^{i}")
    return " + ".join(terms)

#畫圖囉
def plot_fitting(x, y, w, degree, method):
    x = x.reshape(-1,1)
    y = y.reshape(-1,1)

    plt.figure(figsize=(8,6))
    plt.scatter(x, y, color='red', label="Data Points")

    x_min, x_max = min(x), max(x)
    x_curve = np.linspace(x_min, x_max, 300)
    X_curve = design_matrix(x_curve, degree)
    y_curve = matrix_multiply(X_curve, w)   #預測

    regression_func = "y = "
    for i in range(degree + 1):
        if i == 0 : 
            if w[i,0] > 0.01 or w[i,0] < -0.01:
                regression_func += f"{w[i,0]:.2f}"
        else:
            if w[i,0] > 0.01 or w[i,0] < -0.01:
                regression_func += f" + {w[i, 0]:.2f} X^{i}"

    plt.plot(x_curve, y_curve, color="blue", label= "Fitted Curve")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Fit curve for {method}")
    plt.text(x_min, np.max(y), regression_func, fontsize=12, color="black", bbox=dict(facecolor='white', alpha=0.7))
    plt.grid(True)
    plt.legend()
    plt.show()



#LSE 公式：W= [(XtX + λI)-1] *XtY
def closed_form_lse(x, y, degree, lambd):
    X = design_matrix(x, degree)
    Xt = matrix_transpose(X)
    XtX = matrix_multiply(Xt, X)

    # 加入正則化 lambda I
    n = len(XtX)
    for i in range(n):
        XtX[i, i] += lambd if i>0 else 0

    inv_XtX = gauss_jordan_inverse(XtX)
    
    Y = []
    for yi in y:
        Y.append([yi])
    XtY = matrix_multiply(Xt, Y)

    W = matrix_multiply(inv_XtX, XtY)

    W_list = W.ravel()

    print(f"LSE 擬合函數係數: {W_list}")
    #plot_fitting(x, y, W, degree, "LSE")
    return W

# Steepest_Descent  W= w - a * (XtXw - XtY + 入sign(w))
# 權重w進行梯度下降  w = - 2/d * Xt (y -Xw) + 入sign(w)
def steepest_descent(x, y, degree, lambd, learning_rate):
    X = design_matrix(x, degree)
    Y = y.reshape(-1, 1)
    d, p = len(X), len(X[0])
    w = np.zeros((p, 1))

    for i in range(1000):
        error = matrix_multiply(X,w) - Y  # error = Xθ - y
        Xt = matrix_transpose(X)
        grad = matrix_multiply(Xt, error)  #2X^T(Xθ - y)
        gradient = 2 * grad / d    #2X^T(Xθ - y)
        reg = lambd * np.sign(w)    #λ * sign(theta)
        gradient += reg
        # 更新 w
        w_new = w - learning_rate * gradient
        
        # 若權重變化小於 tol，則提早終止
        if np.linalg.norm(w_new - w) < 0.000001:
            break
        w = w_new

    return w

# Newton_Method   # w = w - H_inv * gradient
# w = 1/2 * (y-Xw)^2 + 1/2 入(w)^2
# 1/2(y-Xw)^2 = 1/2(Y-Xw)t *(Y-Xw)
def newton_method(x, y, degree):
    x = x.reshape(-1,1)
    y = y.reshape(-1,1)
    X = design_matrix(x, degree)
    d, p = len(X), len(X[0])
    w = np.zeros((p, 1))    #變成1維長度p #w為(p, 1)

    Xt = matrix_transpose(X)
    XtX = matrix_multiply(Xt, X)
    # Hessian: H = 2 Xt X
    H = 2 * XtX

    inv_H = gauss_jordan_inverse(H)

    for i in range(10):
        error = matrix_multiply(X ,w) - y   #error = Xθ - y
        grad = matrix_multiply(Xt, error)   # 2Xt(Xθ - y)
        gradient = 2 * grad

        # w = w - H_inv * gradient
        w = w - matrix_multiply(inv_H , gradient)
    return w


def main():
    file = "data.csv"
    degree = 2  #degree = n-1
    lambd = 10000
    learning_rate = 0.0001
    x, y = load_data(file)

    #LSE
    print("LSE:")
    lse = closed_form_lse(x, y, degree ,lambd)
    w_list_lse = [w[0] for w in lse]
    fitting_line_str = get_polynomial_str(w_list_lse)
    print(f"Fitting line: {fitting_line_str}")
    # 印出 total error
    error_lse = compute_error(x, y, lse)
    print(f"Total error: {error_lse:.6f}\n")

    #Steepest_Descent
    print("Steepest_Descent")
    sd = steepest_descent(x ,y ,degree ,lambd ,learning_rate)
    w_list_sd = [w[0] for w in sd]
    fitting_line_str1 = get_polynomial_str(w_list_sd)
    print(f"Fitting line: {fitting_line_str1}")
    error_sd = compute_error(x, y, sd)
    print(f"Total error: {error_sd:.6f}\n")

    # Newton_Method
    print("Newton_Method")
    newton = newton_method(x, y ,degree)
    w_list_newton = [w[0] for w in newton]
    fitting_line_str_n = get_polynomial_str(w_list_newton)
    print(f"Fitting line: {fitting_line_str_n}")
    error_newton = compute_error(x, y, newton)
    print(f"Total error: {error_newton:.6f}\n")
    
    #plt.subplot(1,1,1)
    plot_fitting(x, y, lse, degree, "LSE")
    plot_fitting(x, y, sd, degree, "Steepest Descent")
    plot_fitting(x, y, newton, degree, "Newton's Method")

    plt.show()

if __name__== "__main__":
    main()
    