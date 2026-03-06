import numpy as np
from libsvm.svmutil import *

# load csv file to numpy array  (grayscale image 28x28 flattened into a vector len:784 )
X_train = np.loadtxt('/data/chingyuwang/ML/HW5/data/X_train.csv', delimiter=',')
Y_train = np.loadtxt('/data/chingyuwang/ML/HW5/data/Y_train.csv', delimiter=',')
X_test = np.loadtxt('/data/chingyuwang/ML/HW5/data/X_test.csv', delimiter=',')
Y_test = np.loadtxt('/data/chingyuwang/ML/HW5/data/Y_test.csv', delimiter=',')

# Normalize: scale pixel values ​​to [0,1]
X_train = X_train / 255.0
X_test = X_test / 255.0

# LibSVM: must a numpy array, convert to list format.
X_train = X_train.astype(float).tolist()
Y_train = Y_train.astype(float).flatten().tolist()
X_test = X_test.astype(float).tolist()
Y_test = Y_test.astype(float).flatten().tolist()

'''
# Task 1：Linear / Poly / RBF Kernel baseline
print("Task 1: Linear / Poly / RBF Kernel baseline")
kernels = {            # kernels is a dictionary, key is kernel code (0, 1, 2) and value is kernel name
    0: "linear",       # Linear kernel
    1: "polynomial",   # Polynomial kernel
    2: "rbf"           # RBF (Gaussian) kernel
}

for k, name in kernels.items():
    print(f"\nTraining with {name} kernel...")
    model = svm_train(Y_train, X_train, f'-s 0 -t {k} -c 1 -q')
    
    -s 0: C-SVC (classification)
    -t {k}: kernel type (0: linear, 1: poly, 2: rbf)
    -c 1: C parameter (regularization)
    -q: quiet mode (suppress output)
    
    pred, acc, _ = svm_predict(Y_test, X_test, model, options='-q')
    print(f"{name} kernel accuracy: {acc[0]:.4f}")


# Task 2: Grid Search for best C and gamma (RBF)
print("\nTask 2: Grid Search on RBF kernel")
C_list = [0.1, 1, 10, 100]          # List of C values (penalty)
gamma_list = [0.001, 0.01, 0.1, 1]  # List of gamma values (RBF width)
best_acc = 0                       
best_params = (None, None)         


for c in C_list:
    for g in gamma_list:
        cmd = f'-s 0 -t 2 -c {c} -g {g} -v 3 -q'    # -v 3: 3-fold cross-validation
        print(f"Testing C={c}, gamma={g}...")
        acc = svm_train(Y_train, X_train, cmd)
        if acc > best_acc:
            best_acc = acc
            best_params = (c, g)

# Best parameters and result
print(f"Best parameters: C = {best_params[0]}, gamma = {best_params[1]}")
best_model = svm_train(Y_train, X_train, f'-s 0 -t 2 -c {best_params[0]} -g {best_params[1]} -q')
pred, acc, _ = svm_predict(Y_test, X_test, best_model, options='-q')
print(f"Accuracy with best parameters: {acc[0]:.4f}")

'''
# Task 3: Custom kernel = linear + RBF
print("\nTask 3: User-defined kernel (linear + rbf)")

# custom kernel function combining linear & RBF
def linear_rbf_kernel(X1, X2, gamma=1.0, lambda1=0.05, lambda2=0.95):   # lambda 1: lambda2 = weights of linear : RBF
    linear_part = np.dot(X1, np.transpose(X2))
    sq_dists = np.sum((X1[:, None] - X2[None, :])**2, axis=2)
    rbf_part = np.exp(-gamma * sq_dists)
    return lambda1 * linear_part + lambda2 * rbf_part

# compute precomputed kernels  
K_train = linear_rbf_kernel(np.array(X_train), np.array(X_train), gamma=2000)  
K_test = linear_rbf_kernel(np.array(X_test), np.array(X_train), gamma=2000)

# Convert to LIBSVM precomputed kernel format: first column -> sample index (1-based)
K_train_libsvm = np.hstack((np.arange(1, len(K_train)+1).reshape(-1,1), K_train))
K_test_libsvm = np.hstack((np.arange(1, len(K_test)+1).reshape(-1,1), K_test))

# Train and predict using
model = svm_train(Y_train, K_train_libsvm.tolist(), '-t 4 -c 100 -q')   # -t 4: Precomputed kernel
pred, acc, _ = svm_predict(Y_test, K_test_libsvm.tolist(), model, options='-q')
print(f"User-defined (linear+rbf) kernel accuracy: {acc[0]:.4f}")
