import numpy as np
import math
#Beta-Binomial-Online-Learnin

class OnlineLearning:
    def __init__(self, a, b):
        self.a = a
        self.b = b

    def load_data(self, file):
        data_list = []
        with open(file, 'r') as f:
            for num, line in enumerate(f, start=1):
                data_list.append((num, line.strip()))
        
        return data_list

#初始p ~ Beta分佈(a,b)

    def update(self, num, data_str):
        print(f"Case {num}: {data_str}")

        data = np.array([int(bit) for bit in data_str])  

        x = np.sum(data) #1的次數
        n = len(data)
        
        # Beta-Binomial likelihood C(n,x)pX(1-p)n-x
        if n>0:
            c = math.comb( n, x)
            p = x/n
            likelihood = c * (p**x) * ((1-p)**(n-x))
        else:
            likelihood = 0
        print(f"Likelihood: {likelihood:.8f}")

        print(f"Beta prior: a = {self.a}, b = {self.b}")
        # a'= a+x
        # b'= b+n-x
        self.a = self.a + x
        self.b = self.b + (n - x)

        print(f"Beta posterior: a = {self.a}, b = {self.b}")
        print("="*40)

