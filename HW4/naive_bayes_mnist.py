import numpy as np
import struct
import math
import sys
import time

def progress_bar(current, total, bar_length=30):
    fraction = current / total
    fraction = min(max(fraction, 0), 1)  # 強制比例在0到1之間
    filled_length = int(bar_length * fraction)
    bar = '█' * filled_length + '-' * (bar_length - filled_length)
    percent = fraction * 100
    sys.stdout.write(f'\r|{bar}| {percent:.1f}% Completed')
    sys.stdout.flush()

#建立 Naive Bayes MNIST classification
class NaiveBayesMNIST:
    def __init__(self, mode = 'discrete'):
        self.mode =  mode
        self.priors = np.zeros(10)   #prior: 每個數字出現的機率 #P(Y)
        self.pixel_probs = {}       #condition prob: pixel的條件機率 #P(X|Y)  ＃根據mode計算方式不同

    #讀取 MNIST 數據
    def load_data(self, image_file, label_file):
        with open(label_file, 'rb') as label:
            label.read(8)   #跳過前8個bytes的header
            labels = np.frombuffer(label.read(), dtype=np.uint8)
            #讀取二進制檔案並轉換為NumPy數值陣列
        with open(image_file, 'rb') as img:
            img.read(16)    #跳過前16個bytes
            images = np.frombuffer(img.read(), dtype=np.uint8)
            images = images.reshape(-1,28,28)

        return images, labels
    

    #開始訓練Bayes classifier
    def train(self, train_img, train_label):
        num = len(train_label)
        #計算P(Y)
        self.priors = np.bincount(train_label) / num    #bincount：算0~9出現的次數
        #print(f"self.prior: {self.priors}")

        if self.mode == 'discrete':
            self.pixel_probs = self.calcu_discrete(train_img, train_label)
        else:
            self.pixel_probs = self.calcu_continuous(train_img, train_label)

    def calcu_discrete(self, images, labels):
        pixel_bins = {}     # 初始化像素機率表，10個數字類別，每個像素分成32bins

        # 先分配一個10x32的矩陣     #每個key都會對應一個10x32的全0矩陣！
        for row in range(28):
            for col in  range(28):
                pixel_bins[(row, col)] = np.zeros((10, 32))
        
        #計算P(X|Y)   #計算每個 bin 在每個數字 Y 下的出現次數
        for i, img in enumerate(images):
            label = labels[i]
            for row in range(28):
                for col in range(28):
                    bin_idx = img[row, col] // 8    #0-255的灰度值分成32個bins
                    pixel_bins[(row,col)][label, bin_idx] += 1
        #(row,col)這個像素位置的矩陣（10個數字的32個灰度值）

        # Laplace Smoothing（避免 0 機率)在所有計數加 1，它的機率仍然有一個極小的值。
        for key in pixel_bins:
            sum = np.sum(pixel_bins[key], axis=1, keepdims=True)    #分母
            pixel_bins[key] = (pixel_bins[key] + 1) / (sum + 32)

        return pixel_bins

    def calcu_continuous(self, images, labels):
        pixel_params = {}
        for row in range(28):
                for col in  range(28):
                    pixel_params[(row, col)] = np.zeros((10, 2)) #mean & vatiance

        #計算P(X|Y) #每個像素 在每個數字Y的均值與變異數
        for r in range(28):
            for c in range(28):
                for label in range(10):
                    pixels = images[labels == label][:, r, c]
                    pixel_params[(r, c)][label, 0] = np.mean(pixels)
                    pixel_params[(r, c)][label, 1] = np.var(pixels) + 1  # 防止 0 var
        
        return pixel_params
    
    def gaussian_pdf(self, x, mean, var):
        #P(X=x|Y) = (1/ 根號2拍 var )*exp(-(x-u)^2/ 2 var)
        factor = 1 / ((2 *np.pi *var)**(1/2))
        function = np.exp((-(x - mean)**2) / (2 * var))
        p = factor * function
        return p


    def predict(self, images, labels):
        #計算posterior P(Y|X)=P(X|Y)P(Y)/P(X)
        predictions = []
        total_images = len(images)
        printer = 0

        for i, (img, label) in enumerate(zip(images, labels)):
            if i >= 5:  # 只印前 5 張images
                printer = -1

            log_probs = np.log(self.priors) # 計算log(P(Y))
        
            for row in range(28):
                for col in range(28):
                    if self.mode == 'discrete':
                        bin_idx = img[row, col] // 8
                        prob1 = self.pixel_probs[(row, col)][:, bin_idx] #取出 該bin 下所有數字類別的機率P(X|Y)
                        log_probs += np.log(prob1)
                    else:
                        mean_var = self.pixel_probs[(row, col)]
                        prob2 = self.gaussian_pdf(img[row, col], mean_var[:, 0], mean_var[:, 1])
                        log_probs += np.log(prob2 + 1e-10) #必免log(0)

            # Posterior in log scale 轉換為機率分佈
            log_probs = -(log_probs)
            posterior_probs = log_probs / np.sum(log_probs)

            if printer == 0:
                print(f"Image {i}: Posterior in - log scale = {log_probs}")
                for iii, prob in enumerate(posterior_probs):
                    print(f"{iii}: {prob}")
            
            #照到預測值
            predicted_label = np.argmin(posterior_probs)

            if printer == 0:
                print(f"Image {i}: Posterior in - log scale = {log_probs}")
                print(f"Prediction: {predicted_label}, Ans: {label}")
                print("=" * 40)
            
            predictions.append(predicted_label) #取得機率最高的類別Y 當作預測的陣列
            
            progress_bar(i + 1, total_images)
        
        print("\nPrediction completed!")
        return np.array(predictions)

    def evaluate(self, test_images, test_labels):
        predictions = self.predict(test_images, test_labels)
        accuracy = np.mean(predictions == test_labels[:len(predictions)])
        print(f'Error rate: {1 - accuracy:.4f}')

    def generate_imagination(self):
        print("Imagination of numbers in Bayesian classifier:")
        for digit in range(10):
            img = np.zeros((28,28))
            for row in range(28):
                for col in range(28):
                    if self.mode == 'discrete':
                        img[row,col] = 1 if np.argmax(self.pixel_probs[(row,col)][digit]) >= 16 else 0
                    else:
                        img[row,col] = 1 if self.pixel_probs[(row,col)][digit,0] >=128 else 0

            print(f'Digit{digit}: ')
            for row in img:
                print("".join([str(int(x)) for x in row]))

