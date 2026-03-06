from naive_bayes_mnist import NaiveBayesMNIST  # 匯入 Naive Bayes 類別
from online_learning import OnlineLearning


#model_type = "NaiveBayesMNIST"
model_type = "OnlineLearning"


if model_type == "NaiveBayesMNIST":
    model = NaiveBayesMNIST(mode='continuous')
    #discrete continuous
    # 讀取 MNIST 訓練與測試數據
    train_images, train_labels = model.load_data('train-images.idx3-ubyte_', 'train-labels.idx1-ubyte_')
    test_images, test_labels = model.load_data('t10k-images.idx3-ubyte_', 't10k-labels.idx1-ubyte_')
    print(f"Training data shape: {train_images.shape}, Training labels shape: {train_labels.shape}")
    print(f"Testing data shape: {test_images.shape}, Testing labels shape: {test_labels.shape}")

    print("="*40)
    print("Training model...")
    model.train(train_images, train_labels)

    print("="*40)
    print("Evaluating model...")
    model.evaluate(test_images, test_labels)

    print("="*40)
    print("Generating imagination of numbers...")
    model.generate_imagination()
    print("="*40)


if model_type == "OnlineLearning":
    model = OnlineLearning(a=10, b=1)

    file = "coin_flips.txt"
    data_list = model.load_data(file)
    print(f"Open data file: {file}, Data shape: {len(data_list)} row")
    
    print("Online Learning...")
    print("="*40)
    for num, data in data_list:
        model.update(num, data)