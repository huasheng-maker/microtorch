# mnist_loader.py
import os
import numpy as np

def _load_idx(file_path):
    """读取 idx 格式文件"""
    with open(file_path, "rb") as f:
        content = f.read()

    # 读取 magic number
    magic = int.from_bytes(content[:4], "big")
    num = int.from_bytes(content[4:8], "big")

    if magic == 2051:  # image
        rows = int.from_bytes(content[8:12], "big")
        cols = int.from_bytes(content[12:16], "big")
        data = np.frombuffer(content, dtype=np.uint8, offset=16)
        data = data.reshape(num, rows * cols)
    elif magic == 2049:  # label
        data = np.frombuffer(content, dtype=np.uint8, offset=8)
    else:
        raise ValueError("未知 idx 文件类型")

    return data


def load_data(data_dir="."):
    """
    返回 (training_data, validation_data, test_data)
    每个元素是 (images, labels)
    """
    train_imgs = _load_idx(os.path.join(data_dir, "./data/train-images.idx3-ubyte"))
    train_labels = _load_idx(os.path.join(data_dir, "./data/train-labels.idx1-ubyte"))

    test_imgs = _load_idx(os.path.join(data_dir, "./data/t10k-images.idx3-ubyte"))
    test_labels = _load_idx(os.path.join(data_dir, "./data/t10k-labels.idx1-ubyte"))

    # 划分验证集（前 50000 训练，后 10000 验证）
    training_data = (train_imgs[:50000], train_labels[:50000])
    validation_data = (train_imgs[50000:], train_labels[50000:])
    test_data = (test_imgs, test_labels)

    return training_data, validation_data, test_data


def load_data_wrapper(data_dir="."):
    """
    返回 Network.SGD 可直接使用的格式
    """
    tr_d, va_d, te_d = load_data(data_dir)

    # 转成列向量 (784, 1)
    training_inputs = [x.reshape(784, 1) / 255.0 for x in tr_d[0]]
    training_labels = [vectorized_result(y) for y in tr_d[1]]
    training_data = list(zip(training_inputs, training_labels))

    validation_inputs = [x.reshape(784, 1)/ 255.0 for x in va_d[0]]
    validation_data = list(zip(validation_inputs, va_d[1]))

    test_inputs = [x.reshape(784, 1) / 255.0 for x in te_d[0]]
    test_data = list(zip(test_inputs, te_d[1]))

    return training_data, validation_data, test_data


def vectorized_result(j):
    e = np.zeros((10, 1))
    e[j] = 1.0
    return e