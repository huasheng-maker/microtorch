import os
import logging
import numpy as np
import matplotlib.pyplot as plt

logging.basicConfig(format="%(message)s", level=logging.DEBUG)

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["figure.figsize"] = [9, 10]


def parse_mnist(mnist_file_addr: str) -> np.ndarray:
    """
    解析 MNIST idx 格式文件
    """
    if mnist_file_addr is None:
        logging.warning("请传入 MNIST 文件地址!")
        return None

    file_name = os.path.basename(mnist_file_addr)

    with open(mnist_file_addr, "rb") as f:
        content = f.read()

    if "label" in file_name:
        # idx1-ubyte: magic(4) + num(4)
        data = np.frombuffer(content, dtype=np.uint8, offset=8)
    else:
        # idx3-ubyte: magic(4) + num(4) + rows(4) + cols(4)
        data = np.frombuffer(content, dtype=np.uint8, offset=16)
        data = data.reshape(-1, 28, 28)

    return data


if __name__ == "__main__":
    train_imgs = parse_mnist(
        r"train-images.idx3-ubyte" #改成训练图片的地址
    )
    train_labels = parse_mnist(
        r"train-labels.idx1-ubyte" #改成训练标记的地址
    )

    # 可视化 3×3
    fig, axes = plt.subplots(3, 3, figsize=(6, 6))
    axes = axes.flatten()

    for i, ax in enumerate(axes):
        ax.imshow(train_imgs[i], cmap="gray")
        ax.set_title(f"标签: {train_labels[i]}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()