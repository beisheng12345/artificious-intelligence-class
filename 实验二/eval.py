"""
eval.py - MNIST手写体识别验证脚本
加载训练好的模型，在测试集上进行验证
"""

import os
import argparse
import numpy as np
import mindspore as ms
from mindspore import nn, context, Model
from mindspore.nn.metrics import Accuracy
from mindspore.common.initializer import Normal
import mindspore.dataset as ds
import mindspore.dataset.vision as CV
from mindspore.dataset.transforms import TypeCast


def create_dataset(data_dir, training=False, batch_size=32, resize=(32, 32),
                   rescale=1 / (255 * 0.3081), shift=-0.1307 / 0.3081):
    """
    创建MNIST数据集（用于验证）

    Args:
        data_dir: 数据集根目录
        training: False表示使用测试集
        batch_size: 批次大小
        resize: 图片缩放尺寸
        rescale: 归一化缩放因子
        shift: 归一化平移因子

    Returns:
        Dataset: 处理后的数据集
    """
    # 使用测试集
    data_path = os.path.join(data_dir, 'test')

    # 读取MNIST测试数据集
    ds_mnist = ms.dataset.MnistDataset(data_path)

    # 数据处理
    ds_mnist = ds_mnist.map(input_columns=["image"],
                            operations=[CV.Resize(resize),
                                        CV.Rescale(rescale, shift),
                                        CV.HWC2CHW()])

    ds_mnist = ds_mnist.map(input_columns=["label"],
                            operations=TypeCast(ms.int32))

    # 分批处理，验证时可以不shuffle
    ds_mnist = ds_mnist.batch(batch_size, drop_remainder=False)

    return ds_mnist


class LeNet5(nn.Cell):
    """LeNet5网络结构（与train.py保持一致）"""

    def __init__(self, num_class=10, num_channel=1):
        super(LeNet5, self).__init__()

        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')
        self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
        self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
        self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        x = self.max_pool2d(self.relu(self.conv1(x)))
        x = self.max_pool2d(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='MNIST手写体识别验证脚本')
    parser.add_argument('--data_path', type=str, default='./MNIST_Data',
                        help='数据集存放路径 (default: ./MNIST_Data)')
    parser.add_argument('--ckpt_path', type=str, default='./ckpt/lenet5_final.ckpt',
                        help='模型权重文件路径 (default: ./ckpt/lenet5_final.ckpt)')
    parser.add_argument('--device_target', type=str, default='CPU',
                        choices=['Ascend', 'GPU', 'CPU'],
                        help='运行设备类型 (default: CPU)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小 (default: 32)')
    parser.add_argument('--dataset_sink_mode', type=bool, default=False,
                        help='数据集下沉模式 (default: False)')
    args = parser.parse_args()

    # 配置运行环境
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
    print(f"运行设备: {args.device_target}")

    # 检查模型文件是否存在
    if not os.path.exists(args.ckpt_path):
        print(f"错误: 模型文件不存在 - {args.ckpt_path}")
        print("请先运行 train.py 训练模型")
        return

    # 加载测试数据集
    print("正在加载测试数据集...")
    ds_eval = create_dataset(args.data_path, training=False, batch_size=args.batch_size)
    print(f"测试集batch数量: {ds_eval.get_dataset_size()}")
    print(f"测试集图片总数: {ds_eval.get_dataset_size() * args.batch_size}")

    # 构建网络
    print("正在构建LeNet5网络...")
    network = LeNet5()

    # 加载模型权重
    print(f"正在加载模型权重: {args.ckpt_path}")
    param_dict = ms.load_checkpoint(args.ckpt_path)
    ms.load_param_into_net(network, param_dict)
    print("模型权重加载成功")

    # 设置模型为评估模式
    network.set_train(False)

    # 定义损失函数
    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")

    # 创建模型
    model = Model(network, net_loss, metrics={"Accuracy": Accuracy()})

    # 验证模型
    print("\n开始验证模型...")
    print("-" * 50)

    result = model.eval(ds_eval, dataset_sink_mode=args.dataset_sink_mode)

    print("-" * 50)
    print(f"验证结果: 准确率 = {result['Accuracy']:.4f} ({result['Accuracy'] * 100:.2f}%)")

    # 额外统计信息
    total_batches = ds_eval.get_dataset_size()
    print(f"验证完成，共处理 {total_batches} 个batch")


if __name__ == "__main__":
    main()