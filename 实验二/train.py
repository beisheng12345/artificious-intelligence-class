"""
train.py - MNIST手写体识别训练脚本
基于MindSpore框架 + LeNet5网络
"""

import os
import argparse
import mindspore as ms
from mindspore import nn, context, Model
from mindspore.train.callback import ModelCheckpoint, CheckpointConfig, LossMonitor, TimeMonitor
from mindspore.nn.metrics import Accuracy
from mindspore.common.initializer import Normal
import mindspore.dataset as ds
import mindspore.dataset.vision as CV
from mindspore.dataset.transforms import TypeCast


def create_dataset(data_dir, training=True, batch_size=32, resize=(32, 32),
                   rescale=1 / (255 * 0.3081), shift=-0.1307 / 0.3081, buffer_size=64):
    """
    创建MNIST数据集

    Args:
        data_dir: 数据集根目录
        training: True表示训练集，False表示测试集
        batch_size: 批次大小
        resize: 图片缩放尺寸
        rescale: 归一化缩放因子
        shift: 归一化平移因子
        buffer_size: 缓冲区大小

    Returns:
        Dataset: 处理后的数据集
    """
    # 生成数据集路径
    data_path = os.path.join(data_dir, 'train' if training else 'test')

    # 读取MNIST数据集
    ds_mnist = ms.dataset.MnistDataset(data_path)

    # 数据增强处理：缩放、归一化、通道转换
    ds_mnist = ds_mnist.map(input_columns=["image"],
                            operations=[CV.Resize(resize),
                                        CV.Rescale(rescale, shift),
                                        CV.HWC2CHW()])

    # 改变标签数据类型
    ds_mnist = ds_mnist.map(input_columns=["label"],
                            operations=TypeCast(ms.int32))

    # 打乱数据并分批
    ds_mnist = ds_mnist.shuffle(buffer_size=buffer_size).batch(batch_size, drop_remainder=True)

    return ds_mnist


class LeNet5(nn.Cell):
    """LeNet5网络结构"""

    def __init__(self, num_class=10, num_channel=1):
        super(LeNet5, self).__init__()

        # 第一个卷积层：输入1通道，输出6通道，卷积核5x5
        self.conv1 = nn.Conv2d(num_channel, 6, 5, pad_mode='valid')
        # 第二个卷积层：输入6通道，输出16通道，卷积核5x5
        self.conv2 = nn.Conv2d(6, 16, 5, pad_mode='valid')

        # 全连接层
        self.fc1 = nn.Dense(16 * 5 * 5, 120, weight_init=Normal(0.02))
        self.fc2 = nn.Dense(120, 84, weight_init=Normal(0.02))
        self.fc3 = nn.Dense(84, num_class, weight_init=Normal(0.02))

        # 激活函数和池化层
        self.relu = nn.ReLU()
        self.max_pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
        self.flatten = nn.Flatten()

    def construct(self, x):
        """前向传播"""
        x = self.max_pool2d(self.relu(self.conv1(x)))
        x = self.max_pool2d(self.relu(self.conv2(x)))
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='MNIST手写体识别训练脚本')
    parser.add_argument('--data_path', type=str, default='./MNIST_Data',
                        help='数据集存放路径 (default: ./MNIST_Data)')
    parser.add_argument('--device_target', type=str, default='CPU',
                        choices=['Ascend', 'GPU', 'CPU'],
                        help='运行设备类型 (default: CPU)')
    parser.add_argument('--epoch_size', type=int, default=5,
                        help='训练轮数 (default: 5)')
    parser.add_argument('--batch_size', type=int, default=32,
                        help='批次大小 (default: 32)')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='学习率 (default: 0.01)')
    parser.add_argument('--momentum', type=float, default=0.9,
                        help='动量参数 (default: 0.9)')
    parser.add_argument('--ckpt_path', type=str, default='./ckpt',
                        help='模型保存路径 (default: ./ckpt)')
    parser.add_argument('--dataset_sink_mode', type=bool, default=False,
                        help='数据集下沉模式 (default: False)')
    args = parser.parse_args()

    # 配置运行环境
    context.set_context(mode=context.GRAPH_MODE, device_target=args.device_target)
    print(f"运行设备: {args.device_target}")

    # 加载训练数据集
    print("正在加载训练数据集...")
    ds_train = create_dataset(args.data_path, training=True, batch_size=args.batch_size)
    print(f"训练集batch数量: {ds_train.get_dataset_size()}")
    print(f"训练集图片总数: {ds_train.get_dataset_size() * args.batch_size}")

    # 加载测试数据集（用于训练过程中验证）
    print("正在加载测试数据集...")
    ds_eval = create_dataset(args.data_path, training=False, batch_size=args.batch_size)
    print(f"测试集batch数量: {ds_eval.get_dataset_size()}")
    print(f"测试集图片总数: {ds_eval.get_dataset_size() * args.batch_size}")

    # 定义网络
    print("正在构建LeNet5网络...")
    network = LeNet5()

    # 定义损失函数
    net_loss = nn.SoftmaxCrossEntropyWithLogits(sparse=True, reduction="mean")

    # 定义优化器（带动量的SGD）
    net_opt = nn.Momentum(network.trainable_params(),
                          learning_rate=args.lr,
                          momentum=args.momentum)

    # 创建模型
    model = Model(network, net_loss, net_opt, metrics={"Accuracy": Accuracy()})
    print("模型编译完成")

    # 配置回调函数
    time_cb = TimeMonitor()
    loss_cb = LossMonitor()

    # 配置模型保存策略
    os.makedirs(args.ckpt_path, exist_ok=True)
    config_ck = CheckpointConfig(save_checkpoint_steps=ds_train.get_dataset_size(),
                                 keep_checkpoint_max=5)
    ckpoint_cb = ModelCheckpoint(prefix="lenet_mnist",
                                 directory=args.ckpt_path,
                                 config=config_ck)

    # 开始训练
    print(f"\n开始训练，共 {args.epoch_size} 个epoch...")
    print("-" * 50)

    model.train(args.epoch_size, ds_train,
                callbacks=[time_cb, ckpoint_cb, loss_cb],
                dataset_sink_mode=args.dataset_sink_mode)

    print("-" * 50)
    print("训练完成！")

    # 保存最终模型
    final_ckpt_path = os.path.join(args.ckpt_path, "lenet5_final.ckpt")
    ms.save_checkpoint(network, final_ckpt_path)
    print(f"最终模型已保存至: {final_ckpt_path}")

    # 训练完成后进行验证
    print("\n开始验证模型...")
    accuracy = model.eval(ds_eval, dataset_sink_mode=args.dataset_sink_mode)
    print(f"测试集准确率: {accuracy['Accuracy']:.4f} ({accuracy['Accuracy'] * 100:.2f}%)")


if __name__ == "__main__":
    main()