# CartPole JEPA

使用 ViT 编码 CartPole 画面，结合动作预测下一帧特征，以 SIGReg 正则训练模型。规划时枚举未来 5 步的 32 种动作序列，每次只执行最佳序列的第一个动作。

## 安装和运行

在本目录用 Python 3.9 或更高版本执行。建议使用独立虚拟环境。

```sh
python -m pip install -e ".[dev]"
cartpole-jepa --debug
cartpole-jepa
```

调试模式用 16 个样本训练 1 轮，输出损失和测试 MSE，跳过规划和文件写入。默认使用 512 个样本训练 3 轮，并在当前工作目录写入权重 jepa_cartpole_visual.pth 和曲线 jepa_cartpole_visual_loss.png。已有同名文件会被覆盖。规划启动时的随机动作未固定种子，累计奖励可能变化。

安装后也可直接运行 `python src/cartpole_jepa/main.py --debug`。在无图形界面的机器上可先执行 `export SDL_VIDEODRIVER=dummy MPLBACKEND=Agg`。

## Python 调用

```python
from cartpole_jepa.main import Config, main

main(Config(samples=128, epochs=2))
```

## 代码与验证

- main.py 管理配置和运行流程。
- environment.py 创建环境并采集连续 4 帧和对应的 3 个动作。
- model.py 定义 Transformer、ViT、JEPA 和候选动作代价。
- train.py 执行 SIGReg 正则、训练、预测评估和规划。
- visualization.py 保存损失曲线。

运行 `python -m pytest -q` 检查数据、规划代价和训练更新。使用 `python -m build` 构建发行包。
