# 基于 PyTorch 的 Duel Double DQN 实现

### 训练

默认启用竞争网络（Dueling）和双重 Q 学习（Double Q-learning）。可以通过 `--Duel` 和 `--Double` 分别关闭这两项功能。

```bash
# 训练Duel Double DQN
python main.py

# 关闭竞争网络，训练 Double DQN
python main.py --Duel False

# 关闭双重 Q 学习，训练 Duel DQN
python main.py --Double False

# 同时关闭两项功能，训练标准 DQN
python main.py --Duel False --Double False
```

### 切换训练环境

通过 `--EnvIdex` 选择训练环境。

| 参数 | 环境 |
| --- | --- |
| `--EnvIdex 0` | CartPole-v1（倒立摆，默认） |
| `--EnvIdex 1` | LunarLander-v3（月球着陆器） |

```bash
# LunarLander-v3 需要安装box2d
pip install gymnasium[box2d]
```

安装后，运行以下命令开始训练。

```bash
python main.py --EnvIdex 1
```

### 加载已训练的模型并观看演示

以下命令分别加载两个环境中对应的 Duel Double DQN 模型。

```bash
# 在 CartPole-v1 中演示
python main.py --EnvIdex 0 --render True --Loadmodel True --ModelIdex 100

# 在 LunarLander-v3 中演示
python main.py --EnvIdex 1 --render True --Loadmodel True --ModelIdex 400
```

### 记录和查看训练曲线

启动训练并将日志保存到 `runs` 目录。

```bash
python main.py --write True
```

启动 TensorBoard 查看训练曲线。

```bash
tensorboard --logdir runs
```

### 超参数设置

下面列出 [main.py](main.py) 中的全部 20 个命令行参数。参数名区分大小写，未指定的参数使用默认值。表中的“步”指智能体与训练环境交互一次，评估时的交互不计入训练步数。

#### 运行环境与模型加载

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--dvc` | `cuda` | 指定神经网络和经验回放池所在的设备。没有可用的 CUDA 设备时，需手动指定 `cpu`。 |
| `--EnvIdex` | `0` | 选择训练和评估环境。`0` 对应 CartPole-v1，`1` 对应 LunarLander-v3。 |
| `--seed` | `0` | 设置 PyTorch 的随机种子和训练环境首回合的重置种子。之后每回合的环境种子加 1。代码未固定 NumPy 和动作空间的随机种子，因此相同设置下结果仍可能不同。 |
| `--write` | `False` | 设为 `True` 时，在每次评估后将平均回报（`ep_r`）和探索概率（`noise`）写入 `runs` 目录，供 TensorBoard 查看。 |
| `--render` | `False` | 默认进行训练。设为 `True` 时，循环显示智能体的表现，每步选择 Q 值最大的动作，不更新网络。 |
| `--Loadmodel` | `False` | 设为 `True` 时，从文件加载权重到在线网络和目标网络。可用于演示或继续训练，但不会恢复优化器、经验回放池或训练步数。 |
| `--ModelIdex` | `100` | 加载模型时使用的文件编号，等于保存时的训练步数除以 1000 后取整。例如默认算法和环境下，`100` 对应 `model/DuelDDQN_CPV1_100.pth`。 |

#### 训练进度与更新频率

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--Max_train_steps` | `1000000` | 训练总步数目标。程序在每回合开始前检查步数，因此最后一个回合结束时可能略超出目标。 |
| `--random_steps` | `3000` | 前 3000 步完全随机选择动作，只收集经验。之后使用 ε-贪心策略，并按更新间隔训练网络。 |
| `--update_every` | `50` | 同时控制更新间隔和每次连续更新的次数。默认每 50 步集中更新 50 次，每次重新采样一个批次。 |
| `--eval_interval` | `2000` | 评估间隔。计数器从 0 开始，每隔 2000 步在独立环境中用贪心策略运行 3 个回合，输出平均回报的整数部分。 |
| `--save_interval` | `50000` | 模型保存间隔。默认每 50000 步将在线网络权重保存到 `model` 目录，首次保存的文件编号为 `50`。 |

#### 网络与学习参数

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--gamma` | `0.99` | 奖励折扣因子 γ。计算目标 Q 值时，若回合未自然终止，就将下一状态的估计价值乘以 γ，再加上即时奖励。γ 越接近 1，未来奖励的权重越大。 |
| `--net_width` | `200` | 设置两个隐藏层各自的神经元数量。增大宽度会增加模型参数量和计算量。加载权重时应与训练时的宽度一致。 |
| `--lr` | `1e-4` | Adam 优化器的学习率，即 0.0001。它控制网络参数的更新幅度，过大可能导致训练不稳定，过小可能使学习变慢。 |
| `--batch_size` | `256` | 每次梯度更新从经验回放池随机抽取的样本数。每条样本包含状态、动作、奖励、下一状态和自然终止标记。 |

#### 探索策略与算法开关

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `--exp_noise` | `0.2` | ε-贪心策略的初始探索概率 ε。完全随机探索阶段结束后，以当前 ε 的概率随机选动作，否则选择 Q 值最大的动作。 |
| `--noise_decay` | `0.99` | 探索概率的衰减系数。从计数器为 0 时开始，每 1000 步将 ε 乘以该值，完全随机探索阶段也会衰减。设为 `1.0` 可保持 ε 不变。 |
| `--Double` | `True` | 启用 Double DQN。在线网络选择下一状态的最佳动作，目标网络估计该动作的价值，以减轻 Q 值高估。关闭后直接取目标网络输出的最大 Q 值。 |
| `--Duel` | `True` | 启用竞争网络（Dueling）。网络分别估计状态价值和各动作的优势，再合成为 Q 值。关闭后直接输出各动作的 Q 值。 |

例如，在 CPU 上训练 10 万步，将学习率设为 0.0005，每次更新采样 128 条经验，并记录训练曲线。

```bash
python main.py --dvc cpu --Max_train_steps 100000 --lr 0.0005 --batch_size 128 --write True
```

## 参考文献

- **DQN** — Mnih V、Kavukcuoglu K、Silver D 等，《使用深度强化学习玩雅达利游戏》，2013 年。
- **Double DQN** — van Hasselt H、Guez A、Silver D，《基于双重 Q 学习的深度强化学习》，2015 年。
