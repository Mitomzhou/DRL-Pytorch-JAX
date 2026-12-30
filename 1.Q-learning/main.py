from Q_learning import QLearningAgent, evaluate_policy
from torch.utils.tensorboard import SummaryWriter # 用于绘制训练曲线
from gymnasium.wrappers import TimeLimit
from datetime import datetime
import gymnasium as gym
import numpy as np
import os, shutil


def main():
    write = True # 是否使用 SummaryWriter 记录训练曲线
    Loadmodel = False # 是否加载模型
    Max_train_steps = 20000
    seed = 0
    np.random.seed(seed)
    print(f"Random Seed: {seed}")

    # 创建环境
    EnvName = "CliffWalking-v1"
    env = gym.make(EnvName)
    env = TimeLimit(env, max_episode_steps=500)
    eval_env = gym.make(EnvName)
    eval_env = TimeLimit(eval_env, max_episode_steps=100)

    # 使用 TensorBoard 记录训练曲线
    if write:
        # 使用 SummaryWriter 记录训练过程
        timenow = str(datetime.now())[0:-7]
        timenow = ' ' + timenow[0:13] + '_' + timenow[14:16]+ '_' + timenow[-2::]
        writepath = 'runs/{}'.format(EnvName) + timenow
        if os.path.exists(writepath): shutil.rmtree(writepath)
        writer = SummaryWriter(log_dir=writepath)

    # 创建 Q-learning 智能体
    if not os.path.exists('model'): os.mkdir('model')
    agent = QLearningAgent(
        s_dim=env.observation_space.n,
        a_dim=env.action_space.n,
        lr=0.2,
        gamma=0.9,
        exp_noise=0.1)
    if Loadmodel: agent.restore()

    # 迭代训练
    total_steps = 0
    while total_steps < Max_train_steps:
        s, info = env.reset(seed=seed)
        seed += 1
        done, steps = False, 0

        while not done:
            steps += 1
            a = agent.select_action(s, deterministic=False)
            s_next, r, dw, tr, info = env.step(a)
            agent.train(s, a, r, s_next, dw)

            done = (dw or tr)
            s = s_next

            total_steps += 1
            # 记录评估结果并输出日志
            if total_steps % 100 == 0:
                ep_r = evaluate_policy(eval_env, agent)
                if write: writer.add_scalar('ep_r', ep_r, global_step=total_steps)
                print(f'EnvName:{EnvName}, Seed:{seed}, Steps:{total_steps}, Episode reward:{ep_r}')

            # 保存模型
            if total_steps % Max_train_steps==0:
                agent.save()

    env.close()
    eval_env.close()

if __name__ == '__main__':
    main()
