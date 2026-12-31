# DRL-Pytorch-JAX
深度强化学习Pytorch和JAX实现


## 1.ubuntu下rl+jax的GPU版本环境安装

```bash
conda create -n rl python=3.12 -y
conda activate rl
# 原生rl环境安装
pip install gymnasium matplotlib pygame IPython  
pip install gymnasium[toy-text] gymnasium[box2d] gymnasium[atari] gymnasium[accept-rom-license] 
# 安装jax框架（cuda驱动<580的用cuda12）
python -m pip install --upgrade "jax[cuda12]" -i https://pypi.tuna.tsinghua.edu.cn/simple
# 安装torch 看cuda版本
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
```

测试验证安装是否成功
```python
import torch
print(torch.__version__)
print(torch.version.cuda)
print(torch.cuda.is_available())
 

import jax
print(jax.devices())
print(jax.default_backend())
 
import jax.numpy as jnp
 
x = jnp.ones((4096, 4096))
y = jnp.dot(x, x)
print(y.block_until_ready())  # block_until_ready 强制同步，看会不会报错
print("Used devices:", y.devices())
```


## 2.强化学习算法汇总

![](rl.png)
