# ACT Core 模块说明

本目录包含 ACT (Action Chunking with Transformers) 算法的核心实现，用于机器人模仿学习。

## 文件结构

```
act/core/
├── __init__.py
├── imitate_episodes.py      # 主训练/评估脚本
├── policy.py                # 策略类封装
└── detr/                    # DETR 模型实现
    ├── main.py              # 模型构建函数
    ├── models/
    │   ├── __init__.py      # 模型构建接口
    │   ├── detr_vae.py      # DETR-VAE 主模型
    │   ├── backbone.py      # 图像特征提取骨干网络
    │   ├── transformer.py   # Transformer 架构
    │   └── position_encoding.py  # 位置编码
    └── util/                # 工具函数
```

## 各文件作用

### 1. imitate_episodes.py

**主入口文件**，负责训练和评估流程。

**主要功能：**
- `main()`: 解析命令行参数，配置任务参数，启动训练或评估
- `train_bc()`: 训练循环，包括验证、保存最佳模型、绘制训练曲线
- `eval_bc()`: 评估循环，在仿真或真实机器人上测试策略
- `make_policy()`: 根据配置创建 ACT 或 CNN-MLP 策略
- `get_image()`: 处理环境观测图像，转换为模型输入格式

**关键参数：**
- `--eval`: 评估模式
- `--policy_class`: 策略类型 (ACT 或 CNNMLP)
- `--task_name`: 任务名称
- `--ckpt_dir`: 检查点保存目录

### 2. policy.py

**策略类封装**，提供高级接口。

**主要类：**

#### ACTPolicy
- 封装 DETR-VAE 模型
- 训练时计算 L1 损失 + KL 散度
- 推理时从先验采样生成动作序列

#### CNNMLPPolicy
- 简单的 CNN + MLP 基线模型
- 只计算 MSE 损失
- 用于对比实验

### 3. detr/main.py

**模型构建函数**，创建模型和优化器。

**主要函数：**
- `build_ACT_model_and_optimizer()`: 构建 ACT 模型和 AdamW 优化器
- `build_CNNMLP_model_and_optimizer()`: 构建 CNN-MLP 模型和优化器
- `get_args_parser()`: 定义所有超参数

### 4. detr/models/detr_vae.py

**DETR-VAE 核心模型**，ACT 算法的主要实现。

**主要类：**

#### DETRVAE
- **编码器**: 将动作序列编码为潜在变量 z (CVAE)
- **解码器**: 使用 Transformer 解码器生成动作序列
- **图像特征提取**: 通过 ResNet 提取多相机图像特征

**关键组件：**
- `encoder`: Transformer 编码器
- `transformer`: Transformer 解码器
- `action_head`: 动作预测头
- `query_embed`: 可学习的查询嵌入
- `latent_proj`: 潜在变量投影

#### CNNMLP
- 简单的基线模型
- CNN 提取图像特征 + MLP 输出动作

### 5. detr/models/backbone.py

**图像骨干网络**，负责特征提取。

**主要类：**
- `Backbone`: 基于 ResNet (resnet18/resnet34/resnet50)
- `FrozenBatchNorm2d`: 冻结的批归一化层
- `Joiner`: 组合骨干网络和位置编码

### 6. detr/models/transformer.py

**Transformer 架构**实现。

**主要类：**
- `Transformer`: 完整的编码器-解码器
- `TransformerEncoder`: 编码器
- `TransformerDecoder`: 解码器
- `TransformerEncoderLayer`: 编码器层
- `TransformerDecoderLayer`: 解码器层

### 7. detr/models/position_encoding.py

**位置编码**实现。

**主要类：**
- `PositionEmbeddingSine`: 正弦/余弦位置编码
- `PositionEmbeddingLearned`: 可学习的位置编码

### 8. detr/models/__init__.py

模型构建接口，暴露 `build_ACT_model` 和 `build_CNNMLP_model` 函数。

## 数据流向

```
┌─────────────────────────────────────────────────────────────────┐
│                         训练流程                                 │
└─────────────────────────────────────────────────────────────────┘

1. 数据加载 (imitate_episodes.py)
   ↓
   train_dataloader, val_dataloader ← 从 dataset_dir 加载数据
   
2. 前向传播 (imitate_episodes.py → policy.py)
   ↓
   image_data: [B, num_cam, C, H, W]  (图像)
   qpos_data:  [B, state_dim]          (关节位置)
   action_data: [B, chunk_size, state_dim]  (目标动作序列)
   is_pad: [B, chunk_size]             (填充掩码)
   
3. 策略处理 (policy.py)
   ↓
   图像归一化 → normalize(image)
   ↓
   调用 model(qpos, image, env_state, actions, is_pad)
   
4. 模型内部处理 (detr_vae.py)
   ↓
   ┌─────────────────────────────────────────────────────────────┐
   │ 编码阶段 (训练时)                                            │
   │ actions → encoder_action_proj → 与 qpos_embed, cls_embed 拼接 │
   │ → TransformerEncoder → latent_proj → mu, logvar → 重参数化采样 │
   │ → latent_input                                              │
   └─────────────────────────────────────────────────────────────┘
   ↓
   ┌─────────────────────────────────────────────────────────────┐
   │ 解码阶段                                                     │
   │ 图像 → backbone (ResNet) → input_proj → 特征图              │
   │ ↓                                                           │
   │ 多相机特征拼接 + proprio_input + latent_input               │
   │ ↓                                                           │
   │ TransformerDecoder (query_embed 作为查询)                    │
   │ ↓                                                           │
   │ action_head → 预测动作 a_hat                                │
   │ is_pad_head → 预测填充掩码 is_pad_hat                       │
   └─────────────────────────────────────────────────────────────┘
   
5. 损失计算 (policy.py)
   ↓
   L1 损失: F.l1_loss(actions, a_hat)
   KL 散度: kl_divergence(mu, logvar)
   总损失: loss = l1 + kl * kl_weight
   
6. 反向传播 (imitate_episodes.py)
   ↓
   loss.backward() → optimizer.step()
```

```
┌─────────────────────────────────────────────────────────────────┐
│                         推理流程                                 │
└─────────────────────────────────────────────────────────────────┘

1. 环境交互 (imitate_episodes.py)
   ↓
   ts = env.reset() 或 env.step(action)
   
2. 观测处理
   ↓
   obs = ts.observation
   qpos_numpy = obs['qpos']           # 当前关节位置
   image = obs['images']              # 相机图像
   
3. 预处理
   ↓
   qpos = (qpos_numpy - stats['qpos_mean']) / stats['qpos_std']  # 归一化
   curr_image = get_image(ts, camera_names)  # [1, num_cam, C, H, W]
   
4. 策略推理 (policy.py)
   ↓
   图像归一化 → normalize(image)
   ↓
   调用 model(qpos, image)  # 无 actions 参数，进入推理模式
   
5. 模型推理 (detr_vae.py)
   ↓
   编码阶段: 跳过 (mu = logvar = None, latent_sample = 零向量)
   ↓
   解码阶段: 同上，但使用零向量作为 latent_input
   ↓
   输出: a_hat [1, chunk_size, state_dim]  # 预测的未来动作序列
   
6. 后处理
   ↓
   raw_action = a_hat.squeeze(0).cpu().numpy()
   action = raw_action * stats['action_std'] + stats['action_mean']  # 反归一化
   target_qpos = action  # 目标关节位置
   
7. 执行动作
   ↓
   ts = env.step(target_qpos)
```

## 关键概念

### Action Chunking (动作分块)
ACT 的核心思想是一次性预测未来 `chunk_size` 个时间步的动作序列，而不是只预测下一步动作。这样可以：
- 减少累积误差
- 提高动作连贯性
- 更好地建模动作的时间相关性

### Temporal Aggregation (时间聚合)
当 `temporal_agg=True` 时，模型使用指数加权平均来平滑动作预测：
```python
exp_weights = np.exp(-k * np.arange(len(actions)))
raw_action = (actions * exp_weights).sum(dim=0)
```

### CVAE (条件变分自编码器)
- **编码器**: 将动作序列编码为潜在分布 (mu, logvar)
- **重参数化**: z = mu + std * eps
- **解码器**: 以 z 为条件，生成动作序列
- **KL 损失**: 约束潜在分布接近标准正态分布

## 使用示例

### 训练
```bash
python imitate_episodes.py \
    --task_name sim_transfer_cube \
    --policy_class ACT \
    --ckpt_dir checkpoints \
    --batch_size 64 \
    --num_epochs 2000 \
    --lr 1e-5 \
    --chunk_size 100 \
    --hidden_dim 512 \
    --dim_feedforward 3200 \
    --kl_weight 10 \
    --seed 0
```
python3 imitate_episodes.py     --ckpt_dir /home/ccc/arx_1/checkpoints/arx_x5_task     --policy_class ACT     --task_name arx_x5_task     --batch_size 8     --seed 1     --num_epochs 1000     --lr 1e-4     --kl_weight 1     --chunk_size 10     --hidden_dim 256     --dim_feedforward 1024

### 评估
```bash
python imitate_episodes.py \
    --eval \
    --task_name sim_transfer_cube \
    --policy_class ACT \
    --ckpt_dir checkpoints \
    --batch_size 64 \
    --seed 0
```
cd /home/ccc/arx_1 && python3 arx_robot_system/arx_act/scripts/arx_eval.py     --ckpt_dir /home/ccc/arx_1/checkpoints/arx_x5_task     --task_name arx_x5_task     --max_timesteps 1000     --chunk_size 10     --kl_weight 1     --hidden_dim 256     --dim_feedforward 1024     --policy_class ACT     --seed 1     --num_epochs 1000

## 参考

- ACT 论文: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware
- DETR: End-to-End Object Detection with Transformers
