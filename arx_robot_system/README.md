# ARX X5 单臂 ACT 模型训练工作区

基于 ARX X5 机械臂 + ACT (Action Chunking with Transformers) 的单臂模仿学习系统。

## 目录结构

```
arx_1/
├── act/                        # ACT 训练框架（已适配单臂）
│   ├── arx_constants.py        # ARX X5 硬件常量 & 任务配置
│   ├── arx_record_episodes.py  # 数据采集脚本（Master-Slave 遥操作）
│   ├── arx_eval.py             # 推理部署脚本
│   ├── imitate_episodes.py     # 训练入口（已支持 arx_ 任务）
│   ├── policy.py               # ACT/CNNMLP 策略类
│   └── detr/                   # DETR-VAE 模型（已参数化 state_dim）
├── ARX_X5/                     # ARX X5 机械臂 SDK & 驱动
│   ├── py/arx_x5_python/       # Python SDK（已编译）
│   ├── ARX_CAN/                # CAN 总线配置脚本
│   └── ROS2/                   # ROS2 接口
├── aloha/                      # ALOHA 原始仓库（参考用）
└── data/                       # 数据存放目录
    └── arx_x5_task/            # 默认任务数据目录
```

## 环境准备

### 1. 设置 CAN 总线

两个臂分别连接在 can0（master）和 can1（slave）：

```bash
# 初始化 CAN 接口（每次开机后需执行）
cd ARX_X5/ARX_CAN/arx_can
sudo ./arx_can0.sh   # Master 臂
sudo ./arx_can1.sh   # Slave 臂
```

### 2. 加载 ARX X5 SDK 环境

```bash
cd arx_x5/python/py/arx_x5_python
source setup.sh
```

---

## 命令速查

### 数据采集

所有采集命令在 `act/` 目录下执行，需先 `source ARX_X5/py/arx_x5_python/setup.sh`。

```bash
cd /home/ccc/arx_1/arx_robot_system/arx_act/scripts
```

#### 录制单个 episode（夹爪触发）

```bash
python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx 0
```

操作流程：打开 master 夹爪 → 合上夹爪 → 自动开始录制 → 手臂回到初始位置自动停止

#### 连续录制 50 个 episode

```bash
python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx 1 --max_timesteps 1000 --compress --num_episodes 50
```

#### 使用键盘触发（不用夹爪）

```bash
python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx 1 --no_gripper_trigger
```

按 `s` 开始录制，按 `q` 停止

#### 启用 JPEG 图像压缩（节省 ~80% 磁盘）

```bash
python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx -1 --compress
```

#### 全部采集参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--task_name` | 必填 | 任务名称（对应 arx_constants.py 中的 TASK_CONFIGS） |
| `--episode_idx` | -1 | Episode 编号，-1 为自动连续录制 |
| `--max_timesteps` | 1000 | 每集最大步数 |
| `--num_episodes` | 50 | 连续录制集数（仅 episode_idx=-1 时生效） |
| `--compress` | 关 | 启用 JPEG 压缩 |
| `--no_gripper_trigger` | 关 | 用键盘代替夹爪触发 |
| `--no_auto_stop` | 关 | 禁用自动停止检测 |

---

### 模型训练

```bash
cd /home/ccc/arx_1/act
```

#### 标准 ACT 训练

```bash
python3 imitate_episodes.py \
    --task_name arx_x5_task \
    --ckpt_dir ./ckpt/arx_x5 \
    --policy_class ACT \
    --kl_weight 10 \
    --chunk_size 100 \
    --hidden_dim 512 \
    --dim_feedforward 3200 \
    --batch_size 8 \
    --num_epochs 2000 \
    --lr 1e-5 \
    --seed 0
```

#### 快速验证训练（少量 epoch）

```bash
python3 imitate_episodes.py \
    --task_name arx_x5_task \
    --ckpt_dir ./ckpt/arx_x5_test \
    --policy_class ACT \
    --kl_weight 10 \
    --chunk_size 100 \
    --hidden_dim 512 \
    --dim_feedforward 3200 \
    --batch_size 4 \
    --num_epochs 50 \
    --lr 1e-5 \
    --seed 0
```

#### 全部训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--task_name` | 必填 | 任务名称 |
| `--ckpt_dir` | 必填 | 模型保存目录 |
| `--policy_class` | 必填 | `ACT` 或 `CNNMLP` |
| `--batch_size` | 必填 | 批次大小（推荐 8） |
| `--num_epochs` | 必填 | 训练轮数（推荐 2000+） |
| `--lr` | 必填 | 学习率（推荐 1e-5） |
| `--seed` | 必填 | 随机种子 |
| `--kl_weight` | 10 | KL 散度权重 |
| `--chunk_size` | 100 | 动作序列长度 |
| `--hidden_dim` | 512 | Transformer 隐藏维度 |
| `--dim_feedforward` | 3200 | FFN 中间维度 |
| `--temporal_agg` | 关 | 启用时序聚合（推理时使用） |

---

### 推理部署

```bash
cd /home/ccc/arx_1/act
```

#### 运行训练好的模型

```bash
python3 arx_eval.py \
    --ckpt_dir ./ckpt/arx_x5 \
    --task_name arx_x5_task \
    --temporal_agg
```

#### 全部推理参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--ckpt_dir` | 必填 | 模型目录（含 policy_best.ckpt） |
| `--task_name` | 必填 | 任务名称 |
| `--max_timesteps` | 1000 | 最大执行步数 |
| `--temporal_agg` | 关 | 启用时序聚合（推荐开启，动作更平滑） |
| `--chunk_size` | 100 | 需与训练时一致 |
| `--hidden_dim` | 512 | 需与训练时一致 |
| `--dim_feedforward` | 3200 | 需与训练时一致 |
| `--kl_weight` | 10 | 需与训练时一致 |

---

### 辅助工具

#### 可视化已录制的 episode

```bash
python3 visualize_episodes.py --dataset_dir /home/ccc/arx_1/data/arx_x5_task --episode_idx 0
```

---

## 完整工作流

```
1. 接线 & 开机
   └─ 两个 ARX X5 臂通过 USB-CAN 连接电脑

2. 初始化 CAN
   └─ sudo ./ARX_CAN/arx_can/arx_can0.sh
   └─ sudo ./ARX_CAN/arx_can/arx_can1.sh

3. 加载环境
   └─ source ARX_X5/py/arx_x5_python/setup.sh

4. 采集数据（50 集）
   └─ cd act
   └─ python3 arx_record_episodes.py --task_name arx_x5_task --episode_idx -1 --num_episodes 50

5. 训练模型
   └─ python3 imitate_episodes.py --task_name arx_x5_task --ckpt_dir ./ckpt/arx_x5 \
        --policy_class ACT --kl_weight 10 --chunk_size 100 --hidden_dim 512 \
        --dim_feedforward 3200 --batch_size 8 --num_epochs 2000 --lr 1e-5 --seed 0

6. 部署推理
   └─ python3 arx_eval.py --ckpt_dir ./ckpt/arx_x5 --task_name arx_x5_task --temporal_agg
```

## 配置修改

编辑 `act/arx_constants.py` 可修改：

- **CAN 端口**：`MASTER_CAN_PORT` / `SLAVE_CAN_PORT`
- **摄像头**：`CAMERA_IDS`（OpenCV 设备 ID，需根据实际硬件调整）
- **任务参数**：在 `TASK_CONFIGS` 中添加新任务
- **控制频率**：`DT`（默认 0.05s = 20Hz）
- **夹爪范围**：`GRIPPER_OPEN` / `GRIPPER_CLOSE`（需实测后修正）

## 依赖环境

| 组件 | 版本 | 状态 |
|------|------|------|
| Python | 3.10.12 | OK |
| PyTorch | 2.7.1+cu126 | OK |
| CUDA | 可用 | OK |
| OpenCV | 4.5.4 | OK |
| h5py | 3.16.0 | OK |
| einops | - | OK |
| pybind11 | 2.9.1 | OK |
| ARX X5 SDK | 已编译 | OK |
