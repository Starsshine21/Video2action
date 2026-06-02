# Soulin 宠物/人体动作到机器人动作映射

这个项目用于把宠物或人体的姿态/视频数据，转换成 Soulin 机器人可用的动作控制结果。

目前项目已经覆盖两类主链路：

- 宠物链路：`2D/3D 宠物关键点 or 视频+姿态 -> Soulin 机器人轨迹/动作指令`
- 人体链路：`单目人体视频 -> MediaPipe 姿态 -> Soulin 动作指令`

如果你第一次接手这个仓库，建议先看这份 README，再按对应场景进入 `docs/` 下的细分说明。

## 这个项目能做什么

### 1. 宠物关键点映射到机器人轨迹

支持将以下输入映射为 Soulin 机器人轨迹：

- BADJA 风格 2D 关键点
- DigiDogs 风格 3D 关键点
- LiftPose3D 输出的动物 3D 关键点
- 其他经过适配后的统一 `frames -> keypoints` JSON

当前可输出的主要机器人自由度包括：

- `neck_yaw`
- `neck_pitch`
- `left_eye_yaw`
- `left_eye_pitch`
- `right_eye_yaw`
- `right_eye_pitch`
- `left_wheel_cmd`
- `right_wheel_cmd`
- `left_wing`
- `right_wing`

### 2. 宠物视频生成动作指令

项目提供宠物视频主 pipeline，但要注意：

- 当前不是“直接从 RGB 视频里做宠物姿态估计”
- 现阶段依赖“与视频对齐的宠物姿态结果”作为输入
- 脚本负责读取视频、读取姿态、重采样并输出动作结果

当前支持的宠物姿态后端有：

- `badja`
- `digidogs-json`
- `3ddogs-optical`
- `mvsydog-bvh`
- `liftpose3d-json`

### 3. 人体视频生成动作指令

支持一条最小可用的人体动作链路：

- 输入单目视频
- 自动抽帧
- 使用 MediaPipe 提取人体关键点
- 映射为 Soulin 机器人动作命令

### 4. Demo、数据转换和导出工具

仓库还包含这些辅助能力：

- 内置 demo 数据生成
- 帧序列转视频
- 不同宠物数据格式转换/适配
- 机器人动作导出脚本
- ROS2 发送脚本
- PPT/展示素材生成脚本

## 仓库怎么使用

可以把这个仓库理解成 3 层：

### 1. 核心映射层

核心代码在：

- `soulin_mapper/mapper.py`
- `soulin_mapper/action_commands.py`
- `soulin_mapper/human.py`
- `soulin_mapper/video.py`

这部分负责：

- 解析关键点序列
- 抽取运动特征
- 映射成机器人控制量
- 生成动作命令

### 2. 数据适配层

不同数据源的适配模块在：

- `soulin_mapper/badja.py`
- `soulin_mapper/digidogs.py`
- `soulin_mapper/liftpose3d.py`
- `soulin_mapper/mvsydog.py`
- `soulin_mapper/threedogs.py`
- `soulin_mapper/schemas.py`

这部分负责把不同来源的数据统一成仓库内部使用的标准格式。

### 3. 脚本入口层

常用入口脚本在 `scripts/`：

- `scripts/run_mapping.py`
- `scripts/video_to_pet_action_commands.py`
- `scripts/video_to_human_action_commands.py`
- `scripts/video_to_action_commands.py`
- `scripts/frames_to_video.py`
- `scripts/export_action_commands.py`

如果你只是“想跑通功能”，优先使用这些脚本，而不是直接改底层模块。

## 环境配置

建议使用 `Python 3.10+`，并优先用虚拟环境隔离依赖。

### 1. 创建并激活虚拟环境

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install --upgrade pip
```

如果你使用 Conda，也可以：

```bash
conda create -n soulin python=3.10 -y
conda activate soulin
python -m pip install --upgrade pip
```

### 2. 安装基础 Python 依赖

这个仓库目前没有现成的 `requirements.txt`，按现有代码，最基础建议先安装：

```bash
pip install numpy pillow
```

这组依赖通常足够支持：

- 关键点 JSON 读取与映射
- 内置 demo 运行
- 大部分不依赖外部模型的测试
- 基础图片处理

### 3. 按功能安装可选依赖

#### 人体视频链路

如果你要使用人体视频 pipeline，需要安装 MediaPipe：

```bash
pip install mediapipe
```

此外还需要准备模型文件，默认期望放在：

- `models/mediapipe/pose_landmarker_lite.task`

如果你不放在默认位置，运行时可用 `--human-model` 指定。

#### DigiDogs 官方推理链路

如果你要使用 DigiDogs 相关运行时检查或官方推理链路，还需要安装：

```bash
pip install torch torchvision
```

同时准备 DigiDogs 对应 checkpoint；如果 checkpoint 还是 Git LFS 指针文件，运行时会判定为未就绪。

#### 视频处理链路

如果你要做：

- 视频抽帧
- 图片序列合成视频
- 视频 metadata 探测

系统里建议安装 `ffmpeg` 和 `ffprobe`。

Ubuntu / Debian 常见安装方式：

```bash
sudo apt-get update
sudo apt-get install -y ffmpeg
```

如果没有 `ffmpeg`，部分 GIF 仍可走 PIL 分支，但视频相关功能会受限。

#### ROS2 发送脚本

如果你要运行：

- `send_neck_json_ros2.py`
- `send_robot_action_ros2.py`

则还需要：

- 已安装 ROS2
- 已正确 source ROS2 环境
- Python 侧可导入 `rclpy`
- 对应消息类型可用，如 `std_msgs`、`geometry_msgs`

### 4. 验证环境是否可用

先跑一遍最小测试：

```bash
python3 scripts/run_mapping.py \
  --demo dog_trot_turn \
  --output /tmp/dog_trot_turn_soulin.json
```

如果这一步能成功，说明基础映射环境通常已经可用。

然后可以再跑单元测试：

```bash
python3 -m unittest discover -s tests -v
```

### 5. 常见环境组合建议

#### 只做基础映射/文档复现

安装这些通常就够：

```bash
pip install numpy pillow
```

#### 要跑人体视频

安装：

```bash
pip install numpy pillow mediapipe
```

并准备：

- `models/mediapipe/pose_landmarker_lite.task`
- 系统 `ffmpeg`

#### 要跑 DigiDogs / 深度学习相关链路

安装：

```bash
pip install numpy pillow torch torchvision
```

如果同时需要人体链路：

```bash
pip install numpy pillow torch torchvision mediapipe
```

### 6. 环境配置的一句话建议

如果你只是第一次跑通仓库，推荐顺序是：

1. 建虚拟环境
2. 安装 `numpy` 和 `pillow`
3. 先跑 `scripts/run_mapping.py --demo ...`
4. 需要人体功能时再装 `mediapipe`
5. 需要视频功能时确认系统有 `ffmpeg`
6. 需要 DigiDogs 推理时再补 `torch` / `torchvision`

## 快速开始

### 方式一：先跑内置宠物 demo

这是最推荐的首次验证方式。

```bash
python3 scripts/run_mapping.py \
  --demo dog_trot_turn \
  --dump-demo-input examples/dog_trot_turn_pet.json \
  --output examples/dog_trot_turn_soulin.json \
  --include-debug
```

输出：

- `examples/dog_trot_turn_pet.json`
- `examples/dog_trot_turn_soulin.json`

### 方式二：跑内置 DigiDogs 3D demo

```bash
python3 scripts/run_mapping.py \
  --demo digidogs_3d \
  --dump-demo-input examples/digidogs_3d_demo.json \
  --output examples/digidogs_3d_soulin.json \
  --include-debug
```

### 方式三：运行测试

```bash
python3 -m unittest discover -s tests -v
```

## 常见使用场景

### 场景 A：你已经有宠物关键点 JSON

直接用 `scripts/run_mapping.py`：

```bash
python3 scripts/run_mapping.py \
  --input /path/to/pet_sequence.json \
  --output /path/to/soulin_output.json \
  --include-debug
```

适合：

- 已有姿态估计结果
- 已有标注后的关键点序列
- 只想验证 retargeting 逻辑

### 场景 B：你有宠物视频 + 对齐姿态文件

使用：`scripts/video_to_pet_action_commands.py`

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video demos/digidogs_00006_stable/00006_images.mp4 \
  --pose-backend digidogs-json \
  --pose-json data/00006.json \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir demos/pet_video_00006_script \
  --name 00006
```

它会在输出目录生成：

- `*_sequence.json`
- `*_action_channels.txt`
- `*_action_commands.json`
- `video_pipeline_report.json`

### 场景 C：你有单目人体视频

使用：`scripts/video_to_human_action_commands.py`

```bash
python3 scripts/video_to_human_action_commands.py \
  --video /path/to/human.mp4 \
  --out-dir demos/human_demo \
  --extract-fps 2 \
  --mapping-strategy stable \
  --human-model models/mediapipe/pose_landmarker_lite.task
```

### 场景 D：你手里只有一批图片帧

先合成视频，再走宠物或人体 pipeline：

```bash
python3 scripts/frames_to_video.py \
  --frames-dir data/00006/images \
  --pattern 'img_*' \
  --fps 30 \
  --output demos/digidogs_00006_stable/00006_images.mp4
```

## 输入输出说明

### 宠物关键点输入格式

映射器接收一个 JSON 对象，基本格式如下：

```json
{
  "schema": "ap10k",
  "fps": 15,
  "frames": [
    {
      "t": 0.0,
      "keypoints": {
        "nose": [194.0, 140.2, 1.0],
        "left_eye": [180.1, 145.0, 1.0],
        "right_eye": [181.0, 153.0, 1.0],
        "neck": [167.0, 149.0, 1.0]
      }
    }
  ]
}
```

说明：

- `fps`：输入轨迹帧率
- `frames`：按时间排序的关键点序列
- `t`：当前帧时间戳，单位秒
- `keypoints`：可以是字典，也可以是列表
- 3D 输入可写成 `[x, y, z, score]`
- 如果 `keypoints` 是列表，通常需要配合 `keypoint_names`
- 当前已支持 `ap10k`、`digidogs32` 等 schema

### 常见输出结果

不同脚本输出略有不同，但通常会包含以下一类或多类文件：

- 机器人轨迹 JSON
- 动作命令 JSON
- 动作通道文本
- 调试中间结果
- pipeline 报告文件

## 功能说明

### 规则映射能力

当前 baseline 的核心映射大致包括：

- 头部相对躯干的朝向变化 -> `neck_yaw`
- 头部上下关系 -> `neck_pitch`
- 头部朝向和角速度 -> 眼球运动
- 身体前进/转向 -> 左右轮命令
- 四肢运动能量 -> 左右翅膀动作

### 2D / 3D 输入同时支持

当输入是 2D 时：

- 一些量是图像平面 proxy
- 更适合快速验证和 baseline 对比

当输入是 3D 时：

- 会构造局部 body frame
- 可以更稳定地计算头部和肢体角度
- 动作语义通常比 2D 更稳定

### 多数据源适配

当前项目已经适配或接入：

- BADJA
- DigiDogs
- LiftPose3D
- 3DDogs
- MV-SyDog
- MediaPipe Human

## Config 怎么切

这个仓库里“切 config”主要有两种方式：

### 方式一：切命令行参数

这是最常用、也最推荐的方式。

不同任务通过不同参数组合来切换配置，例如：

#### 1. 切输入来源

- `--demo`
- `--input`
- `--video`

#### 2. 切姿态后端

在视频脚本里用 `--pose-backend` 切换，例如：

- `badja`
- `digidogs-json`
- `3ddogs-optical`
- `mvsydog-bvh`
- `liftpose3d-json`
- `human-mediapipe`

示例：

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video /path/to/dog.mp4 \
  --pose-backend liftpose3d-json \
  --liftpose3d-json /path/to/lifted_dog.npz \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir demos/pet_liftpose_demo
```

#### 3. 切动作映射风格

通过 `--mapping-strategy` 切换：

- `direct`
- `stable`
- `playful`

一般建议：

- 首次跑通：`stable`
- 想保留更多原始变化：`direct`
- 想让动作更夸张一点：`playful`

#### 4. 切输出时间分辨率

通过以下参数切换：

- `--traj-fps`
- `--fps`
- `--extract-fps`

经验上：

- 值越大，动作越细
- 值越小，动作越稳、越粗粒度

### 方式二：切代码里的 `MapperConfig`

如果你不是只想换输入/输出，而是想调映射超参数，就需要改 `MapperConfig`。

核心位置在：

- `soulin_mapper/mapper.py`

`MapperConfig` 负责定义这类参数：

- 脖子角度范围
- 眼球角度范围
- 轮子速度缩放
- 翅膀振幅
- 平滑或特征缩放相关参数

适合场景：

- 你想改默认映射强度
- 你想让某个关节动作更大/更稳
- 你想针对某类数据做专项调参

如果你要做实验，推荐做法是：

- 先保留默认配置跑通
- 再复制一组参数做对比
- 配合 `examples/` 或 `tests/` 做回归验证

### 方式三：切数据 schema

如果你接入了新的关键点格式，需要在 schema 层切换/扩展：

- `soulin_mapper/schemas.py`

这里负责：

- keypoint 名称归一化
- schema 名称映射
- 别名兼容

如果输入字段和现有格式不一致，通常要先改这一层，再改数据 adapter。

## 推荐工作流

### 只想快速看效果

按这个顺序：

1. 运行 `scripts/run_mapping.py --demo ...`
2. 查看 `examples/` 输出
3. 再换成你自己的 JSON 输入

### 想跑宠物视频

按这个顺序：

1. 准备视频
2. 准备与视频对齐的姿态文件
3. 选择合适的 `--pose-backend`
4. 先用 `--mapping-strategy stable`
5. 调整 `--traj-fps`

### 想跑人体视频

按这个顺序：

1. 准备人体视频
2. 准备 MediaPipe 模型文件
3. 运行 `scripts/video_to_human_action_commands.py`
4. 查看输出命令和中间序列

## 文档索引

建议按主题继续看这些文档：

- `docs/datasets.md`
- `docs/demos.md`
- `docs/modules.md`
- `docs/action_command_mapping.md`
- `docs/pet_pipeline.md`
- `docs/human_pipeline.md`
- `docs/liftpose3d.md`
- `docs/3d_data.md`
- `docs/digidogs_batch.md`

## 目录速览

- `soulin_mapper/`：核心模块
- `scripts/`：命令行入口
- `docs/`：详细说明
- `examples/`：示例输入输出
- `tests/`：单元测试
- `data/`：示例数据
- `deliverables/`：交付材料
- `paper_ppt_assets/`：论文/PPT 相关素材

## 开发与验证

运行单元测试：

```bash
python3 -m unittest discover -s tests -v
```

如果你准备改映射逻辑，建议至少做这三件事：

- 先跑内置 demo
- 再跑对应模块测试
- 最后对比输出 JSON 是否符合预期

## 一句话理解 config 切换

如果你只记一条：

- 日常使用时，优先通过脚本参数切 config
- 需要调映射强度时，改 `soulin_mapper/mapper.py` 里的 `MapperConfig`
- 需要接新数据格式时，改 `soulin_mapper/schemas.py` 和对应 adapter
