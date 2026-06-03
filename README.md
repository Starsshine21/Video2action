# video2act

`video2act` 用于把**相机/视频输入**转换成**机器人动作指令**，当前仓库主线聚焦在“人体动作 -> Soulin 机器人指令 -> ROS2 输出”。

主流程如下：

```text
相机 / 视频
  -> 录制或抽帧
  -> MediaPipe 人体姿态推理
  -> 动作映射（neck / wing）
  -> ROS2 话题输出
```

当前推荐入口是 `run_video2act_pipeline.py`，它负责把录制、推理、动作生成和发送串起来。

## 仓库结构

### 顶层主程序

- `run_video2act_pipeline.py`
  - 总控脚本，负责完整流水线：启动相机、录制、转换动作、发送到 ROS2。
  - 支持实时流式输出，也支持直接处理已有视频。
- `camera_start.sh`
  - 相机启动脚本。
  - 后台模式下会同时拉起相机节点、待命录制器、人体推理守护进程、机器人输出守护进程。
- `video2act_env.sh`
  - 环境初始化脚本。
  - 负责 `source` TROS/机器人工作区，并设置相机相关环境变量。
- `image_to_video_recoder.py`
  - 从 ROS 图像话题录制帧，并可合成为视频。
- `warm_image_recorder.py`
  - 常驻待命录制器；平时只订阅不落盘，收到控制文件后开始保存帧。
- `human_inference_daemon.py`
  - 常驻人体姿态推理守护进程，供主流程复用，降低首包推理延迟。
- `robot_output_daemon.py`
  - 常驻机器人输出守护进程，降低发送动作时的 ROS 冷启动延迟。
- `send.py`
  - 将生成的 `neck_action` / `wing_action` 发布到 ROS2 话题。

### `scripts/`

`scripts/` 下是批处理、调试和单功能工具：

- `scripts/video_to_human_action_commands.py`
  - 将视频或帧目录转换为人体动作命令，是总控脚本最核心的转换器之一。
- `scripts/video_to_action_commands.py`
  - 更通用的视频转动作脚本，支持多种 pose backend。
- `scripts/run_mapping.py`
  - 仅执行关键点到动作指令的映射。
- `scripts/export_action_commands.py`
  - 导出动作命令结果。
- `scripts/frames_to_video.py`
  - 将帧目录重新合成为视频。
- `scripts/debug_human_image_mapping.py`
  - 用于调试人体关键点与动作映射结果。
- 其余脚本主要用于演示、数据处理和专项实验。

### `soulin_mapper/`

`soulin_mapper/` 是动作映射核心库，包含：

- `human.py`：人体姿态推理与人体关键点处理。
- `mapper.py`、`action_commands.py`：将关键点映射为机器人动作指令。
- `video.py`：抽帧、视频处理等工具。
- `render.py`、`demo.py`：可视化和示例。
- `badja.py`、`digidogs.py`、`mvsydog.py`、`threedogs.py`：不同数据源/骨架后端适配。

## 推荐启动方式

## 1. 一条命令跑完整流程

最常用：启动相机、录制、边推理边输出。

```bash
python3 run_video2act_pipeline.py --fps 6
```

默认行为：

- 若未指定 `--video`，会走相机录制流程。
- 若未指定 `--reuse-camera`，会尝试通过 `camera_start.sh` 启动相机及后台守护进程。
- 录制开始后会尽快启动转换与发送，尽量降低端到端延迟。

适合日常使用和现场演示。

## 2. 先单独启动相机，再复用后台服务

如果你希望把相机、待命录制器、推理守护进程提前拉起：

```bash
bash camera_start.sh
```

然后在另一个终端执行：

```bash
python3 run_video2act_pipeline.py --reuse-camera --fps 6
```

这样可以：

- 复用已经启动好的相机 ROS 节点。
- 复用常驻录制器，减少等待首帧时间。
- 复用人体推理/机器人发送守护进程，降低冷启动开销。

## 3. 直接处理已有视频

如果不走相机，只处理本地视频：

```bash
python3 run_video2act_pipeline.py --video /path/to/demo.mp4 --fps 6
```

适合离线调试、复现实验结果和参数对比。

## 4. 调整机器人动作播放速度

```bash
python3 run_video2act_pipeline.py --fps 6 --speed 0.5
```

说明：

- `--speed 1.0`：原速。
- `--speed 0.5`：半速播放，总时长约为原来的 2 倍。
- `--speed 2.0`：两倍速播放，总时长约为原来的一半。

## `run_video2act_pipeline.py` 用法

基本形式：

```bash
python3 run_video2act_pipeline.py [参数]
```

### 常用参数

- `--video`
  - 输入已有视频，跳过相机启动与录制。
- `--reuse-camera`
  - 复用已启动的相机与后台守护进程，不再执行 `camera_start.sh`。
- `--camera-warmup`
  - 启动相机后，正式录制前额外等待的秒数。
- `--record-topic`
  - 录制使用的 ROS 图像话题，默认通常为 `/image_web`。
- `--record-fps`
  - 录制器保存帧时的目标采样频率。
- `--fps`
  - 目标动作帧率；既影响抽帧，也影响 neck 指令发送节奏。
- `--extract-fps`
  - 高级选项；手动覆盖视频抽帧频率。
- `--mapping-strategy {direct,stable,expressive}`
  - 动作映射风格：
    - `direct`：直接。
    - `stable`：更稳，通常更适合默认使用。
    - `expressive`：动作更夸张。
- `--human-model`
  - MediaPipe `PoseLandmarker` 的 `.task` 模型路径。
- `--human-max-long-side`
  - 推理前缩放图像长边，控制速度和显存/内存占用；设为 `0` 表示不缩放。
- `--speed`
  - 输出动作的播放倍速。
- `--stream-output` / `--no-stream-output`
  - 是否启用“边录制边转换边输出”。
- `--stream-buffer-seconds`
  - 开始输出前预缓冲多少秒动作。
- `--inference-workers`
  - MediaPipe 并行推理 worker 数量。
- `--inference-chunk-size`
  - 每个推理 worker 每批处理多少帧。
- `--wing-topic` / `--neck-topic`
  - ROS2 发布动作的目标话题。
- `--dry-run-send`
  - 只生成并打印/准备动作，不真正发到机器人。
- `--print-send-payload`
  - 打印发送 payload，方便联调。
- `--show-send-logs`
  - 显示发送阶段的详细日志。

### 常见组合

实时相机模式：

```bash
python3 run_video2act_pipeline.py --fps 6 --mapping-strategy stable
```

实时相机模式但不真正下发机器人：

```bash
python3 run_video2act_pipeline.py --fps 6 --dry-run-send
```

离线视频模式：

```bash
python3 run_video2act_pipeline.py --video ./demo.mp4 --fps 6 --mapping-strategy expressive
```

## `camera_start.sh` 用法

前台启动：

```bash
bash camera_start.sh foreground
```

后台启动：

```bash
bash camera_start.sh
```

后台模式的作用：

- 启动相机 ROS 节点。
- 启动常驻待命录制器。
- 启动 `human_inference_daemon.py`。
- 启动 `robot_output_daemon.py`。
- 等待图像话题 ready 后再返回，方便后续直接复用。

如果只是希望提前把依赖服务热起来，推荐后台模式；如果只想单独看相机节点日志，可用前台模式。

## 环境配置要点

这个仓库依赖本地 ROS/TROS 环境和若干 Python 包，重点先看 `video2act_env.sh`。

### 1. 先检查 `video2act_env.sh`

脚本里默认使用如下环境变量；如果你的机器路径不同，建议在 shell 中先导出覆盖值，或者直接修改脚本默认值：

- `VIDEO2ACT_TROS_SETUP`
  - 默认：`/opt/tros/humble/setup.bash`
- `VIDEO2ACT_ROBOT_SETUP`
  - 默认：`/home/sunrise/companion_robot/install/setup.bash`
- `VIDEO2ACT_WORK_DIR`
  - 默认：`/home/sunrise/test`
  - 相机启动后会切换到这个目录再执行 ROS launch。
- `VIDEO2ACT_DISPLAY`
  - 默认：`:0.0`
- `VIDEO2ACT_MONO_LIB_DIR`
  - 默认：`/home/sunrise/companion_robot/install/mono2d_body_detect/lib`
  - 如果目录存在，会自动加入 `LD_LIBRARY_PATH`。

推荐做法：

```bash
export VIDEO2ACT_TROS_SETUP=/opt/tros/humble/setup.bash
export VIDEO2ACT_ROBOT_SETUP=/path/to/your_robot_ws/install/setup.bash
export VIDEO2ACT_WORK_DIR=/path/to/camera_workspace
export VIDEO2ACT_DISPLAY=:0.0
export VIDEO2ACT_MONO_LIB_DIR=/path/to/mono2d_body_detect/lib
```

然后执行：

```bash
source ./video2act_env.sh
```

如果这里就报错，后续 `camera_start.sh` 和总控脚本基本也无法正常工作。

### 2. Python 环境

从代码依赖看，至少需要以下 Python 包：

- `mediapipe`
- `opencv-python`
- `numpy`
- `Pillow`
- ROS2 Python 侧常见包：`rclpy`、消息定义相关包、`cv_bridge`

建议使用独立环境，并保证运行 `python3` 时可直接导入这些包。

最少验证命令：

```bash
python3 -c "import mediapipe, cv2, numpy, PIL; print('python deps ok')"
```

### 3. MediaPipe 模型文件

人体推理默认模型路径为：

```text
models/mediapipe/pose_landmarker_lite.task
```

如果模型不在默认位置，启动时通过 `--human-model` 显式指定，例如：

```bash
python3 run_video2act_pipeline.py \
  --fps 6 \
  --human-model /path/to/pose_landmarker_lite.task
```

### 4. ROS2 运行前检查

建议至少确认：

- `ros2` 命令可用。
- 相机 launch 包 `mono2d_body_detect` 已正确安装。
- 图像话题存在，默认主流程录制使用 `/image_web`。
- 机器人接收话题可用，默认发送到 neck / wing 对应 ROS2 topic。

可用以下方式做快速检查：

```bash
source ./video2act_env.sh
ros2 topic list
```

如果看不到图像话题或机器人动作话题，优先检查工作区是否正确 `source`。

## 输出与中间结果

运行过程中通常会产生两类结果：

- 录制结果：帧目录、合成视频、录制 manifest。
- 动作结果：按视频名创建的动作输出目录，内含 neck / wing 动作及相关中间文件。

如果你显式指定了：

- `--recording-dir`：录制结果会写到该目录。
- `--action-out-root`：动作输出会写到该目录下的子目录。

建议把这两个目录指向有充足空间的位置，便于清理和留档。

## 常见问题

### 1. `video2act_env.sh` 报缺少 setup 文件

说明 `VIDEO2ACT_TROS_SETUP` 或 `VIDEO2ACT_ROBOT_SETUP` 路径不对。先修正环境变量，再重新 `source`。

### 2. 相机能启动，但没有录到图

优先检查：

- `--record-topic` 是否和实际图像话题一致。
- `ros2 topic list` 是否存在 `/image_web`。
- `cv_bridge`、图像消息类型是否正常。

### 3. 推理报错或首包太慢

优先检查：

- `mediapipe` 是否安装成功。
- `.task` 模型路径是否存在。
- 是否先执行 `bash camera_start.sh` 预热守护进程，再用 `--reuse-camera` 运行总控脚本。

## 建议使用顺序

第一次在新机器部署时，建议按下面顺序验证：

1. `source ./video2act_env.sh`
2. `bash camera_start.sh foreground`
3. 确认图像话题正常
4. `bash camera_start.sh` 启动后台服务
5. `python3 run_video2act_pipeline.py --reuse-camera --fps 6 --dry-run-send`
6. 确认动作生成正常后，再去掉 `--dry-run-send`

这样更容易定位问题是在环境、相机、推理还是发送阶段。
