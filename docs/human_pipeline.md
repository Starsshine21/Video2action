# 单目人体视频到动作指令 Pipeline

当前项目已经支持一条最小可用的人体视频链路：

`单目视频 -> 切帧 -> MediaPipe 3D 人体关键点 -> look / waveleft / waveright 指令`

对外的主入口约定保持为：

`输入一个视频 -> 输出一段 traj`

至于内部是直接处理视频还是先切帧，当前实现会自动选择现有最直接的方式。对于人体链路，目前仍是先抽帧再跑 MediaPipe；如果后续改成直接处理视频流，入口脚本不需要变。

## 入口脚本

推荐独立脚本：

- `scripts/video_to_human_action_commands.py`

通用脚本：

- `scripts/video_to_action_commands.py`

关键后端：

- `--pose-backend human-mediapipe`

如果你手里本来就是一批 frame，需要先合成视频，再走这条主 pipeline，单独使用：

- `scripts/frames_to_video.py`

## 输出文件

运行后会在输出目录生成：

- `frames/`
  - 抽出的逐帧 PNG
- `*_sequence.json`
  - 每帧人体关键点序列
- `*_robot_commands.json`
  - 新机器人控制格式
  - 包含：
    - `neck_commands`
    - `wing_action.pose_1..pose_n`
- `*_action_channels.txt`
  - 旧版调试文本
- `*_action_commands.json`
  - 旧版结构化动作结果
- `video_pipeline_report.json`
  - 抽帧和导出过程的报告

## 推荐命令

```bash
python3 scripts/video_to_human_action_commands.py \
  --video /path/to/human.mp4 \
  --out-dir demos/human_demo \
  --extract-fps 2 \
  --mapping-strategy stable \
  --human-model models/mediapipe/pose_landmarker_lite.task
```

## 关键参数

- `--pose-backend human-mediapipe`
  - 使用 MediaPipe 对抽帧结果做单目人体关键点检测
- `--mapping-strategy direct|stable|expressive`
  - `direct`：直接几何映射
  - `stable`：在 `direct` 输出上做时间平滑
  - `expressive`：更夸张的人类动作映射，幅度更大，并保留平滑
- `--no-navigation`
  - 第一行输出为 `empty`，只保留 `look / waveleft / waveright`
- `--fps`
  - 手动覆盖视频帧率；不传时优先使用 `ffprobe` 自动探测
- `--extract-fps`
  - 视频抽帧频率，默认 `2`
  - 也就是大约 `1s` 抽 `2` 张
  - 如果你想更稀疏，可以改成 `1`
  - 如果你想更密，可以改成 `4` 或更高
- `--human-min-visibility`
  - MediaPipe landmark 的最小可见性阈值，默认 `0.35`
- `--human-model`
  - 当环境里的 MediaPipe 只提供 `tasks` API 时，指定 `PoseLandmarker` 的 `.task` 模型路径
  - 当前项目默认模型位置建议为 `models/mediapipe/pose_landmarker_lite.task`

## 当前人体关键点映射

MediaPipe 33 点里当前主要使用：

- `nose`
- `left/right_eye`
- `left/right_ear`
- `left/right_shoulder`
- `left/right_elbow`
- `left/right_wrist`
- `left/right_hip`

内部 canonical 名称会对齐到现有动作导出逻辑：

- `left/right_wrist -> left/right_front_paw`
- `left/right_shoulder -> left/right_shoulder`
- `left/right_elbow -> left/right_elbow`
- `left/right_hip -> left/right_hip`
- `neck -> midpoint(left_shoulder, right_shoulder)`

## 当前人体动作定义

头部：

- `look.h`
  - 头相对躯干前向的左右偏航
- `look.v`
  - 鼻子相对脖子沿躯干竖直方向的抬头量
- `look.tilt`
  - 头部 roll，相对基线校正后输出

手臂：

- `waveleft/right.h`
  - 大臂相对肩膀沿躯干前向的位移
- `waveleft/right.v`
  - 大臂相对肩膀沿躯干竖直方向的抬升
- `waveleft/right.wingtip`
  - 小臂相对肘部沿躯干竖直方向的抬升

## 新机器人输出格式

当前人类链路会额外生成：

- `*_robot_commands.json`

它包含两部分：

- `neck_commands`
  - 每一步一个脖子控制对象
  - 格式：
    - `type = "neek"`
    - `priority = 50`
    - `cmd_hed.angular_y`
    - `cmd_hed.angular_z`
- `wing_action`
  - 一个动作对象
  - 内部包含：
    - `pose_1`
    - `pose_2`
    - ...
  - 每个 `pose_i` 都有：
    - `l_root / r_root`
    - `l_mid / r_mid`
    - `l_tip / r_tip`

机器人关节对应关系：

- `root`
  - 对应人体大臂前后摆动，也就是 `waveleft/right.h`
- `mid`
  - 对应人体大臂上下摆动，也就是 `waveleft/right.v`
- `tip`
  - 对应人体小臂上下摆动，也就是 `waveleft/right.wingtip`

为了在没有显式时间字段的情况下保持姿势持续时间，代码会先做统一分段和合并，再按段时长把相同姿势重复多次。也就是说：

- 段越长
  - 相同的 neck / pose 会重复越多次
- 头部和翅膀的步数始终一致
  - `len(neck_commands) == pose 数量`

## 依赖

至少需要：

- `ffmpeg`
- `mediapipe`
- `numpy`
- `Pillow`

安装 MediaPipe：

```bash
pip3 install mediapipe
```

如果当前环境中的 MediaPipe 只有新 `tasks` API，则还需要下载模型：

```bash
mkdir -p models/mediapipe
curl -L https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task \
  -o models/mediapipe/pose_landmarker_lite.task
```
