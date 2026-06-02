# 猫狗视频到动作指令 Pipeline

当前项目已经把猫狗链路也整理成和人类链路一致的外部约定：

`输入一个视频 -> 输出一段 traj`

需要说明的是，猫狗这条链路目前**不是直接从 RGB 视频里做宠物 pose 估计**。  
它依赖一份**和视频对齐的姿态标注/骨架文件**，再把这份姿态序列映射成：

- `look`
- `waveleft`
- `waveright`

如果你手里原本是一批 frame，先用：

- `scripts/frames_to_video.py`

把图像拼成视频，再调用下面的主脚本。

## 主入口

- `scripts/video_to_pet_action_commands.py`

## 输出文件

运行后会在输出目录生成：

- `*_sequence.json`
  - 重采样后的宠物关键点序列
- `*_action_channels.txt`
  - 机器人可直接读取的动作指令
- `*_action_commands.json`
  - 结构化动作结果
- `video_pipeline_report.json`
  - 输入视频、姿态后端、原始 fps、目标 traj fps 等报告

## 关键参数

- `--video`
  - 输入视频路径
- `--out-dir`
  - 输出目录
- `--pose-backend`
  - 姿态来源后端
  - 当前支持：
    - `badja`
    - `digidogs-json`
    - `3ddogs-optical`
    - `mvsydog-bvh`
    - `liftpose3d-json`
- `--traj-fps` / `--fps`
  - 输出 traj 的时间分辨率
  - 默认 `2`
  - 意思是大约 `1s` 取 `2` 个动作采样点
  - 这个值越大，动作越细；越小，动作越粗
- `--mapping-strategy`
  - `direct | stable | playful`
  - 一般推荐 `stable`
- `--emit-navigation`
  - 是否输出第一行导航
  - 默认不输出

## 推荐命令

### DigiDogs 原始数据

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

### BADJA

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video raw/badja/rs_dog.gif \
  --pose-backend badja \
  --badja-json data/badja/rs_dog.json \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir demos/pet_badja_rs_dog \
  --name rs_dog
```

### 3DDogs

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video /path/to/3ddogs_clip.mp4 \
  --pose-backend 3ddogs-optical \
  --optical-txt /path/to/optical_sync_align.txt \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir demos/pet_3ddogs_demo
```

### MV-SyDog

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video /path/to/dog2_jump_cam006.mp4 \
  --pose-backend mvsydog-bvh \
  --bvh /path/to/dog2_jump_ms_13_50.bvh \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir demos/pet_mvsydog_demo
```

### LiftPose3D 输出

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video /path/to/dog.mp4 \
  --pose-backend liftpose3d-json \
  --liftpose3d-json /path/to/lifted_dog.npz \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir demos/pet_liftpose_demo
```

## 说明

- 这条脚本不会重新做宠物检测或 3D 重建。
- 它做的是：
  - 读取一段视频对应的现成姿态序列
  - 按你指定的 `traj-fps` 重采样
  - 输出动作指令
- 如果 3D 来自 LiftPose3D，也是在这里作为外部 3D 结果接入。
- 所以：
  - `视频` 负责给后续演示或回放使用
  - `姿态标注` 负责真正决定动作轨迹

## 帧序列转视频

如果数据集原本给的是一批图片，比如 DigiDogs：

```bash
python3 scripts/frames_to_video.py \
  --frames-dir data/00006/images \
  --pattern 'img_*' \
  --fps 30 \
  --output demos/digidogs_00006_stable/00006_images.mp4
```

慢动作：

```bash
python3 scripts/frames_to_video.py \
  --frames-dir data/00006/images \
  --pattern 'img_*' \
  --fps 30 \
  --slow-factor 2.0 \
  --output demos/digidogs_00006_stable_slow/00006_images_slow.mp4
```
