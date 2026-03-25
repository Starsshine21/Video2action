# 2D / 3D 动作到真实机器人命令的映射

这份文档描述当前已经实现的内容：如何把 2D 或 3D 宠物关键点轨迹导出成 `AI_action2_FV` 真实机器人当前支持的动作指令格式。

## 当前输出目标

目标命令格式来自 [robot_action_commands.md](/home/yrz/soulin/AI_action2_FV/robot_action_commands.md)：

- `look:h:v:tilt:t`
- `waveleft:h:v:wingtip:t`
- `waveright:h:v:wingtip:t`

导出的文本是 Unity 当前 parser 可直接消费的 5 行格式：

```text
empty
<look channel>
<waveleft channel>
<waveright channel>
straight
```

## 现在已经实现了什么

核心实现文件：

- [soulin_mapper/action_commands.py](/home/yrz/soulin/soulin_mapper/action_commands.py)
- [scripts/export_action_commands.py](/home/yrz/soulin/scripts/export_action_commands.py)

它做的事情是：

1. 读取宠物关键点轨迹
2. 提取头部、身体、前肢的几何特征
3. 映射成 `look / waveleft / waveright`
4. 把逐帧结果压缩成一段段原子动作
5. 导出成 Unity 可直接使用的 channel 文本和 JSON

## 当前映射规则

### 头部 `look`

- `look.h`
  - 来自宠物头部相对躯干的左右朝向
- `look.v`
  - 2D 时来自鼻子相对脖子的高度变化，并做序列内 baseline 校正
  - 3D 时来自头相对躯干局部坐标系的竖直分量
- `look.tilt`
  - 2D 时优先来自双耳或肩线的倾斜 proxy
  - 3D 时优先来自头部 roll
  - 再叠加一点前肢左右不对称

### 左右手 `waveleft / waveright`

- `h`
  - 来自前爪相对肩膀沿身体前向轴的前后摆动
- `v`
  - 2D 时来自图像里前爪相对肩膀的抬起程度
  - 3D 时来自前爪相对肩膀沿 body-up 方向的抬起程度
  - 两种情况下都会做序列内 stance baseline 校正
- `wingtip`
  - 来自肘关节弯曲程度相对 baseline 的变化
  - 2D / 3D 都支持，3D 下会直接用三维关节夹角

### 时间分段

- 默认把逐帧结果按约 `0.5s` 分段
- 相邻分段如果角度差很小，会自动合并，避免指令太碎

## 已导出的样例

导出位置在 Unity 项目里：

### `rs_dog`

- [rs_dog_action_channels.txt](/home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/rs_dog/rs_dog_action_channels.txt)
- [rs_dog_action_commands.json](/home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/rs_dog/rs_dog_action_commands.json)

### `cat_jump`

- [cat_jump_action_channels.txt](/home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/cat_jump/cat_jump_action_channels.txt)
- [cat_jump_action_commands.json](/home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/cat_jump/cat_jump_action_commands.json)

## 如何重新导出

导出 `rs_dog`：

```bash
python3 scripts/export_action_commands.py \
  --input data/badja/rs_dog.json \
  --input-type badja \
  --fps 10 \
  --out-dir /home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/rs_dog
```

导出 DigiDogs 风格 3D 序列：

```bash
python3 scripts/export_action_commands.py \
  --input examples/digidogs_3d_demo.json \
  --input-type digidogs \
  --fps 15 \
  --out-dir /home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/digidogs_3d_demo
```

导出 `cat_jump`：

```bash
python3 scripts/export_action_commands.py \
  --input data/badja/cat_jump.json \
  --input-type badja \
  --fps 8 \
  --out-dir /home/yrz/soulin/AI_action2_FV/Assets/StreamingAssets/pet_motion_demos/cat_jump
```

## 当前局限

这套 mapping 现在已经够做第一轮 Unity 验证，但还不是最终版本。

主要局限有：

- 2D 路径里，`look.tilt` 仍然是图像上的 proxy，不是真实 roll
- DigiDogs adapter 目前假设输入已经整理成 32 点 3D JSON 序列，还没直接读取官方原始目录结构
- 3DDogs 还没有单独写 adapter，但新的 3D body-frame mapping 已经能复用

所以接下来最值得做的升级，就是把这些 proxy 换成真正的 3D 向量和关节角。
