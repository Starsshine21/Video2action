# Soulin 宠物轨迹到机器人轨迹映射

这个项目实现了一个最小可运行的规则式 baseline，用于把猫狗的关键点轨迹映射成 Soulin 机器人的控制轨迹。
现在同时支持：

- 基于 BADJA 的 2D 关键点输入
- 基于 DigiDogs 风格的 3D 关键点输入

当前支持输出的机器人自由度有：

- `neck_yaw`、`neck_pitch`
- `left_eye_yaw`、`left_eye_pitch`
- `right_eye_yaw`、`right_eye_pitch`
- `left_wheel_cmd`、`right_wheel_cmd`
- `left_wing`、`right_wing`

这个版本故意保持简单，目标不是一次性解决完整 retargeting，而是先快速验证：

- 哪些动物运动特征值得保留
- 哪些特征映射到 Soulin 上最有表现力
- 后续应优先投入 2D 规则映射、3D 重建还是学习式 retargeting

## 快速开始

运行内置的狗小跑 demo，并同时导出宠物关键点轨迹和机器人轨迹：

```bash
python3 scripts/run_mapping.py \
  --demo dog_trot_turn \
  --dump-demo-input examples/dog_trot_turn_pet.json \
  --output examples/dog_trot_turn_soulin.json \
  --include-debug
```

运行内置的 DigiDogs 风格 3D demo：

```bash
python3 scripts/run_mapping.py \
  --demo digidogs_3d \
  --dump-demo-input examples/digidogs_3d_demo.json \
  --output examples/digidogs_3d_soulin.json \
  --include-debug
```

运行测试：

```bash
python3 -m unittest discover -s tests -v
```

## 输入格式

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

- `fps` 表示输入轨迹帧率
- `frames` 是按时间排序的关键点序列
- `t` 是当前帧时间戳，单位秒
- `keypoints` 既可以是 `name -> [x, y, score]` 的字典，也可以是列表形式
- 如果是 3D 输入，可以写成 `name -> [x, y, z, score]` 或带 `x/y/z/score` 字段的对象
- 如果 `keypoints` 是列表，则需要同时提供 `keypoint_names`，或者把 `schema` 设为当前已支持的 `ap10k`
- 当前也支持 `digidogs32` 这种 32 点狗骨架 schema

当前 baseline 识别的规范化关键点名称包括：

- `nose`、`left_eye`、`right_eye`
- `neck`、`throat`、`withers`、`root_tail`
- `left_shoulder`、`right_shoulder`、`left_elbow`、`right_elbow`
- `left_front_paw`、`right_front_paw`
- `left_hip`、`right_hip`、`left_knee`、`right_knee`
- `left_back_paw`、`right_back_paw`
- `left_ear`、`right_ear`、`chin`

## 映射逻辑

当前规则映射大致如下：

- 头部相对躯干的朝向变化映射到 `neck_yaw`
- 鼻子和眼睛的上下关系映射到 `neck_pitch`
- 眼球自由度跟随脖子，并叠加一个小的头部角速度项
- 躯干前进速度和身体转向变化映射到左右轮速度命令
- 四肢运动能量驱动翅膀拍动，前肢左右不对称和转向会影响左右翅膀差异

当输入是 2D 时：

- 轮速本质上是图像平面上的 proxy，不是严格物理速度
- `pitch` 也是基于 2D 几何关系推出来的代理量

当输入是 3D 时：

- 躯干前向、左右向、竖直向会先组成一个局部 body frame
- 头部 `yaw / pitch / roll`、前肢 swing、抬手高度、肘部弯曲都基于 3D 向量计算
- `look / waveleft / waveright` 不再依赖单目图像平面的高度 proxy

## 文档索引

- 数据集说明：[docs/datasets.md](/home/yrz/soulin/docs/datasets.md)
- 模块说明：[docs/modules.md](/home/yrz/soulin/docs/modules.md)
- Demo 说明：[docs/demos.md](/home/yrz/soulin/docs/demos.md)
- 动作命令映射：[docs/action_command_mapping.md](/home/yrz/soulin/docs/action_command_mapping.md)
- 3D 数据说明：[docs/3d_data.md](/home/yrz/soulin/docs/3d_data.md)

对人的动作映射：
```bash
python3 scripts/video_to_human_action_commands.py \
  --video /path/to/human.mp4 \
  --out-dir demos/human_demo \
  --extract-fps 2 \
  --mapping-strategy stable \
  --human-model models/mediapipe/pose_landmarker_lite.task

```