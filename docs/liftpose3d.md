# LiftPose3D 接入评估

这份文档只讨论一件事：能不能把 `LiftPose3D` 接到当前宠物 pipeline，让海量 2D 动物数据先 lift 成 3D，再复用现有动作导出。

## 结论

可以接，但它更适合被当成一个**需要少量配对 2D/3D 数据训练的 lifting 模块**，不是现成的零样本狗猫 2D -> 3D 推理器。

对当前仓库，最现实的接法是：

1. 用本地 `DigiDogs` 原始发布中的 `2DCoordinates.log + 3DCoordinates.log` 生成配对训练数据。
2. 把这份配对数据喂给外部 `LiftPose3D` 工程训练一个狗的 lifter。
3. 推理阶段让 2D 检测器先输出和训练时一致的 canonical 动物关键点。
4. 把 lift 出来的 3D JSON/NPZ 直接喂回当前 `ActionCommandMapper`。

## 为什么当前项目适合这样接

当前动物动作导出并不要求完整 mesh。
真正需要稳定的，是：

- `neck / nose / root_tail` 定义出的头和躯干几何
- 前肢相对肩膀的前后摆动和抬起程度
- 前肢肘部弯曲
- 躯干整体位移和朝向

这正是 `LiftPose3D` 适合提供的那类中间 3D 关节结果。

## 这次在仓库里补了什么

新增动物专用文件：

- `soulin_mapper/liftpose3d.py`
  - 读取 DigiDogs 原始 `2D/3D` 对
  - 导出 LiftPose3D 训练用 `.npz`
  - 读取外部 LiftPose3D 推理后的 `JSON/NPZ`
  - 转回当前 pet pipeline 可直接消费的 canonical 3D sequence
- `scripts/prepare_liftpose3d_dataset.py`
  - 扫描或指定 DigiDogs 原始序列，导出训练包

同时扩展了动物入口：

- `scripts/video_to_pet_action_commands.py`
- `scripts/video_to_action_commands.py`
- `scripts/export_action_commands.py`

新后端 / 输入类型：

- `liftpose3d-json`
- `liftpose3d`

## 当前采用的 canonical 狗关节

为了避免训练时强绑定 DigiDogs 原始 41 点，当前导出的 lifting 关节是较小的一套 canonical 狗骨架：

- `neck`
- `nose`
- `left/right_shoulder`
- `left/right_elbow`
- `left/right_front_paw`
- `root_tail`
- `left/right_hip`
- `left/right_knee`
- `left/right_back_paw`

推荐 root：

- `neck`
- `root_tail`

这样做的好处是：

- 下游直接对齐当前动作导出逻辑
- 后续更容易把 BADJA / AP-10K / 自己的 2D 检测结果映射进来
- 不必要求真实视频也产出 DigiDogs 原始 41 点

## 使用方法

### 1. 生成 LiftPose3D 训练包

```bash
python3 scripts/prepare_liftpose3d_dataset.py \
  --sequence 00006 \
  --sequence 00031 \
  --output /tmp/digidogs_liftpose_train.npz
```

如果不传 `--sequence`，会自动扫描 `data/` 下同时包含 `2DCoordinates.log` 和 `3DCoordinates.log` 的目录。

输出：

- `*.npz`
  - `positions_2d`
  - `positions_3d`
  - `visibility`
  - `joint_names`
  - `frame_times`
  - `frame_sequence_ids`
- `*.meta.json`
  - root、target set、joint 可见性统计等元数据

### 2. 外部训练 / 推理 LiftPose3D

当前仓库**没有内置** LiftPose3D 的训练代码和权重。
建议把上一步导出的 `npz` 喂给外部 LiftPose3D 项目训练。

### 3. 把 lift 后的 3D 结果接回当前 pipeline

如果你已经拿到 LiftPose3D 输出的 `JSON` 或 `NPZ`：

```bash
python3 scripts/export_action_commands.py \
  --input /path/to/lifted_dog.npz \
  --input-type liftpose3d \
  --out-dir /tmp/liftpose_commands
```

或者接视频主入口：

```bash
python3 scripts/video_to_pet_action_commands.py \
  --video /path/to/dog.mp4 \
  --pose-backend liftpose3d-json \
  --liftpose3d-json /path/to/lifted_dog.npz \
  --traj-fps 2 \
  --mapping-strategy stable \
  --out-dir /tmp/pet_liftpose_demo
```

## 真实落地时最重要的限制

### 1. 2D schema 一致性

这是最关键的限制。

训练时喂给 LiftPose3D 的 2D 关节定义，必须和推理时尽量一致。

所以更推荐：

- 先把 DigiDogs 原始 2D/3D 折叠成当前 canonical 狗关节
- 再训练 lifter

而不是直接对原始 41 点训练。

### 2. 合成到真实的 domain gap

当前最容易起步的配对 2D/3D 数据来自 DigiDogs，它是合成数据。
如果后面要上真实家庭视频，建议：

- 先用少量真实 3D 或伪 3D 数据微调
- 或至少在 2D 检测器侧做真实域适配

### 3. 头部 roll 信息仍然有限

当前 canonical lifting 关节没有强依赖耳朵和眼睛。
这意味着：

- `look.h`
- `look.v`
- 前肢相关 `waveleft / waveright`

会明显受益。

但头部 `roll` 仍然可能不如带耳朵的全关节 3D 稳定。

## 和 human mapping 的边界

这次接入只增加了动物侧的：

- 数据准备
- 3D 结果加载
- pet pipeline 入口

没有改人类的映射逻辑。
