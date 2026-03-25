# 3D 数据与落地建议

这份文档只关注一件事：如果要把当前的 2D 宠物动作映射进一步升级成更稳定、可泛化的真实机器人动作，优先应该找哪些 3D 数据。

## 结论先说

当前最现实的 3D 路线不是“先找一个同时覆盖猫和狗、还带完整 3D 运动标注的视频大数据集”，因为这种公开数据很少。更可行的顺序是：

1. **狗优先**：先用 `DigiDogs` 或 `3DDogs` 把 3D mapping 跑通。
2. **猫补齐**：用 `Animal3D` 这类跨物种 3D 数据补 cat 的 3D 先验。
3. **真实家庭场景**：如果要最终服务你们自己的机器人交互，还是应该尽快自采 RGB-D 或多视角数据。
4. **BADJA 升级**：如果短期还想继续沿着 BADJA 走，可以把它和 `SMAL4V/SMALR` 这类 3D 拟合方法结合，先做 pseudo-3D。

## 优先级最高的数据

### 1. DigiDogs

为什么优先：

- 提供 RGB、深度、2D/3D 关键点、分割和相机参数
- 对“把 2D limb swing 变成真实 3D limb angle”最直接

特别适合你现在的原因：

- 你现在已经有 2D -> command mapping baseline
- DigiDogs 能让你把手臂水平角、抬手角、翅尖角从图像 proxy 升成三维几何量

来源：

- https://cvssp.org/data/DigiDogs/

### 2. 3DDogs

为什么优先：

- 有 mocap、RGB-D、IMU 和更真实的运动监督
- 适合第二阶段把规则式 mapping 升成更稳定的 3D retargeting

来源：

- https://cvssp.org/data/3DDogs/

## 用来补“猫”和跨物种 3D 先验的数据

### 3. Animal3D

为什么重要：

- 它不是纯视频动作集，但它提供跨物种 3D pose / mesh 监督
- 对 cat / dog 共用骨架先验和 3D 姿态估计很有价值

适合怎么用：

- 先训练一个更稳的猫狗 3D pose backbone
- 再把结果接到你们自己的家庭视频或 BADJA 视频上

来源：

- https://openaccess.thecvf.com/content/ICCV2021/html/Zeng_Animal3D_A_Comprehensive_Large-Scale_Dataset_for_Animal_3D_Pose_Estimation_ICCV_2021_paper.html

## 沿 BADJA 继续走的 3D 方案

### 4. SMAL4V / SMALR 方向

为什么值得考虑：

- BADJA 已经是你现在最顺手的 2D 起点
- 这条路线可以把 2D 关键点和视频先拟合成四足动物 3D body / pose，再去做 mapping

适合怎么用：

- 不把它当成“现成 3D 数据集”
- 而是把它当成“把已有 2D 数据升成 pseudo-3D 的工具链”

来源：

- https://arxiv.org/abs/2303.17934

## 我建议的工程顺序

如果目标是尽快把 3D mapping 真做起来，建议顺序是：

1. 先用 `DigiDogs` 定义 3D limb / head / torso 的统一表示。
2. 把当前 `look / waveleft / waveright` 的映射规则改成基于 3D 向量和关节角。
3. 用 `3DDogs` 验证真实运动下是否稳定。
4. 再用 `Animal3D` 或自采 RGB-D 去补 cat。
5. 如果仍然需要跟 BADJA 保持连续性，再接 `SMAL4V` 这类方法做 2D -> pseudo-3D。

## 对当前命令接口最关键的 3D 量

和你现在的真实机器人命令最相关的，不是“整只动物的完整 mesh”，而是下面这些 3D 几何量：

- 头相对躯干的 yaw / pitch / roll
- 左前肢相对肩部的 3D swing / lift
- 右前肢相对肩部的 3D swing / lift
- 前肢肘关节 bend，用来映射 wingtip
- 躯干速度和转向，用来决定命令分段时长和节奏

只要这些量稳定，3D mapping 就已经能明显比现在的 2D proxy 更靠谱。
