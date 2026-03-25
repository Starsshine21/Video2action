# 模块说明

这份文档介绍项目里每个主要模块的职责、输入输出和它们之间的调用关系。

## 总体调用链

整个项目的执行链路如下：

1. `scripts/run_mapping.py` 作为命令行入口读取输入
2. 如果指定 `--demo`，则调用 `soulin_mapper/demo.py` 生成一段合成宠物关键点轨迹
3. `soulin_mapper/mapper.py` 负责把关键点轨迹转换成 Soulin 机器人轨迹
4. `soulin_mapper/schemas.py` 负责关键点名称和 schema 的归一化
5. 输出结果保存为 JSON

## 模块逐个说明

### `scripts/run_mapping.py`

作用：

- 项目的命令行入口
- 接收 `--input` 或 `--demo`
- 调用映射器生成机器人轨迹
- 把输出写到 JSON 文件

你一般会直接运行它：

```bash
python3 scripts/run_mapping.py --demo dog_trot_turn --output examples/out.json
```

它做的事情比较薄，主要是把外部输入接到内部模块。

### `soulin_mapper/__init__.py`

作用：

- 包导出入口
- 对外暴露最核心的类和函数

当前导出了：

- `SoulinMapper`
- `MapperConfig`
- `generate_dog_trot_turn_demo`
- `generate_digidogs_3d_demo`
- `load_badja_sequence`
- `load_digidogs_sequence`

意义：

- 外部脚本不需要知道内部文件结构，直接从 `soulin_mapper` 导入即可

### `soulin_mapper/demo.py`

作用：

- 生成一段合成的狗小跑并带轻微转向的关键点轨迹
- 方便在没有真实数据时先验证整条 pipeline 是否跑通

主要函数：

- `generate_dog_trot_turn_demo()`
- `generate_digidogs_3d_demo()`

输出内容：

- 一个标准输入格式的 JSON 对象
- 里面包含 `fps`、`frames` 和每一帧的动物关键点
- 其中 3D demo 会输出 DigiDogs 风格的 32 点序列

适用场景：

- 快速 demo
- 调试映射逻辑
- 做单元测试

### `soulin_mapper/badja.py`

作用：

- 把 BADJA 的原始 37 点 SMAL 风格标注转换成当前 mapper 可用的规范化关键点格式

主要函数：

- `load_badja_sequence()`

它负责做的事情：

- 读取 BADJA 的 JSON 标注
- 按 joint id 抽取前肢、后肢、脖子、尾根、鼻子、耳朵这些关键点
- 输出成当前项目统一的 `frames -> keypoints` 结构

为什么要单独有这个模块：

- BADJA 的 joint 定义和我们现在的映射输入 schema 不一样
- 如果不做一层 adapter，后面接别的数据集会越来越乱

### `soulin_mapper/digidogs.py`

作用：

- 把 DigiDogs 风格的 32 点 3D 狗骨架序列转换成当前项目统一的 canonical keypoint 格式

主要函数：

- `load_digidogs_sequence()`

它负责做的事情：

- 读取 3D JSON 序列
- 识别 DigiDogs 的 32 点顺序或具名字段
- 把 `lShoulder / lForearm / lWrist / lFoot / lEarInner` 这类数据折叠成当前 mapper 真正需要的点
- 输出统一的 `frames -> keypoints` 结构

### `soulin_mapper/schemas.py`

作用：

- 负责关键点 schema 的统一
- 负责不同命名方式的别名归一化

主要内容：

- `AP10K_KEYPOINT_NAMES`
- `DIGIDOGS_32_KEYPOINT_NAMES`
- `normalize_name()`
- `canonical_keypoint_name()`
- `names_for_schema()`

为什么它重要：

- 不同数据集和不同检测器的关键点命名通常不一致
- 如果没有这层归一化，映射器就会和具体数据源强耦合

当前状态：

- 已支持 `ap10k`
- 已支持 `digidogs32`
- 也支持一部分通用别名，比如 `tail_base -> root_tail`

### `soulin_mapper/mapper.py`

作用：

- 项目的核心模块
- 负责从宠物关键点轨迹提取运动特征
- 再把这些特征映射成 Soulin 的控制量

这是当前最关键的文件。

#### 里面的主要数据结构

- `Keypoint`
  - 表示单个关键点
  - 现在既可保存 2D 的 `x / y / score`，也可保存 3D 的 `x / y / z / score`

- `PoseFeatures`
  - 表示从某一帧动物关键点中提取出来的中间运动特征
  - 包括身体中心、身体朝向、头部偏航、前进速度、转向速度、步态能量等
  - 3D 输入时还会保存 body frame、head pitch angle、head roll 等量

- `MapperConfig`
  - 表示映射器的超参数
  - 例如脖子最大角度、眼球最大角度、轮子速度缩放、翅膀振幅等

#### 里面的核心类

- `SoulinMapper`

它是整个系统的主控制器。

最重要的方法是：

- `map_sequence()`
  - 输入：宠物关键点序列
  - 输出：Soulin 机器人轨迹序列

- `map_file()`
  - 输入：输入 JSON 路径和输出 JSON 路径
  - 输出：保存好的机器人轨迹文件

#### 内部处理流程

`SoulinMapper.map_sequence()` 内部大致分四步：

1. 把输入关键点做 canonicalize
2. 从每帧关键点中提取动物运动特征
3. 把特征映射成 Soulin 各个自由度
4. 对控制量做平滑，并积分得到轮子角度

#### 当前映射关系

- 头相对身体的朝向 -> `neck_yaw`
- 头部上下姿态 proxy -> `neck_pitch`
- 脖子和头部角速度 -> 眼球运动
- 身体前进和转向 -> 左右轮命令
- 步态能量和左右不对称 -> 左右翅膀

#### 这个模块后续最可能扩展的地方

- 增加更多真实数据集 adapter
- 在现有 3D body frame 基础上继续改进 limb angle 定义
- 加入更强的时序滤波
- 把规则映射替换成优化式或学习式 retargeting

### `tests/test_mapping.py`

作用：

- 给当前 baseline 提供最基本的回归测试

覆盖内容：

- demo 序列能不能完整跑通
- 输出是否满足各个 actuator 的范围约束
- `ap10k` 列表格式输入是否支持
- 缺失眼睛关键点时是否还能 fallback

意义：

- 后面你继续加数据集 adapter 或改 mapping 规则时，可以先看有没有把基础行为搞坏

### `soulin_mapper/render.py`

作用：

- 把宠物骨架轨迹和 Soulin 轨迹渲染成直观的视频 demo

主要能力：

- 读取 BADJA repo 里的 GIF
- 渲染宠物骨架动画
- 渲染简化版 Soulin 机器人动画
- 合成左右对比视频

当前定位：

- 它不是最终 Unity 可视化
- 它是一个快速验证 mapping 效果的 Python 预览器

### `soulin_mapper/action_commands.py`

作用：

- 把当前的宠物关键点轨迹导出成 `AI_action2_FV` 已支持的动作命令格式

输出目标：

- `look:h:v:tilt:t`
- `waveleft:h:v:wingtip:t`
- `waveright:h:v:wingtip:t`

它做的事情：

- 复用当前的姿态特征提取
- 把头部姿态映射到 `look`
- 把前肢相对肩膀的位置和肘关节弯曲映射到左右手命令
- 把逐帧结果压缩成更适合 Unity 执行的时间段命令
- 2D 输入时用图像几何 proxy，3D 输入时优先用 body frame 下的真实几何量

### `scripts/export_action_commands.py`

作用：

- 把 BADJA、DigiDogs 风格 3D 序列或通用 JSON 轨迹直接导出成 `AI_action2_FV` 可消费的 channel 文本和 JSON

适合场景：

- 想把 Python 侧生成的动作直接喂给 Unity 项目
- 想先离线检查 `look / waveleft / waveright` 的具体数值

### `scripts/render_badja_demo.py`

作用：

- 一个面向 BADJA 的 demo 生成入口脚本

它会自动做：

1. 读取 BADJA 标注
2. 调用 mapper 生成 Soulin 轨迹
3. 渲染宠物视频或宠物骨架视频
4. 渲染机器人视频
5. 导出 side-by-side 对比视频

## 非代码目录说明

### `examples/`

作用：

- 存放 demo 输入和导出后的机器人轨迹样例

当前文件：

- `dog_trot_turn_pet.json`：合成宠物关键点轨迹
- `dog_trot_turn_soulin.json`：映射后的 Soulin 轨迹

### `docs/`

作用：

- 放说明文档

当前文件：

- `datasets.md`：候选数据集说明
- `modules.md`：模块职责说明

## 建议你接下来重点看的文件

如果你想最快理解这个项目，建议按这个顺序看：

1. `README.md`
2. `docs/modules.md`
3. `soulin_mapper/mapper.py`
4. `scripts/run_mapping.py`
5. `tests/test_mapping.py`
