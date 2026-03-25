# Demo 说明

当前已经基于 BADJA 产出两组演示结果：

## 1. `rs_dog`

这是目前最值得优先看的 demo，因为：

- BADJA 对它是逐帧密集标注
- repo 里也直接提供了对应 GIF
- 很适合做 `真实宠物视频 -> Soulin 动作映射` 的第一版演示

输出文件在：

- [demos/rs_dog/rs_dog_pet_video.mp4](/home/yrz/soulin/demos/rs_dog/rs_dog_pet_video.mp4)
- [demos/rs_dog/rs_dog_pet_skeleton.mp4](/home/yrz/soulin/demos/rs_dog/rs_dog_pet_skeleton.mp4)
- [demos/rs_dog/rs_dog_robot.mp4](/home/yrz/soulin/demos/rs_dog/rs_dog_robot.mp4)
- [demos/rs_dog/rs_dog_side_by_side.mp4](/home/yrz/soulin/demos/rs_dog/rs_dog_side_by_side.mp4)
- [demos/rs_dog/rs_dog_soulin.json](/home/yrz/soulin/demos/rs_dog/rs_dog_soulin.json)

含义：

- `pet_video.mp4`：BADJA repo 自带的宠物 GIF 转成的视频
- `pet_skeleton.mp4`：把 BADJA 关键点渲染成骨架视频
- `robot.mp4`：映射后的简化 Soulin 机器人视频
- `side_by_side.mp4`：宠物视频和机器人视频并排对比
- `soulin.json`：对应的机器人轨迹

## 2. `cat_jump`

这组数据没有可直接使用的原始视频帧，所以当前给的是骨架版演示。

输出文件在：

- [demos/cat_jump/cat_jump_pet_skeleton.mp4](/home/yrz/soulin/demos/cat_jump/cat_jump_pet_skeleton.mp4)
- [demos/cat_jump/cat_jump_robot.mp4](/home/yrz/soulin/demos/cat_jump/cat_jump_robot.mp4)
- [demos/cat_jump/cat_jump_side_by_side.mp4](/home/yrz/soulin/demos/cat_jump/cat_jump_side_by_side.mp4)
- [demos/cat_jump/cat_jump_soulin.json](/home/yrz/soulin/demos/cat_jump/cat_jump_soulin.json)

## 如何重新生成

重新生成 `rs_dog`：

```bash
python3 scripts/render_badja_demo.py \
  --badja-json data/badja/rs_dog.json \
  --gif raw/badja/rs_dog.gif \
  --fps 10 \
  --out-dir demos/rs_dog
```

重新生成 `cat_jump`：

```bash
python3 scripts/render_badja_demo.py \
  --badja-json data/badja/cat_jump.json \
  --fps 8 \
  --out-dir demos/cat_jump
```

## 当前 demo 的边界

这个 demo 现在的定位是“先看效果”，不是最终 Unity 版本。

当前仍然是：

- 2D 关键点驱动
- 规则式映射
- Python 简化机器人渲染

还没做的部分包括：

- 更物理一致的速度/转向估计
- 多视角或 3D 映射
- Unity 里真正的骨骼或部件动画系统
