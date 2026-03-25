# DigiDogs 批量生成脚本

这个脚本用于处理 `data/` 下的 DigiDogs 原始发布格式序列：

- `00051.json`
- `00051/3DCoordinates.log`
- `00051/images/*.tiff`

它会为每个序列生成两套结果：

- `stable`
- `stable + slow`

每套结果包含：

- `*_sequence.json`
- `*_action_commands.json`
- `*_action_channels.txt`
- `*.mp4`

## 使用方法

激活环境后运行：

```bash
source /home/yrz/anaconda3/etc/profile.d/conda.sh
conda activate creative
python /home/yrz/soulin/scripts/process_digidogs_sequences.py
```

默认行为：

- 扫描 `/home/yrz/soulin/data`
- 处理所有带数字目录且存在同名 `json` 的序列
- 输出到 `/home/yrz/soulin/demos`

## 只处理指定序列

```bash
source /home/yrz/anaconda3/etc/profile.d/conda.sh
conda activate creative
python /home/yrz/soulin/scripts/process_digidogs_sequences.py \
  --sequence 00051 \
  --sequence 00060
```

## 不生成视频

```bash
source /home/yrz/anaconda3/etc/profile.d/conda.sh
conda activate creative
python /home/yrz/soulin/scripts/process_digidogs_sequences.py \
  --skip-video
```

## 输出目录规则

以 `00060` 为例：

- `stable` 输出到 `/home/yrz/soulin/demos/digidogs_00060_stable`
- `slow` 输出到 `/home/yrz/soulin/demos/digidogs_00060_stable_slow`

对应文件名：

- `00060_sequence.json`
- `00060_action_commands.json`
- `00060_action_channels.txt`
- `00060_images.mp4`

慢动作版本：

- `00060_slow_sequence.json`
- `00060_slow_action_commands.json`
- `00060_slow_action_channels.txt`
- `00060_images_slow.mp4`

## 单独把帧合成视频

如果你现在手里只有一批 frame，不想顺带生成指令，可以单独用：

- `scripts/frames_to_video.py`

示例：

```bash
source /home/yrz/anaconda3/etc/profile.d/conda.sh
conda activate creative
python /home/yrz/soulin/scripts/frames_to_video.py \
  --frames-dir /home/yrz/soulin/data/00060/images \
  --pattern 'img_*.tiff' \
  --fps 30 \
  --output /home/yrz/soulin/demos/00060_images.mp4
```

慢动作版：

```bash
source /home/yrz/anaconda3/etc/profile.d/conda.sh
conda activate creative
python /home/yrz/soulin/scripts/frames_to_video.py \
  --frames-dir /home/yrz/soulin/data/00060/images \
  --pattern 'img_*.tiff' \
  --fps 30 \
  --slow-factor 2.0 \
  --output /home/yrz/soulin/demos/00060_images_slow.mp4
```
