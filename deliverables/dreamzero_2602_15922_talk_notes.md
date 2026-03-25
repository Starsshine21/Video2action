# DreamZero 组会讲稿提纲

论文：*World Action Models are Zero-shot Policies*
arXiv: 2602.15922

## Slide 1 - 封面与总览

- 开场先讲一句话版本：DreamZero 不是在 VLA 上再加一个世界模型，而是直接把联合视频-动作生成当作 policy。
- 这页只要把 Figure 1 讲顺：多样数据预训练，得到 zero-shot 任务泛化、跨 embodiment transfer、以及少量数据适配新机器人。
- 给听众一个预期：后面重点看三件事，方法为什么成立、实验到底强在哪里、代价是什么。

## Slide 2 - 动机

- 这一页建议先把 VLA 的失败模式说清楚：它懂词义，不代表它会新的动作模式。
- 再强调 DreamZero 的核心假设：视频模型已经学了大量物理和时空先验，机器人策略应该借这个先验，而不是只做动作模仿。
- 过渡句可以是：所以问题变成，怎样把视频扩散模型真正改造成一个可闭环执行的 policy。

## Slide 3 - 方法

- 讲图时重点说左边训练、右边推理。训练端是 joint video-action denoising，推理端是 closed-loop execution。
- 这里不要陷到公式里，抓住三点就够：联合目标、autoregressive video、真实观察回填 KV cache。
- 可以顺手指出：作者把 bidirectional WAM 当成对照，最后认为 AR 更适合真实闭环控制。

## Slide 4 - 实时控制

- 这页是工程亮点。先讲瓶颈：视频扩散模型天然慢，原版要 5.7 秒一个 chunk。
- 然后讲他们不是只靠量化，而是同时改系统、实现和训练目标，其中最关键的是 DreamZero-Flash。
- 你可以直接给结论：4-step DreamZero 在表 bussing 上 83%，硬砍成 1-step 会掉到 52%，但 Flash 1-step 能回到 74%，速度同时变成 150ms。

## Slide 5 - 数据与评测

- 这页要强调数据哲学差异：作者不是追求每个任务重复很多次，而是追求环境广度和真实世界 utility。
- Figure 6 很适合说明 episode 很长、subtask 很密，这和常见机器人数据集很不一样。
- 记得补一句：默认评测就是 unseen environment + unseen objects，所以不是插值测试。

## Slide 6 - Seen tasks 结果

- 这页不要只报一个均值，先告诉听众这里其实已经是 OOD：任务见过，但环境和物体没见过。
- 然后给主数字 62.2% vs 27.4%，点出最强基线已经做过大规模 cross-embodiment 预训练。
- 这支撑论文第一个 claim：WAM 比 VLA 更适合从 diverse data 里学策略。

## Slide 7 - Unseen tasks 结果

- 这是整篇论文最强的一页，重点是任务本身没见过，不是只换环境。
- 建议直接举 1 到 2 个具体任务名称，听众会更直观地感受到作者不是在做轻微分布偏移。
- 最后补一句作者的观察：如果视频 backbone 更强，WAM 性能应该还能继续涨，因为 action head 往往在忠实执行生成出来的未来。

## Slide 8 - Post-training

- 这页很适合反驳一个常见质疑：是不是 zero-shot 强，但一 finetune 就过拟合了。
- 作者的答案是否定的。即使继续做 task-specific post-training，DreamZero 还是能保留 environment generalization。
- 你可以把它总结成：WAM 既是更强的 zero-shot policy，也是更强的 finetuning 初始化。

## Slide 9 - 跨 embodiment transfer

- 这里一定要讲清楚两件事：一是 transfer 阶段只用视频，不用 action label；二是人类视频也能带来提升。
- Table 2 的数字很好记：38.3 提到 55.4 或 54.3。
- few-shot adaptation 更像 bonus：作者把 AgiBot checkpoint 迁到 YAM，只给 30 分钟 play data，还能保持不错的语言跟随能力。

## Slide 10 - 消融

- 这页负责把因果关系讲干净，避免听众觉得提升只是因为作者用了更大的 backbone。
- 最值得强调的是 14B VLA 仍然是 0%，说明问题不只是容量，而是建模方式。
- 最后用一句话收束：DreamZero 的收益来自方法路线，而不是单点 trick。

## Slide 11 - 评价与结论

- 最后一页不要只夸，最好把优点、局限和可追问问题一起给出来，这样更像真正做过 paper reading。
- 如果时间不够，就至少把计算代价和验证范围这两个限制说出来。
- 结尾一句推荐用 take-home：当任务重点从 object semantics 转向新动作和世界动态时，WAM 路线很值得认真看。

## 可能会被问到的问题

- DreamZero 的优势，到底来自 joint video-action objective，还是更大的视频 backbone？
- 为什么作者认为视频预测错误比动作提取错误更常见？这会不会暴露出评测偏差？
- 2× GB200 才到 7Hz，工程上离真正可部署还差多远？
