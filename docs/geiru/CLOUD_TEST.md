# 云端 GPU 验证

目标实例为 `/root/ComfyUI/`。沿用该实例启动 ComfyUI 的 Python。

## 部署

先记录三份 Git HEAD、Python、torch、GPU 型号、注意力后端及四个模型文件的 SHA-256。停服后运行以下命令。

```bash
cd /root/ComfyUI/custom_nodes
git clone --recurse-submodules https://github.com/Undefined-Index/ComfyUI_MiniMaxH3_Director_Geiru.git
cd ComfyUI_MiniMaxH3_Director_Geiru
python -m pip install -r requirements-geiru.txt
```

重启 ComfyUI，导入 [RV2V 示例](../../example_workflows/minimax_h3_director_rv2v_geiru.json)。保留 INFO 日志，检查两个节点的 `MMX_DIR_GEIRU_PROTECTION` 端口。首轮使用已知可用的 Ref2VA 和常规单 GPU 采样。

## 验证顺序

| 次序 | 运行方式 | 验收项 |
| --- | --- | --- |
| 1 原版 | 24 fps RV2V、640×384、两段 124 帧，同一段源视频、两张参考图，固定 Seed。段间引导打开并选「引导+重绘」，关闭「保完整」。 | 保存原版样片、日志、参考文件哈希、采样参数和实际分段范围。关闭 `enabled` 并使用不同缓存名运行，确认走原版分支。 |
| 2 保护 | 加载相同的 Ref2VA 模型和双 VAE，保持 22 帧上下文。开启 Toneido 默认，Capstone 保持关闭。 | 第一段建立 Keystone 缓存。第二段报告的 source 和参考图数量应匹配设置。两段合计 248 帧，输出原声音画同步。 |
| 3 注意力 | 检查实际采样日志，再单独把 `keystone_attention` 调为 1 重跑。 | 开启时应有 lighting blocks 注册、实际 token 范围命中、Geiru 的 `keystone gets … carried frames …` 份额变化。关闭时应无份额变化日志。 |
| 4 Keystone 与 Context Noise | 比较默认、`context_noise=0`、`keystone=false`（同时把注意力调为 1）。有余量时以 8 步采样检查 Capstone + `late_lock=4`。 | 默认能看到 Keystone 的 source slot 0、实际 DiT 噪声 ramp 和采样完成后的 slot 恢复。Capstone 只在第 5 步起参与，导出长度不变。 |
| 5 动作与时间轴 | 用包含平移、人物动作和时间标记的源视频。增加不整齐的末段和源视频删帧或多文件区段。 | 按各段 `timeline=[a:b)` 对比动作、运镜、切点和可听事件。检查原声音频开始/结束 PTS，无重复前缀、跳切、静帧拖尾或可见的帧位移。 |
| 6 同条件 A/B | 使用独立缓存名，只切换 `enabled`；固定输入、模型、seed、prompt、采样器、步数、scheduler、shift、CFG、参考图顺序和分辨率。 | 对照第 1、末段及接缝两侧，比较同一场景的 Y 中位数和 P10/P90、色彩偏移、对比和纹理细节。参考源中有真实光变时按相同动作时间点对齐再比较。记录人物、服装、场景和运动的观察。 |
| 7 连续和续跑 | 生成 5–10 段。中断正在采样的一段，重启后只勾选该段及后续。再单独重跑来源段并选择远端旧后续。 | 只复用已提交、设置匹配的前驱。锚点能从 AV 缓存恢复。旧依赖被拒绝并列出需补跑的段。所选时间轴范围与输出一致。 |
| 8 分钟级 | 1344×768，保持 24 fps，先以分段导出通过完整链，再检查合并。 | 用 `nvidia-smi` 和进程 RSS 记录各段峰值，记录缓存尺寸、单段耗时、总帧数、音视频时长与多段质量。段间重载出现的耗时计入结果。 |
| 9 SelfLift | 保留 Geiru 连线，接上 Director SelfLift，选择 H3 3D latent 放大权重。用 8 步 Euler、缩放 0.5、高清 2 步和 22 帧上下文在 240 帧分段上运行。 | 确认第二段有 `stage=selflift_low` 和 `stage=selflift_high` 的 Context Noise、Keystone Attention 和槽位恢复日志。检查输出每段仍为 240 帧。用不同缓存名只切换 Geiru 的 `enabled`，对比段尾色彩、人物细节和接缝。 |
| 10 SelfLift 续跑与分块 | 中断高清阶段，再选择该段继续。另用 VAE 同相位片段验证原生低清断点续跑。开启高清分块及 Capstone，以 `late_lock=6` 重跑。 | 续跑复用已提交的前段缓存。分块前向从全程第 7 步开始观测到 Capstone。 |
| 11 二采与放大 | 分别接 Director Refine（同尺寸和 Latent Upscale）与 VSR 并开启保护。 | 采样前提示断开不支持的节点。 |

至少跑一组导出 PCM 来自生成音频的保护流程，除原声对齐外还需查看合并的音频采样数和接缝波形。保留固定源素材的截图和指标，避免把“完成任务”当作画质验收。

## 日志与文件检查

- `RV2V timeline=[a:b) source=… read=… conditioned=… pictures=…` 是每段逻辑范围、映射到素材的半开帧区间、读取帧数、参考编码提交帧数和图片数。映射按 24 fps 解码后的源索引记录。
- `stage=first_pass AV=… prefix=… Keystone source=…` 对应目标 AV 形状、锁定前缀和锚点来源。SelfLift 两阶段分别记录 `selflift_low` 和 `selflift_high`。 `Director continue: wrote … (latent/pixels, …)` 表明该次交接使用哪条路径。
- `Context Noise prepared ramp` 和 `Context Noise observed in H3 DiT mask` 分别对应准备和入模。 `Keystone Attention resolved H3 target-video token ranges` 之后核对 Geiru 自己报告的份额。 `complete protection=… restored_slots=…` 表明对应阶段结束并核验恢复。
- `cache=generated`、`cache=disk`、`cache=hit`、`cache=miss` 和 `protected cache committed revision` 对应锚点及分段提交状态。输入或缓存损坏时保留异常栈。
- 用 `ffprobe` 核对时间基、解码帧数和音视频时长。分段导出时用实际 MP4 文件，不用 Director 最后一段的 IMAGE 预览来算全片帧数。

```bash
ffprobe -v error -count_frames -show_entries stream=codec_type,r_frame_rate,nb_read_frames,start_time,duration \
  -of json output/video/example.mp4
```
