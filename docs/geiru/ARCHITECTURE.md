# 源码审计与适配设计

## 审计基线

| 项目 | 源码版本 | 许可证 |
| --- | --- | --- |
| ComfyUI | [4ff9e8438fef74e5953a852e9ce22b738f0c837a](https://github.com/Comfy-Org/ComfyUI/tree/4ff9e8438fef74e5953a852e9ce22b738f0c837a)，v0.47.0 | GPL-3.0 |
| AIMixer MiniMax H3 Director | [b20e06550cd06a6634533e391eda3088060ed23e](https://github.com/AIMixer/ComfyUI_MiniMaxH3_Director/tree/b20e06550cd06a6634533e391eda3088060ed23e) | Apache-2.0 |
| Geiru Context Suite | [97171ead325dfdf32fcf353e63c5434b9152fc63](https://github.com/roycho87/geiru_context_suite/tree/97171ead325dfdf32fcf353e63c5434b9152fc63)，v1.1.38 | GPL-3.0 |

fork 以该 Director 提交为基线，根模块注册 Director 与 `H3DirectorGeiruProtection` 节点。适配器位于 `geiru_protection/`，开启保护时加载同目录下固定版本的官方 Geiru Git 子模块。

## Director 和 H3 的调用链

1. Director 的 `nodes/director.py::execute` 使用图上已有 MODEL、CLIP、视频 VAE、音频 VAE。它把 `timeline_data` 和可选输入交给 `prepare_director_plan`，随后调用 `execute_director_plan_core`。规划和前端负责自动切段、逻辑帧和实际源文件帧的映射、分段设置及参考素材。 `lib/video_io.py::load_timeline_segment` 只解码当段的逻辑区间 `[start, end)`，可处理裁剪、删帧和多个视频。
2. `executor_core._build_minimax_inputs` 把当前源片段交给 `ref_video_0`，把 RV2V 的参考图片和独立参考音频按序交给官方 `MiniMaxH3ReferenceToVideo`。ComfyUI 的 `comfy_extras/nodes_minimax_h3.py` 分别为 Qwen3-VL 和 DiT 构造参考。DiT 的 `minimax_refs` 包含独立的参考块，目标 AV latent 为 `NestedTensor` 的 video `[1,24,T,H/16,W/16]` 与 audio `[1,32,2,A]`。模型使用 24 fps、40 Hz 音频 latent 和 17 帧周期（视频 latent 时间步对应 1、4、4、4、4 帧）。原生参考视频入口要求至少 5 帧，并会向下对齐到 17k+5。
3. Director 的 `guide` 路径使用 `h3_motion_context.apply_motion_context` 添加参考/关键帧条件，按需要使用 Director 原有的 H3 布局及条件补丁。 `continue` 路径使用 `h3_latent_continue.apply_latent_continue`，把上一段 AV 尾部写入目标前缀，生成视频噪声遮罩和音频余弦释放遮罩。 `install_continue_prefix_remask` 在 shifted MODEL 上安装每步动态重绘和 H3 条件遮罩同步。样本预算按前缀和可见长度扩充。解码后 Director 同步裁掉视频及 PCM 前缀。原版相位对齐可能裁减上一段成片，保完整选项也可以增加导出长度。
4. `core_sampling.sample_single_stage` 构造 `MiniMaxH3SigmaShift → BasicScheduler/外接 SIGMAS → BasicGuider/CFGGuider → SamplerCustomAdvanced`。标准 guider 将 AV 和遮罩按流打包，静态遮罩在 `MiniMaxH3.extra_conds` 预处理并按 2×2 空间 patch 池化、量化到 1/256。H3 用 `mask × sigma` 决定目标行 timestep。 `PackedLayout` 依次建 text、references、target audio、target video 的 span。最后两个 span 是目标 AV。模型把布局放到仅用于该次前向的 `transformer_options["minimax_h3_layout"]`。
5. `segment_cache.py` 分别保存成片帧、音频、最终 AV latent、交接元数据和可选一采缓存。选择运行会重跑指定段，其余段可从缓存或源视频补出。本扩展复用完整分段的提交点，段内采样中断会重跑该段。
6. `refine_sampling.py::apply_segment_refine` 可以复用确认过的一采缓存。它清除旧噪声遮罩，按二采目标画布调整条件与 latent，经 `_relock_continue_refine` 重建前缀，再把 remask 注册到同一个 `sample_single_stage` 入口。Latent Upscale 只改变视频空间尺寸，音频流随 AV 重新打包，`h3_latent_upscale.py` 还按前后缀分别处理放大接缝。后续适配可以复用新增的采样准备钩子，但需为每个采样阶段建立独立锚点和交接状态，并在目标画布重建 Masked Hold。保护启用时会在采样前拒绝 Refine、FaceRefine、Semantic Bridge 和 RelayVSR。

## Geiru Toneido Default

以 `geiru_toneido_default.json` 的实际连线为准。Geiru Chain 的前端管理 Load/Save 槽位和自动队列。 `H3ClownContextExperimental._anchor` 按 5 latent 周期从上一段尾部取样，锁住前缀并写入 `geiru_held_map`、`geiru_held_latents`。示例取 39 帧窗口并在尾端释放 17 帧，实际锁住 22 帧。Geiru 自己的 Trim 和 Latent I/O 还跟踪 `geiru_drop` 等字段，供其工作流裁剪和持久化。Director 已经管理分段、相位、缓存和 AV 裁剪，因此沿用 Director 的调度与交接。

- **Context Noise** 调用 `clown_context_noise._ramp`，即原节点内部的静态遮罩实现。它对所有锁住的视频 latent 根据 linear/ease 缓释到接缝，默认 0.8、linear、跳过 slot 0。原值保存在 `clown_keyframe_originals`，采样后通过 Geiru 的 outer-sample restore 还原。音频遮罩保持 Director 的取值。
- **Keystone** 调用 `H3ClownKeyframe.graft`，默认把 source clip 1 的 slot 0 临时 graft 到当前段的 slot 0。原始前缀由上游 restore 恢复。Director 提供临时的 `keyframe` 输入，从已完成采样的 AV 读取紧凑锚点，绕开 Geiru 自己的目录和加载器。
- **Keystone Attention** 调用 `GeiruKeystoneAttention.patch`，使用官方 10.0、context slice、lighting blocks（31–33、36–44、47）及自动 head chunks。Geiru 给 ModelPatcher clone 添加 DIFFUSION_MODEL wrapper 和指定 block 的 attention.forward object patch。它用 H3 的 2×2 token 网格和布局的 video span 找出 Keystone 和仍小于 0.5 噪声的上下文 token，将这两部分总注意力在内部重新分配。扩展在原 wrapper 下游验证实际输入的遮罩和布局命中，并在采样结束或异常时清理该采样的 ModelPatcher 状态。
- **Capstone 和 Late Lock** 属于可选扩展，Toneido 默认关闭 Capstone。使用 Geiru Motion Context Adapter 的 `_capstone_index` 取 source clip 最后一个单帧 latent，交给 `H3ClownLateLock.patch` 的原生 back slot。默认在完成 4 步后拼到目标视频的末尾，仅存在于模型前向，模型输出在返回采样器前裁回原长。选择 0 就从第一步启用。front Late Lock 未启用，因为上游修改的是 sampler mask，所审计的 H3 还预计算了 DiT 的 conditioning mask。原生 back slot 随前向传递附加遮罩和形状，可单独使用。
- **Motion Context Adapter** 的完整节点需要 NikoDemon Motion Context 0.9 的 H3MC note、`context`、`hold=masked`、`held=(dst,n)`、`chain_folder`、`shot` 和 `MiniMaxH3MotionContextLoadLatent`。它对二采和 Chain Upscale 有自己的记录及开关。Director 只有 `_director_continue_prefix_steps` 等元数据与独立的 AV 缓存文件。不能把 Director latent 直接接到它，也无需伪造另一插件的链或安装该插件。适配器在 Director 的采样边界补齐 Geiru 的实际遮罩和 held indices。

## SelfLift 渐进一采

SelfLift 仍将同一条 Euler schedule 分成低清和高清两段。两段分别在各自的 SigmaShift、目标 latent 和 sigmas 确定后安装 Geiru。低清阶段使用已完成来源段的锚点，按空间尺寸缩放到低清 latent 网格。高清阶段使用该来源段的全尺寸锚点。Late Lock 使用全程步数，在每个阶段转为该阶段的相对步数。启用高清分块时，Capstone 使用与当前视频块相同的裁剪及边界填充。

低清采样结束会先验证 Geiru 的槽位恢复。随后用干净的前缀覆盖低清回调 x0 对应的槽位，再交给 3D latent 放大器。升维和 Euler 交接继续使用原来的自由区和音频状态。高清阶段持有 Director 构造的全尺寸前缀，再由 Geiru 调整采样时的遮罩和注意力。

已有原生低清尾部且上一段导出结束点与 VAE 相位一致时，低清阶段复用该低清尾部。使用像素重编码的交接由准确的成片尾部缩放得到低清前缀。开启原生低清续接时，最终 AV 缓存也记录低清视频 latent，与导出和分段 revision 一起提交。续跑时只读取匹配的已提交记录。

## 改动边界

| Director 文件 | 适配原因 |
| --- | --- |
| `__init__.py` | 注册随 fork 发布的 Geiru 配置节点。 |
| `nodes/director.py` | 新增可选的自定义类型输入。开启时传入配置和与模型加载有关的图输入。 |
| `director/executor_core.py` | 生命周期委派、调用一采适配钩子、验证/存入交接、保持 RV2V 导出长度和记录参考读取区间。 |
| `director/h3_latent_continue.py` | 可选的全锁视频前缀。上一段可见末尾离开 VAE 相位网格时，使用原有像素回编码路径，保留音频交接；这一模式下不截短上一段成片。 |
| `director/core_sampling.py` | 在 SigmaShift 和 sigmas 确定之后、guider 构建之前允许替换本段 MODEL 和 LATENT。 |
| `director/selflift/sample.py` | 在低清和高清两次采样分别接入保护，在升维前恢复前缀。 |
| `director/spatial_tiled_sampling.py` | 在每次分块前向传递该块的空间区间，用于裁剪 Capstone。 |
| `director/segment_cache.py` | 利用原有缓存目录和格式记录保护指纹，拒绝跨保护模式、参数及前序生成版本的 stale 回读。受保护缓存最后发布元数据。 |

保护开启后，Director 继续读取当段的同一逻辑范围。针对未落到 17k+5 的源片段，用 Director 的镜像延展工具补齐参考 latent 编码所需的临时帧。导出仍使用每段原始可见长度，扩展没有给条件添加前段参考视频，也没有移动或重写 `minimax_refs` 的 token span。延展、段间前缀和 Capstone 都不会增加导出的帧数。实际动作、运镜和去衰减效果仍需云端真实 H3 A/B。

隔离以 Director 的缓存名和节点 ID、采样配置、上游模型图和源素材标识为基础。每次成功生成写入新 revision，后续段记录直接前驱和当前 Keystone 来源的 revision。重跑锚点后，旧后继不会被当作有效的引导缓存。每次执行最多保留两个紧凑 CPU 锚点，按需从已验证的 Director AV 缓存恢复。中断后从上一个已提交段继续。跳过段只允许使用匹配的缓存，Director 仍按既有选择运行规则输出匹配的缓存或源视频占位。相同工作流应通过一个 ComfyUI 队列写同一缓存目录。

禁用或断开扩展时不调用 Geiru，使用 Director 原有的采样分支和原生缓存。Hybrid Windows、动态前置 Late Lock、二采、放大、修脸、Semantic Bridge、RelayVSR 和多 GPU 模型补丁组合留待独立验证。
