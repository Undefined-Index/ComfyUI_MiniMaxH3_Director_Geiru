# H3 Director CodecOPSD

## 安装与启用

1. 按项目的安装说明克隆或更新 Director，并初始化 Geiru 子模块。CodecOPSD 集成以 ComfyUI `0.47.0` 的 H3 接口为基准。[Director 安装与更新](../../README.md#安装)
2. 将 CodecOPSD 的 `comfyui/` 作为独立插件安装到 `custom_nodes/`。本集成适配的上游提交为 `436128ba74b67ea8722cb2530fdfb1053736f006`。用启动 ComfyUI 的 Python 安装该插件的 `requirements.txt`，它会为 Windows 或 Linux 选择相应的 codec reader wheel。[CodecOPSD 安装说明](https://github.com/Kiteretsu77/CodecOPSD/blob/436128ba74b67ea8722cb2530fdfb1053736f006/comfyui/README_H3_Ref2VA.md#install)
3. 将已有的 `codecopsd_minimax_h3_ref2va.safetensors` 放在 `ComfyUI/models/loras/`。主 H3 Ref2VA、CLIP、视频 VAE、音频 VAE 沿用自己的加载节点。用于 SelfLift 的 H3 3D latent 放大权重位于 `ComfyUI/models/latent_upscale_models/`。[上游 Ref2VA 权重清单](https://github.com/Kiteretsu77/CodecOPSD/blob/436128ba74b67ea8722cb2530fdfb1053736f006/comfyui/README_H3_Ref2VA.md#models)
4. 重启并在节点搜索中找到 **H3 Director CodecOPSD**。选择 LoRA，接到导演台 `codecopsd`。在 `MODEL` 线上保留外部普通 LoRA 和 Attention 节点。若这条线已有上游 **CodecOPSD LoRA** 节点，移除该节点的连接，由导演台安装专用补丁。
5. 导入 [CodecOPSD](../../example_workflows/RV2V_CodecOPSD.json)、[CodecOPSD + Geiru](../../example_workflows/RV2V_CodecOPSD_Geiru.json) 或 [CodecOPSD + Geiru + SelfLift](../../example_workflows/RV2V_CodecOPSD_Geiru_SelfLift.json)。在导演台上传源视频与参考图，按提示词槽位对应 `<Video 1>` 和 `<Picture N>`。联用 Geiru 时设 24 fps、引导+重绘、至少两段，并开启需要衔接片段的「引用上段」。

## 配置项

| 参数 | 默认值 | 生效范围 |
| --- | --- | --- |
| `enabled` | 开 | 关闭或断开时使用导演台原有编码与采样。 |
| `lora_name` | `codecopsd_minimax_h3_ref2va.safetensors` | 选择带 `lora_alpha` 且形状匹配当前 H3 DiT 的 Ref2VA LoRA。 |
| `strength` | `1.0` | 范围 0–2。0 仍校验所选文件的头部，采样省去 LoRA 增量。 |
| `codec_pruning` | `default` | `default` 跟随上游画布分档。`priority` 指定视频剪枝比例。`threshold` 使用冗余阈值。`off` 保留所有参考 Token，参考尺寸和 VLM 精度仍生效。 |
| `drop_rate` | `66` | 视频参考的整数百分比 5–95，在 `priority` 模式生效。 |
| `vlm_drop` | 开 | 剪枝开启时，裁减 VLM 的视觉 Token。 |
| `picture_size` / `video_size` | `Adjusted (CodecOPSD)` | 上游调整策略、官方策略或输入尺寸（对齐到 32）。仅影响参考素材处理。 |
| `vlm_precision` | `bf16` | `bf16` 或 `fp32`。按上游实现执行实际 VLM 前向。 |
| `debug` | 关 | 输出各阶段实际遇到的有效布局、切片和参考 Token 数。 |

支持多图、多视频及混合引用。视频伴随音频与独立参考音频保留。短于 22 个可用帧的参考视频会触发该段整体旁路，使用官方 Ref2VA。关闭方案、错误信息和外部补丁边界见[兼容性](COMPATIBILITY.md)。

## 关闭与回滚

- 关闭 `enabled` 或断开 `codecopsd` 即可回到原路径。给对照组使用不同缓存名。在续跑时，改过配置或参考素材后把依赖它的连续前驱一并纳入「选择运行」。
- 如需还原代码，停止 ComfyUI，将集成目录移到 `custom_nodes/` 外，再恢复备份的 Director 目录并重启。模型、用户工作流和缓存目录可以保留。移除集成目录前先保存仍需要的带 CodecOPSD 节点的工作流。

[实现架构](ARCHITECTURE.md)
