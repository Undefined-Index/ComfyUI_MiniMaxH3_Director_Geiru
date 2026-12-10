# 兼容性与许可证

| 路径 | 行为 |
| --- | --- |
| R2V、RV2V、常规 V2V | 有视觉参考时调用上游 H3 Ref2VA 编码器。参考视频各需至少 22 个可用帧。较短时整段走官方编码和采样，日志记录原因。 |
| T2V、I2V、FL2V、空引用、纯音频引用 | 使用导演台原路径。T2V 和关键帧任务不解析 CodecOPSD 插件。 |
| Geiru | 保留原有 24 fps RV2V、引导+重绘及上下文条件。原生 Keystone、Keystone Attention、Context Noise、Adaptive Context Noise、Capstone/Late Lock 和上下文恢复在阶段内执行。 |
| SelfLift | 两阶段共用参考编码，分别生成有效布局。支持按原规则裁剪的高清空间切片与 Capstone。 |
| Semantic Bridge | CodecOPSD 条件可走原有隐藏向量改写。当前 Geiru 保留其与 Semantic Bridge 同时连接时的报错。 |
| Refine / Face Refine / V2V Remake | 实际运行 Refine 的片段整段旁路 CodecOPSD，使用匹配的原版条件和模型。Face Refine 继续处理已解码的结果。V2V Remake 沿用其原版路线。 |
| 普通 LoRA、分段 LoRA、外部 `MODEL` wrapper | 原有配置随 ModelPatcher 克隆继承。外部 block replacement 可以通过正常 packed 行和原生投影参与计算。跳过所需参考投影或使用无法对齐的自定义 MLP / attention producer 时，执行会报告具体冲突。 |
| ComfyUI 原生 Sparse Attention | 对需参考 LoRA 的 H3 block，普通 Sparse 的 chunked producer 让位给全行 QKV，继续调用传入模型的 sparse tensor override。Geiru 特殊 block 使用其原有的局部 dense 和下层回调。若实际调用 VSA chunk producer 且所需参考投影无法按原序组合，则明确报错。 |

CodecOPSD 的 Extra Acceleration 流程提供了独立的可选 Sage 路径。导演台接入 Ref2VA 编码和 reference-only LoRA，并沿用输入 `MODEL` 的 Attention 调度。 [CodecOPSD Ref2VA 文档](https://github.com/Kiteretsu77/CodecOPSD/blob/436128ba74b67ea8722cb2530fdfb1053736f006/comfyui/README_H3_Ref2VA.md)

这次集成调用已安装 CodecOPSD 的 `CodecOPSDRef2VAEncode`、`RefRowLoRA` 和参考 MLP 接口。对照 ComfyUI `0.47.0` 的原生 H3 block 与 ModelPatcher 接口验证。使用更早版本或更新了这些接口的版本时，先运行本地测试。当前适配无需修改 CodecOPSD。要让任意全块 replacement 或 VSA chunk producer 消费 reference-only LoRA，需要其提供原始行映射和可组合的投影接口。

ComfyUI 现有共享 MODEL 的装载与卸载按其队列生命周期工作。每次前向拥有独立的行选择状态。让多个独立采样线程同时装卸同一底层 `ModelPatcher`，以及第三方基于原始全量行坐标制作固定注意力掩码的组合，均需该扩展提供对应的调度或索引接口。

## 许可证与依赖

- Director 部分使用 Apache-2.0，Geiru 集成及固定的 Geiru Context Suite 使用 GPL-3.0。交付源码保留已有许可证和子模块归属。 [Director LICENSE](../../LICENSE) · [Geiru LICENSE](../../geiru_protection/LICENSE)
- CodecOPSD 源码为独立安装的运行时依赖。上游允许保留许可和版权声明的研究用途复制、修改与分发，商业使用及相关衍生作品需要作者授权。交付目录包含对外部接口的适配代码，CodecOPSD 源码与 reader wheel 从上游单独取得。 [CodecOPSD LICENSE](https://github.com/Kiteretsu77/CodecOPSD/blob/main/LICENSE)
- Reader wheel 内的 FFmpeg 和补丁遵循 LGPL-2.1-or-later，具体 NOTICE 与授权随 wheel 提供。模型和 LoRA 使用各自权重发布条款，上游把 H3 Ref2VA 衍生权重归在 MiniMax Community License 下。 [上游许可和模型条款](https://github.com/Kiteretsu77/CodecOPSD#license-and-citation)
