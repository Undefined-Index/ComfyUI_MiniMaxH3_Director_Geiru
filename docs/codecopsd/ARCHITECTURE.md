# CodecOPSD 集成架构

```mermaid
flowchart TD
    A[导演台切段、素材与 Prompt] --> B[CodecOPSD Ref2VA 编码]
    B --> C[Semantic Bridge 与段间上下文]
    C --> D[一采或 SelfLift 阶段]
    M[输入 MODEL 及分段 LoRA] --> D
    D --> E[Geiru 阶段准备与 Capstone]
    E --> F[选择有效 PackedLayout 行]
    F --> G[原生投影和参考 LoRA]
    G --> H[Geiru Keystone Attention 或原生 Attention]
    H --> I[原有 AV 输出、上下文恢复与缓存]
```

## 条件与有效索引

`nodes/conditioning.py` 把导演台准备好的顺序字典、Prompt、VAE、音轨和目标尺寸交给已安装的 `CodecOPSDRef2VAEncode`。照片与视频保留上游的尺寸策略、codec 掩码和 VLM 编码。适配层把每个视觉参考块打上本次片段标记。音频、附加关键帧和未标记的引导块沿用原始语义。Semantic Bridge 在编码后按原流程改写隐藏值，保持每行的顺序及其元数据。

`layout.py` 从 H3 原生 `PackedLayout` 选择行并建立双向索引。保留的 RoPE 坐标直接取自剪枝前布局。条件视频、目标视频和目标音频的映射使用同一次选择，参考音频行和目标行全部保留。上游 VLM 剪枝时，根据完整文本行数建立原始坐标，然后验证留下的文本行数与实际隐藏向量一致。Keystone Attention 根据有效的目标 `video` 区间把本地锚点和上下文映射成全局行号。

## 模型补丁顺序

参考专用权重由 CodecOPSD 的 `RefRowLoRA` 解析，并通过 ComfyUI `additional_models` 参与显存管理。适配层连接到原生 QKV、输出投影和 MLP。Attention 仍走当前模型的 block 和 `attn.forward`，因此普通 LoRA、Geiru Attention、`preferred_attention` 和 `optimized_attention_override` 各自按调用链生效。适配层核对专用投影确实被调用后才接受采样结果。

Director 先应用分段 LoRA 与 SigmaShift，再让 Geiru 准备当前采样阶段。CodecOPSD 在该阶段克隆上通过 `ModelPatcher` 注册对象补丁。最内层 diffusion wrapper 接收已经修改过时间及空间形状的 AV latent，处理 Capstone、当前切片及目标掩码。QKV 与输出投影使用当前前向的 `ContextVar` 取得参考行区间。异常和正常退出均清理该前向作用域，并通过 ComfyUI 卸载本阶段临时克隆。

## SelfLift 与缓存

- 同一段的参考编码只做一次。低清阶段和高清阶段分别生成有效布局。高分切片沿原有规则裁剪同画布参考，剪枝掩码随裁剪更新。奇数 latent 起点跨越两个原网格时，任一来源行保留即保留该新行。
- 每个阶段保留有限数量的布局，键包含目标 AV 网格、实际参考块、关键帧、设备及切片范围。Late Lock 开始附加 Capstone 后，目标时间维变化会生成另一个布局。
- 一次 Director 执行可复用一次加载的专用 LoRA。每段条件和布局随阶段及执行结束释放。原有一采和最终缓存继续使用，配置、上游源码、LoRA 文件、参考素材、工作流输入链和采样设置进入缓存身份。连续片段还包含前驱身份。文件按路径、大小和修改时间标识，无文件的参考张量使用内容摘要。
- CodecOPSD 缓存写入先标记未完成，写齐帧、latent、音频和交接数据后提交元数据。启用或关闭路径读取缓存时都会拒绝不匹配的 CodecOPSD 记录。工作流状态面板仅能估计已有缓存，执行期以完整指纹为准。

[兼容性与上游接口范围](COMPATIBILITY.md)
