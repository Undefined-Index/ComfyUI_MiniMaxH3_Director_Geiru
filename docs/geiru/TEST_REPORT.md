# Geiru 集成测试

2026-12-09 在 Windows 便携版 ComfyUI v0.47.0 上运行。环境为 Python 3.13.14 和 PyTorch 2.14.1+cu130，执行设备为 CPU。测试使用小维度原生 H3 DiT、模拟 CLIP 和双 VAE，覆盖实际 Director 采样路径和固定子模块中的 Geiru 官方代码。

- 11 项集成测试通过，用时 186.684 秒。Director 原有的 23 项测试全部通过。单独加载 fork 可注册 Director 与 Geiru 配置节点。缺少子模块时，启用保护会提示初始化子模块。
- 覆盖参考视频时间范围、两张参考图、短尾段、音频时长、Keystone 和 Context Noise 恢复、注意力份额变化、Capstone 后置 Late Lock、模型补丁清理和分段缓存恢复。
- 连续 50 段通过，结束时 49 个受保护段的临时模型副本均已释放。普通一采的初次测试中，第 10、30、50 段 RSS 为 993.5、1008.5、1021.8 MiB，Director 返回的帧与 PCM 底层占用 31.4 MiB。
- SelfLift 使用测试用 3D latent 放大器，验证两个画布的 Keystone 和 Context Noise、升维前的槽位恢复、音频遮罩及参考顺序、高清分块的 Capstone 步数、原生低清缓存恢复、等尺寸回退及关闭 Geiru 的原版路径。

从 fork 目录使用 ComfyUI 的 Python 执行以下命令。

```bash
python -B -s geiru_protection/tests/test_integration.py -v
```

如果 fork 检出在 ComfyUI 目录之外，可设置 `GEIRU_COMFY_ROOT` 为 ComfyUI 根目录。普通一采已在云端实跑并确认输出符合预期。SelfLift 的画质和资源用量待使用真实权重在云端复测。 [云端验证](CLOUD_TEST.md)
