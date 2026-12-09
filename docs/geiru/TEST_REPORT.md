# Geiru 集成测试

2026-12-09 在 Windows 便携版 ComfyUI v0.47.0 上运行。环境为 Python 3.13.14 和 PyTorch 2.14.1+cu130，执行设备为 CPU。测试使用小维度原生 H3 DiT、模拟 CLIP 和双 VAE，覆盖实际 Director 采样路径和固定子模块中的 Geiru 官方代码。

- 7 项集成测试通过，用时 106.190 秒。单独加载 fork 可注册 Director 与 Geiru 配置节点。缺少子模块时，禁用模式可运行，启用模式会提示初始化子模块。
- 覆盖参考视频时间范围、两张参考图、短尾段、音频时长、Keystone 和 Context Noise 恢复、注意力份额变化、Capstone 后置 Late Lock、模型补丁清理和分段缓存恢复。
- 连续 50 段通过，结束时 49 个受保护段的临时模型副本均已释放。第 10、30、50 段 RSS 为 993.5、1008.5、1021.8 MiB。Director 返回的帧与 PCM 底层占用 31.4 MiB。

从 fork 目录使用 ComfyUI 的 Python 执行以下命令。

```bash
python -B -s geiru_protection/tests/test_integration.py -v
```

如果 fork 检出在 ComfyUI 目录之外，可设置 `GEIRU_COMFY_ROOT` 为 ComfyUI 根目录。CPU 测试未加载模型权重，真实 H3 的画质与资源用量仍待 [云端验证](CLOUD_TEST.md)。
