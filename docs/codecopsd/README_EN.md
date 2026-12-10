# H3 Director CodecOPSD

## Install and connect

1. Install or update the Director and initialize the Geiru submodule. The CodecOPSD integration uses the H3 interfaces in ComfyUI `0.47.0`. [Director installation](../../README_EN.md#installation)
2. Install CodecOPSD's `comfyui/` package as a separate custom node. This integration targets CodecOPSD commit `436128ba74b67ea8722cb2530fdfb1053736f006`. Use the Python environment that starts ComfyUI to install the node package's `requirements.txt`, which selects the platform's codec reader wheel. [Upstream setup](https://github.com/Kiteretsu77/CodecOPSD/blob/436128ba74b67ea8722cb2530fdfb1053736f006/comfyui/README_H3_Ref2VA.md#install)
3. Select your existing `codecopsd_minimax_h3_ref2va.safetensors` from `models/loras/`. Keep the usual H3 Ref2VA, CLIP, video VAE and audio VAE inputs. For SelfLift, select your existing H3 3D latent upscaler from `models/latent_upscale_models/`. [Upstream model paths](https://github.com/Kiteretsu77/CodecOPSD/blob/436128ba74b67ea8722cb2530fdfb1053736f006/comfyui/README_H3_Ref2VA.md#models)
4. After restarting, connect **H3 Director CodecOPSD** to `MiniMaxH3Director.codecopsd`. If the MODEL chain already uses the standalone **CodecOPSD LoRA** node, disconnect that LoRA node. Keep the rest of your MODEL chain.

Examples are available for [CodecOPSD](../../example_workflows/RV2V_CodecOPSD.json), [with Geiru](../../example_workflows/RV2V_CodecOPSD_Geiru.json), and [with Geiru and SelfLift](../../example_workflows/RV2V_CodecOPSD_Geiru_SelfLift.json). Add your own source and reference media. For Geiru, use 24 fps RV2V with **Guide + redraw**, 22 context frames, and **From prev** on the shots that should connect.

## Settings

| Setting | Default | Effect |
| --- | --- | --- |
| `enabled` | On | The off and disconnected paths use the original Director. |
| `lora_name` / `strength` | Ref2VA CodecOPSD LoRA / `1.0` | Apply reference-row deltas with strength 0–2. Zero still validates the selected file header and skips the deltas. |
| `codec_pruning` | `default` | Choose the upstream canvas-based policy, `priority` for a fixed percentage, `threshold` for redundancy-based selection, or `off` to retain all reference rows. |
| `drop_rate` | `66` | Video drop percentage in `priority` mode (5–95). |
| `vlm_drop` | On | Drop VLM visual tokens while codec pruning is enabled. |
| `picture_size` / `video_size` | `Adjusted (CodecOPSD)` | Use the upstream sizing policy, official sizing, or input size rounded to the 32-pixel grid. |
| `vlm_precision` | `bf16` | Encode with the upstream BF16 or FP32 VLM path. |
| `debug` | Off | Log effective layouts, tiles, and token counts per stage. |

Image and video references can be mixed. The encoder carries video soundtracks and standalone reference audio. Segments with fewer than 22 usable frames in any video reference use stock Ref2VA. [Compatibility](COMPATIBILITY.md)

## Switch off or roll back

Turn off `enabled` or disconnect the config node. Use distinct cache names for comparisons. To restore the previous installation, stop ComfyUI, move the integration directory out of `custom_nodes/`, restore your backup directory, and restart. Keep the workflow and cache files for any later run with the integration.

[Architecture](ARCHITECTURE.md)
