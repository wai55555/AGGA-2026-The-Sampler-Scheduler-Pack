# AGGA 2026 for ComfyUI

This custom node extension adds AGGA samplers and schedules to ComfyUI's existing sampling nodes. See the [main README](README.md) for the original A1111 and Forge instructions.

## Install

Clone this repository into `ComfyUI/custom_nodes`, then restart ComfyUI:

```shell
cd ComfyUI/custom_nodes
git clone --branch comfyui-support https://github.com/wai55555/AGGA-2026-The-Sampler-Scheduler-Pack.git
```

No extra Python packages are required.

## Use

After restarting, the AGGA samplers appear in the existing **KSampler Select** and KSampler sampler dropdowns. AGGA schedules appear in **Basic Scheduler** and the scheduler dropdowns.

For an advanced graph, connect **KSampler Select** and **Basic Scheduler** to **Sampler Custom Advanced**. The **AGGA Fusion Sampler** node replaces the A1111 prompt tags such as `fsn_euler_dpm` and `split_70`; choose Auto or Fusion and set the engines and split percentage explicitly. **AGGA Universal Bridge Sampler** replaces the A1111 prompt commands such as `Hacia_Pony` and `Modo_Safe` with source, target, and power inputs.

### Samplers

`agga_pseudo_hires_soft`, `agga_pseudo_hires_sharp`, `agga_pseudo_hires_ultra`, `agga_dpmpp_2m_pseudo_hires`, `agga_smart_combo`, `agga_pseudo_hires_detail`, `agga_dmd_turbo_landing`, `agga_herrscher_native`, `agga_detail_native`, `agga_hyper_detail_hybrid`, `agga_structural_detail`, `agga_style_repair`, `agga_style_repair_ultra`, `agga_pixel_master`, and `agga_universal_bridge`.

### Schedulers

`agga_dmd_p`, `agga_log`, `agga_dyn_rho`, `agga_pseudo`, `agga_smart`, `agga_ays_anchor`, `agga_style_anchor`, `agga_style_ultra`, `agga_double_anchor`, `agga_lub`, `agga_pixel`, and `agga_pixel_v2`.

## Notes

- The prompt inspection and A1111 `shared.state` hooks were replaced with ComfyUI sampler registration and explicit node inputs.
- Universal Bridge applies the pack's heuristic latent mean and standard deviation adjustment. It does not inspect checkpoint or LoRA metadata.
- The sampler and scheduler implementations live in `src/`. The legacy `sd_*.py` modules remain for the A1111/Forge integration.

## Verified in ComfyUI

On Windows with ComfyUI 0.46.0 and a GeForce RTX 4070 (12 GB), the running server exposed **15 AGGA samplers and 12 AGGA schedulers** in KSampler. Both dedicated sampler nodes, Fusion and Universal Bridge, also registered successfully.

An end-to-end KSampler sweep generated **30 of 30 images** with Anima base v1.0 and the Anima Turbo 4-step LoRA variants `v4` and `v4_longer`. Each of the 15 samplers ran once per LoRA at 1024x1024, 8 steps, CFG 1, LoRA strength 1.0, denoise 1.0, and seed 2219905169. The sweep used the KSampler defaults for Smart Combo and Universal Bridge.

| AGGA sampler suffix (prefix `agga_`) | Scheduler |
| --- | --- |
| `pseudo_hires_soft`, `pseudo_hires_sharp`, `pseudo_hires_ultra` | `agga_pseudo` |
| `dpmpp_2m_pseudo_hires`, `hyper_detail_hybrid`, `structural_detail` | `agga_dyn_rho` |
| `smart_combo`, `herrscher_native` | `agga_smart` |
| `pseudo_hires_detail`, `detail_native` | `agga_log` |
| `dmd_turbo_landing` | `agga_dmd_p` |
| `style_repair` | `agga_style_anchor` |
| `style_repair_ultra` | `agga_style_ultra` |
| `pixel_master` | `agga_pixel_v2` |
| `universal_bridge` | `agga_lub` |

The sweep verifies generation for these sampler and scheduler pairs in the stated environment. Dedicated node settings and image parity with the A1111 or Forge implementations were outside this sweep.
