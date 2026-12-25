# ComfyUI_FlammaCinema

GPU-native 35mm cinema color & depth post-processing custom node for ComfyUI (`FlammaAutoCinema3D`).

Runs directly on float32 `IMAGE` tensors on GPU (`VAEDecode` -> `FlammaAutoCinema3D` -> output) using only `torch` and `torchvision`:
- Daylight highlight roll-off (`Fuji Eterna 250D` look)
- Evening / night 3D subject-background depth separation (`Deep Chiaroscuro 3D`, `v1.1` / `v1.0`)
- Automatic subject mask via `torchvision` `lraspp_mobilenet_v3_large` with an offline prior fallback
- Optical vignette & deterministic 35mm film grain (`grain_seed`)

## Installation

Clone into `ComfyUI/custom_nodes/ComfyUI_FlammaCinema` and restart ComfyUI. No extra pip dependencies beyond `torch` and `torchvision`.
