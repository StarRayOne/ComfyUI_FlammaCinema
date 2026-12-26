# ComfyUI_FlammaCinema

GPU-accelerated 35mm cinema color & 3D depth post-processing node (`FlammaAutoCinema3D`) for ComfyUI:
- `fuji_open` (recommended with `strength=0.72`): caps `night <= 0.25` so dark rooms keep open shadows while preserving Fuji Eterna daylight rolloff and warm skin.
- `v1.1` / `v1.0`: full Auto-Cinema 3D presets.

Runs directly on float32 VAEDecode tensors on CUDA (~15–25 ms on RTX 5090), uses built-in `torchvision` `lraspp_mobilenet_v3_large` with an offline fallback prior, and exposes read-only `GET /flamma/cinema_status` on PromptServer to inspect the active mask backend and timing.
