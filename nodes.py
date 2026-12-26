"""ComfyUI GPU node: FlammaAutoCinema3D (Fuji-Open / Auto-Cinema 3D v1.1 / v1.0).

Adaptive 35mm cinema color & depth post-processing running directly on the
float32 VAEDecode IMAGE tensor BEFORE JPEG encoding:
  - fuji_open (with strength=0.72): caps night <= 0.25 so dark rooms stay open
    and luminous while preserving daylight Fuji Eterna highlight rolloff & skin.
  - v1.1 / v1.0: daylight Fuji Eterna 250D highlight rolloff <-> Deep Chiaroscuro
    3D depth separation at night.

Dependencies: only torch + torchvision (both pre-installed in splugeola/comfyui).
Never raises on segmentation fallback so a GPU pod is never retired on CDN glitches.
Exposes read-only GET /flamma/cinema_status on ComfyUI PromptServer to confirm
whether torchvision lraspp_mobilenet_v3_large loaded or fell back to the prior.
"""

from __future__ import annotations

import logging
import math
import socket
import time
from typing import Any, Optional

import torch
import torch.nn.functional as F

logger = logging.getLogger("flamma.auto_cinema_3d")

_M1 = (
    (0.4122214708, 0.5363325363, 0.0514459929),
    (0.2119034982, 0.6806995451, 0.1073969566),
    (0.0883024619, 0.2817188376, 0.6299787005),
)
_M2 = (
    (0.2104542553, 0.7936177850, -0.0040720468),
    (1.9779984951, -2.4285922050, 0.4505937099),
    (0.0259040371, 0.7827717662, -0.8086757660),
)

_MAT_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_SEG_MODEL = None
_SEG_LOAD_FAILED = False
_SEG_LOAD_ERROR = ""
_VOC_PERSON_CLASS = 15
_ROUTES_REGISTERED = False

_STATUS: dict[str, Any] = {
    "frames_processed": 0,
    "last_version": "",
    "last_strength": None,
    "last_night_raw": None,
    "last_night_used": None,
    "last_mask_backend": "",
    "last_mask_mean": None,
    "last_ms": None,
}


def get_cinema_status() -> dict[str, Any]:
    """Snapshot of FlammaAutoCinema3D runtime state (segmentation backend & timing)."""
    return {
        **_STATUS,
        "seg_loaded": _SEG_MODEL is not None,
        "seg_load_failed": _SEG_LOAD_FAILED,
        "seg_load_error": _SEG_LOAD_ERROR,
    }


def _matrices(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    mats = _MAT_CACHE.get(device)
    if mats is None:
        m1 = torch.tensor(_M1, dtype=torch.float32, device=device)
        m2 = torch.tensor(_M2, dtype=torch.float32, device=device)
        i1 = torch.linalg.inv(m1)
        i2 = torch.linalg.inv(m2)
        mats = (m1, m2, i1, i2)
        _MAT_CACHE[device] = mats
    return mats


def _srgb_to_linear(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.04045, c / 12.92, torch.pow(((c + 0.055) / 1.055).clamp_min(1e-7), 2.4))


def _linear_to_srgb(c: torch.Tensor) -> torch.Tensor:
    c = c.clamp(0.0, 1.0)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * torch.pow(c.clamp_min(1e-7), 1.0 / 2.4) - 0.055)


def _signed_cbrt(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.pow(x.abs().clamp_min(1e-9), 1.0 / 3.0)


def _rgb_to_oklab(rgb: torch.Tensor) -> torch.Tensor:
    m1, m2, _, _ = _matrices(rgb.device)
    lms = _srgb_to_linear(rgb) @ m1.T
    return _signed_cbrt(lms) @ m2.T


def _oklab_to_linear_rgb(lab: torch.Tensor) -> torch.Tensor:
    _, _, i1, i2 = _matrices(lab.device)
    lms_c = lab @ i2.T
    return (lms_c * lms_c * lms_c) @ i1.T


def _fft_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """2D Gaussian blur matching NumPy rfft2 + reflect padding on (H, W) float32 tensor."""
    if sigma <= 0.05:
        return x
    h, w = x.shape
    p = min(max(2, int(3.0 * sigma) + 1), min(h, w) - 1)
    y = F.pad(x.unsqueeze(0).unsqueeze(0), (p, p, p, p), mode="reflect").squeeze(0).squeeze(0)
    yh, yw = y.shape
    fy = torch.fft.fftfreq(yh, device=x.device, dtype=torch.float32)[:, None]
    fx = torch.fft.rfftfreq(yw, device=x.device, dtype=torch.float32)[None, :]
    kernel = torch.exp((-2.0 * (math.pi * sigma) ** 2) * (fy * fy + fx * fx))
    out = torch.fft.irfft2(torch.fft.rfft2(y) * kernel, s=(yh, yw))
    return out[p : yh - p, p : yw - p]


def _interp_1d(x: torch.Tensor, xp: torch.Tensor, fp: torch.Tensor) -> torch.Tensor:
    """Piecewise-linear interpolation matching np.interp on 1D sorted xp, fp."""
    flat = x.contiguous().reshape(-1)
    idx = torch.searchsorted(xp.contiguous(), flat).clamp(1, xp.numel() - 1)
    x0 = xp[idx - 1]
    x1 = xp[idx]
    y0 = fp[idx - 1]
    y1 = fp[idx]
    t = ((flat - x0) / (x1 - x0).clamp_min(1e-7)).clamp(0.0, 1.0)
    return (y0 + t * (y1 - y0)).reshape(x.shape)


def _fallback_subject_mask(rgb: torch.Tensor) -> torch.Tensor:
    """Offline fallback mask if torchvision weights cannot be loaded (never fails)."""
    h, w, _ = rgb.shape
    yy = torch.linspace(0.0, 1.0, h, device=rgb.device)[:, None]
    xx = torch.linspace(0.0, 1.0, w, device=rgb.device)[None, :]
    r2 = ((xx - 0.5) * 1.25) ** 2 + ((yy - 0.46) * 0.95) ** 2
    prior = torch.exp(-r2 / 0.22)
    lab = _rgb_to_oklab(rgb)
    hue = torch.rad2deg(torch.atan2(lab[..., 2], lab[..., 1]))
    chroma = torch.hypot(lab[..., 1], lab[..., 2])
    skin = ((hue > 20.0) & (hue < 78.0) & (chroma > 0.035) & (lab[..., 0] > 0.22) & (lab[..., 0] < 0.90)).float()
    skin_soft = _fft_blur(skin, w * 0.04)
    return torch.maximum(prior * 0.85, (skin_soft * 1.4).clamp(0.0, 1.0)).clamp(0.0, 1.0)


def _auto_person_mask(rgb: torch.Tensor) -> tuple[torch.Tensor, str]:
    """Fast GPU person foreground mask using built-in torchvision LRASPP MobileNetV3 (12.9 MB)."""
    global _SEG_MODEL, _SEG_LOAD_FAILED, _SEG_LOAD_ERROR
    if _SEG_LOAD_FAILED:
        return _fallback_subject_mask(rgb), "fallback_error"

    device = rgb.device
    if _SEG_MODEL is None:
        prev_timeout = socket.getdefaulttimeout()
        try:
            socket.setdefaulttimeout(20.0)
            from torchvision.models.segmentation import (
                LRASPP_MobileNet_V3_Large_Weights,
                lraspp_mobilenet_v3_large,
            )

            model = lraspp_mobilenet_v3_large(
                weights=LRASPP_MobileNet_V3_Large_Weights.COCO_WITH_VOC_LABELS_V1
            )
            model.eval()
            _SEG_MODEL = model.to(device)
            _SEG_LOAD_ERROR = ""
            logger.info("FlammaAutoCinema3D: loaded torchvision lraspp_mobilenet_v3_large on %s", device)
        except Exception as exc:
            oom_type = getattr(torch.cuda, "OutOfMemoryError", ())
            if oom_type and isinstance(exc, oom_type):
                logger.warning("FlammaAutoCinema3D: transient CUDA OOM loading mask (%s); fallback for this frame", exc)
                return _fallback_subject_mask(rgb), "fallback_runtime_error"
            logger.warning("FlammaAutoCinema3D: person segmentation load failed (%s); using offline prior", exc)
            _SEG_LOAD_FAILED = True
            _SEG_LOAD_ERROR = f"{type(exc).__name__}: {exc}"
            return _fallback_subject_mask(rgb), "fallback_error"
        finally:
            socket.setdefaulttimeout(prev_timeout)

    try:
        if next(_SEG_MODEL.parameters()).device != device:
            _SEG_MODEL = _SEG_MODEL.to(device)

        h, w, _ = rgb.shape
        scale = min(1.0, 384.0 / max(h, w))
        sh = max(64, int(round(h * scale / 16.0)) * 16)
        sw = max(64, int(round(w * scale / 16.0)) * 16)
        inp = rgb.permute(2, 0, 1).unsqueeze(0)
        inp = F.interpolate(inp, size=(sh, sw), mode="bilinear", align_corners=False)
        mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
        std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        inp = (inp - mean) / std
        with torch.inference_mode():
            logits = _SEG_MODEL(inp)["out"]
            probs = torch.softmax(logits, dim=1)[:, _VOC_PERSON_CLASS : _VOC_PERSON_CLASS + 1]
            mask = F.interpolate(probs, size=(h, w), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
        mask = _fft_blur(mask.clamp(0.0, 1.0), max(1.0, w * 0.006)).clamp(0.0, 1.0)
        # On non-photoreal anime/anthro or extreme close-ups COCO-VOC may miss the subject completely.
        if float(mask.mean().item()) < 0.04:
            return _fallback_subject_mask(rgb), "fallback_lraspp_low_area"
        return mask, "lraspp_mobilenet_v3_large"
    except Exception as exc:
        logger.warning("FlammaAutoCinema3D: transient segmentation error (%s); fallback for this frame", exc)
        return _fallback_subject_mask(rgb), "fallback_runtime_error"


def grade_tensor_auto_cinema_3d(
    rgb: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    version: str = "v1.1",
    strength: float = 1.0,
    grain_strength: float = 1.0,
    grain_seed: int = 17,
    use_person_mask: bool = True,
    deblock_shadows: bool = False,
) -> torch.Tensor:
    """Apply Auto-Cinema 3D (fuji_open, v1.1, or v1.0) to a single (H, W, 3) float32 sRGB tensor in [0, 1]."""
    t0 = time.perf_counter()
    src = rgb.float().clamp(0.0, 1.0)
    if strength <= 0.0:
        return src

    h, w, _ = src.shape
    device = src.device
    v11 = version != "v1.0"

    if mask is not None:
        m = mask.float().to(device)
        if m.shape != (h, w):
            m = F.interpolate(m.unsqueeze(0).unsqueeze(0), size=(h, w), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
        m = m.clamp(0.0, 1.0)
        mask_backend = "external"
    elif use_person_mask:
        m, mask_backend = _auto_person_mask(src)
    else:
        m = _fallback_subject_mask(src)
        mask_backend = "fallback_disabled"

    o = _rgb_to_oklab(src)

    # 0. Optional shadow deblocking (only needed on already JPEG-compressed inputs, off for raw VAE output)
    if deblock_shadows:
        dw = ((0.14 - o[..., 0]) / 0.10).clamp(0.0, 1.0)
        for ch in range(3):
            o[..., ch] = o[..., ch] * (1.0 - 0.55 * dw) + _fft_blur(o[..., ch], 1.1) * (0.55 * dw)

    L = o[..., 0]
    L_sub = L[::2, ::2].reshape(-1)
    p50 = float(torch.median(L_sub).item())
    p92 = float(torch.quantile(L_sub, 0.92).item())
    raw_night = max(0.0, min(1.0, (0.48 - p50) / 0.16)) * max(0.25, min(1.0, (0.86 - p92) / 0.18))
    night = min(raw_night, 0.25) if version == "fuji_open" else raw_night
    hi_bright = max(0.0, min(1.0, (p92 - 0.72) / 0.14))

    lamp = ((L - 0.74) / 0.08).clamp(0.0, 1.0)
    neon = ((o[..., 1] - 0.10) / 0.06).clamp(0.0, 1.0)

    # 1. Background 3D depth separation
    big = _fft_blur(L, w * 0.035)
    bg = (m < 0.2) & (lamp < 0.5)
    if float(bg.float().mean().item()) > 0.03:
        bg_vals = big[bg]
        if bg_vals.numel() > 200_000:
            bg_vals = bg_vals[:: max(1, bg_vals.numel() // 200_000)]
        qs = torch.tensor((0.50, 0.75, 0.90), device=device, dtype=torch.float32)
        q = torch.quantile(bg_vals, qs)
        tgt_dark = torch.tensor((0.215, 0.275, 0.355) if v11 else (0.16, 0.22, 0.30), device=device)
        tgt_day = torch.minimum(q, q * torch.tensor((0.92, 0.89, 0.86), device=device))
        tgt = night * torch.minimum(q, tgt_dark) + (1.0 - night) * tgt_day

        x_base = torch.cat([torch.tensor([0.08], device=device), q]) + torch.arange(4, device=device) * 1e-3
        x_mono = torch.cummax(x_base, dim=0).values
        xp = torch.cat([torch.tensor([0.0], device=device), x_mono, torch.tensor([1.0], device=device)])
        y_hi = 0.90 if v11 else 0.88
        yp = torch.cat([torch.tensor([0.0, 0.08], device=device), torch.minimum(q, tgt), torch.tensor([y_hi], device=device)])
        k = (_interp_1d(big, xp, yp) / big.clamp_min(1e-3)).clamp_max(1.0)
        k = 1.0 - (1.0 - k) * (1.0 - m) * (1.0 - lamp) * (1.0 - 0.65 * neon)
        o = o * k.unsqueeze(-1)

    # 2. Local 3D light sculpting on subject
    sculpt = (0.02 + 0.105 * night) if v11 else (0.02 + 0.12 * night)
    detail = o[..., 0] - _fft_blur(o[..., 0], w * 0.025)
    o = o.clone()
    o[..., 0] = (o[..., 0] + sculpt * m * detail).clamp(0.0, 0.96)

    # 3. Highlight rolloff + champagne/amber halation
    lin_rgb = _oklab_to_linear_rgb(o).clamp_min(0.0)
    gain = 1.0 + (0.12 if v11 else 0.14) * night * (1.0 - 0.6 * hi_bright)
    roll = 0.22 + 0.12 * hi_bright
    lin_rgb = lin_rgb / (1.0 + roll * (lin_rgb - 0.35).clamp_min(0.0)) * gain
    lum = lin_rgb[..., 0] * 0.2126 + lin_rgb[..., 1] * 0.7152 + lin_rgb[..., 2] * 0.0722
    hot = ((lum - 0.50) / 0.34).clamp(0.0, 1.0) * lum + ((lin_rgb[..., 0] - 0.26) / 0.38).clamp(0.0, 1.0) * neon * 0.45
    hal = 0.6 * _fft_blur(hot, w * 0.005) + 0.4 * _fft_blur(hot, w * 0.022)
    hal_day = torch.tensor((1.0, 0.82, 0.64), device=device)
    hal_night = torch.tensor((1.0, 0.44, 0.18), device=device)
    hal_col = (1.0 - night) * hal_day + night * hal_night
    hal_w = 0.07 + (0.085 if v11 else 0.09) * night
    lin_rgb = lin_rgb + hal_w * hal.unsqueeze(-1) * hal_col

    # 4. Adaptive filmic contrast + Fuji Eterna highlight ceiling + skin & shadow tint
    o = _rgb_to_oklab(_linear_to_srgb(lin_rgb))
    L = o[..., 0]
    hue = torch.rad2deg(torch.atan2(o[..., 2], o[..., 1]))
    chroma = torch.hypot(o[..., 1], o[..., 2])
    c_gain = (1.04 + 0.085 * night) if v11 else (1.05 + 0.12 * night)
    L_out = 0.45 + (L - 0.45) * c_gain
    o[..., 0] = torch.where(L_out > 0.82, 0.82 + 0.12 * torch.tanh((L_out - 0.82) / 0.14), L_out.clamp(0.0, 1.0))

    sk = (m > 0.55) & (hue > 24.0) & (hue < 76.0) & (chroma > 0.04) & (o[..., 0] > 0.26) & (o[..., 0] < 0.88)
    has_sk = float(sk.float().mean().item()) > 0.008
    w_sk = (_fft_blur(sk.float(), w * 0.005) * m) if has_sk else torch.zeros((h, w), device=device)
    sh_w = ((0.38 - o[..., 0]) / 0.28).clamp(0.0, 1.0) * (1.0 - 0.90 * w_sk) * (1.0 - 0.8 * neon)
    hi_w = ((o[..., 0] - 0.52) / 0.34).clamp(0.0, 1.0)

    sh_a = -0.009 if v11 else -0.010
    sh_b = -0.013 if v11 else -0.014
    o[..., 1] = o[..., 1] + (-0.015 * (1.0 - night) + sh_a * night) * sh_w + (0.002 + 0.002 * night) * hi_w
    o[..., 2] = o[..., 2] + (-0.008 * (1.0 - night) + sh_b * night) * sh_w + (0.006 + 0.006 * night) * hi_w
    if has_sk:
        tgt_a = 0.049 + 0.004 * night
        tgt_b = 0.051 + 0.006 * night
        med_a = float(torch.median(o[..., 1][sk]).item())
        med_b = float(torch.median(o[..., 2][sk]).item())
        o[..., 1] = o[..., 1] + 0.75 * w_sk * max(-0.014, min(0.014, tgt_a - med_a))
        o[..., 2] = o[..., 2] + 0.75 * w_sk * max(-0.014, min(0.014, tgt_b - med_b))
    pop_w = (0.026 if v11 else 0.025) * night * (1.0 - hi_bright)
    o[..., 0] = (o[..., 0] + pop_w * w_sk).clamp(0.0, 0.95)

    # 5. Matte film black toe
    L2 = o[..., 0]
    t = 0.095 * (1.0 - night) + (0.092 if v11 else 0.078) * night
    o[..., 0] = torch.where(L2 < 2.0 * t, t + (L2 * L2) / (4.0 * t), L2)

    # 6. Optical lens vignette
    yy = (torch.arange(h, device=device, dtype=torch.float32) / float(h) - 0.45)[:, None]
    xx = ((torch.arange(w, device=device, dtype=torch.float32) / float(w) - 0.5) * 1.15)[None, :]
    r2 = xx * xx + yy * yy
    v_str = (0.12 + 0.12 * night) if v11 else (0.13 + 0.19 * night)
    vig = 1.0 - v_str * ((r2 - 0.14) / 0.42).clamp(0.0, 1.0) * (1.0 - 0.78 * m)
    o[..., 0] = o[..., 0] * vig

    # 7. Deterministic organic 35mm film grain
    if grain_strength > 0.0:
        gen = torch.Generator(device=device).manual_seed(int(grain_seed) & 0x7FFFFFFF)
        n = _fft_blur(torch.randn((h, w), generator=gen, device=device, dtype=torch.float32), 0.65)
        n = n / n.std().clamp_min(1e-6)
        gx = torch.tensor((0.08, 0.28, 0.48, 0.75, 0.95), device=device)
        gy = torch.tensor((0.0012, 0.0034, 0.0044, 0.0032, 0.0009), device=device)
        amp = _interp_1d(o[..., 0], gx, gy) * float(grain_strength)
        o[..., 0] = o[..., 0] + n * amp
        for c in (1, 2):
            cn = _fft_blur(torch.randn((h, w), generator=gen, device=device, dtype=torch.float32), 0.95)
            o[..., c] = o[..., c] + 0.20 * amp * (cn / cn.std().clamp_min(1e-6))

    out = _linear_to_srgb(_oklab_to_linear_rgb(o)).clamp(0.0, 1.0)
    if strength < 1.0:
        out = src * (1.0 - strength) + out * strength

    _STATUS["frames_processed"] += 1
    _STATUS["last_version"] = version
    _STATUS["last_strength"] = round(float(strength), 4)
    _STATUS["last_night_raw"] = round(raw_night, 4)
    _STATUS["last_night_used"] = round(night, 4)
    _STATUS["last_mask_backend"] = mask_backend
    _STATUS["last_mask_mean"] = round(float(m.mean().item()), 4)
    _STATUS["last_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return out


class FlammaAutoCinema3D:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "version": (["fuji_open", "v1.1", "v1.0"], {"default": "v1.1"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.01}),
                "grain_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.1}),
                "use_person_mask": ("BOOLEAN", {"default": True}),
                "deblock_shadows": ("BOOLEAN", {"default": False}),
                # Named grain_seed (not seed) so workflows.randomize_seed/set_seed/read_seed only target KSampler.
                "grain_seed": ("INT", {"default": 17, "min": 0, "max": 2147483647}),
            },
            "optional": {
                "mask": ("MASK",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "apply"
    CATEGORY = "Flamma/Color"

    def apply(
        self,
        images: torch.Tensor,
        version: str = "v1.1",
        strength: float = 1.0,
        grain_strength: float = 1.0,
        use_person_mask: bool = True,
        deblock_shadows: bool = False,
        grain_seed: int = 17,
        mask: Optional[torch.Tensor] = None,
    ):
        try:
            import comfy.model_management as mm
            device = mm.get_torch_device()
        except Exception:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        batch = images.shape[0]
        out_list = []
        with torch.inference_mode():
            for i in range(batch):
                frame = images[i].to(device=device, dtype=torch.float32)
                m_i = None
                if mask is not None:
                    m_i = mask[i] if mask.ndim == 3 and mask.shape[0] > i else (mask[0] if mask.ndim == 3 else mask)
                graded = grade_tensor_auto_cinema_3d(
                    frame,
                    mask=m_i,
                    version=version,
                    strength=float(strength),
                    grain_strength=float(grain_strength),
                    grain_seed=int(grain_seed) + i,
                    use_person_mask=bool(use_person_mask),
                    deblock_shadows=bool(deblock_shadows),
                )
                out_list.append(graded.to(device=images.device, dtype=torch.float32))
        return (torch.stack(out_list, dim=0),)


def _register_cinema_routes() -> None:
    """Register lightweight read-only GET /flamma/cinema_status on ComfyUI PromptServer."""
    global _ROUTES_REGISTERED
    if _ROUTES_REGISTERED:
        return
    try:
        from aiohttp import web
        from server import PromptServer

        instance = getattr(PromptServer, "instance", None)
        if instance is None:
            return

        @instance.routes.get("/flamma/cinema_status")
        async def flamma_cinema_status(_request):
            return web.json_response(get_cinema_status())

        _ROUTES_REGISTERED = True
    except Exception:
        pass


_register_cinema_routes()

NODE_CLASS_MAPPINGS = {
    "FlammaAutoCinema3D": FlammaAutoCinema3D,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "FlammaAutoCinema3D": "Flamma Auto-Cinema 3D",
}
