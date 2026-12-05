from collections.abc import Callable

import torch
import torch.nn.functional as F


DNA_LIBRARY = {
    "PONY": {"std": 0.016593, "mean": -0.000042},
    "NOOBAI": {"std": 0.019757, "mean": 0.010395},
    "ILLUSTRIOUS_V1": {"std": 0.021907, "mean": 0.012189},
    "ILLUSTRIOUS_V2": {"std": 0.022665, "mean": 0.011841},
    "VELVETTE": {"std": 0.019734, "mean": 0.010366},
    "ONEOBSESSION": {"std": 0.019625, "mean": 0.010283},
    "SDXL": {"std": 0.017260, "mean": 0.000001},
    "ANIMAGINE": {"std": 0.017165, "mean": 0.000001},
}

BRIDGE_POWERS = {
    "neutral": (0.0, 0.0),
    "safe": (1.0, 1.0),
    "standard": (1.15, 0.85),
    "strong": (1.35, 0.75),
    "ultra": (1.5, 0.6),
}


def _edge_mask(latent: torch.Tensor, strength: float = 2.0) -> torch.Tensor:
    """Measure spatial edges per frame in both image and video latents."""
    dy = torch.cat(
        (torch.zeros_like(latent[..., :1, :]), (latent[..., 1:, :] - latent[..., :-1, :]).abs()),
        dim=-2,
    )
    dx = torch.cat(
        (torch.zeros_like(latent[..., :1]), (latent[..., 1:] - latent[..., :-1]).abs()),
        dim=-1,
    )
    return ((dx + dy).mean(dim=1, keepdim=True) * strength).clamp(0.0, 1.0)


def _high_frequency(latent: torch.Tensor) -> torch.Tensor:
    # Pool each spatial plane independently. Anima latents include a time axis.
    height, width = latent.shape[-2:]
    planes = latent.reshape(-1, 1, height, width)
    blurred = F.avg_pool2d(planes, kernel_size=3, stride=1, padding=1)
    return latent - blurred.reshape_as(latent)


def _report_step(
    callback: Callable | None,
    x: torch.Tensor,
    denoised: torch.Tensor,
    i: int,
    sigma: torch.Tensor,
) -> None:
    if callback is not None:
        # ComfyUI consumes the denoised prediction for previews and denoised output.
        callback({"x": x, "denoised": denoised, "i": i, "sigma": sigma})


def _sample_euler(
    model: Callable,
    x: torch.Tensor,
    sigmas: torch.Tensor,
    extra_args: dict | None,
    callback: Callable | None,
    profile: str,
) -> torch.Tensor:
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total_steps = len(sigmas) - 1

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        derivative = (x - denoised) / sigma.clamp_min(1e-12)
        progress = i / max(total_steps, 1)

        if profile == "sharp" and progress > 0.65:
            multiplier = 1.12
        elif profile == "ultra" and progress > 0.55:
            multiplier = 1.18 + progress * 0.10
        elif profile == "detail" and progress < 0.70:
            multiplier = 1.10 + progress * 0.10
        else:
            multiplier = 1.0

        x_next = x + derivative * (sigma_next - sigma) * multiplier

        if profile == "detail" and progress >= 0.70:
            detail_mask = _edge_mask(denoised)
            refine_strength = 0.05 * (1.0 - progress)
            x_next = x_next + (denoised - x_next) * refine_strength * detail_mask
            x_next = x_next + (x_next - x) * 0.03 * detail_mask
        elif profile == "dmd" and i == total_steps - 1:
            x_next = denoised + _high_frequency(denoised) * 0.15

        x = x_next
        _report_step(callback, x, denoised, i, sigma)

    return x


def sample_agga_pseudo_hires_soft(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_euler(model, x, sigmas, extra_args, callback, "soft")


def sample_agga_pseudo_hires_sharp(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_euler(model, x, sigmas, extra_args, callback, "sharp")


def sample_agga_pseudo_hires_ultra(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_euler(model, x, sigmas, extra_args, callback, "ultra")


def sample_agga_pseudo_hires_detail(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_euler(model, x, sigmas, extra_args, callback, "detail")


def sample_agga_dmd_turbo_landing(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_euler(model, x, sigmas, extra_args, callback, "dmd")


def _dpmpp_2m_step(x, denoised, old_denoised, sigma, sigma_next, sigma_previous):
    if sigma_next <= 0:
        return denoised
    if sigma_next == sigma:
        return x

    h = torch.log(sigma / sigma_next)
    ratio = sigma_next / sigma
    denoised_d = denoised
    # A repeated previous sigma provides no interval for the multistep correction.
    if old_denoised is not None and sigma_previous != sigma:
        h_last = torch.log(sigma_previous / sigma)
        r = h / h_last
        denoised_d = (1.0 + 1.0 / (2.0 * r)) * denoised - old_denoised / (2.0 * r)
    return ratio * x - torch.expm1(-h) * denoised_d


def sample_agga_dpmpp_2m_pseudo_hires(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    old_denoised = None

    for i in range(len(sigmas) - 1):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        progress = i / max(len(sigmas) - 1, 1)
        if progress > 0.60:
            denoised = denoised + _high_frequency(denoised) * (0.04 + 0.08 * progress)
        sigma_previous = sigmas[max(i - 1, 0)]
        x = _dpmpp_2m_step(x, denoised, old_denoised, sigma, sigma_next, sigma_previous)
        old_denoised = denoised
        _report_step(callback, x, denoised, i, sigma)

    return x


def sample_agga_herrscher_native(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    momentum = None

    for i in range(len(sigmas) - 1):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        derivative = (x - denoised) / sigma.clamp_min(1e-12)
        momentum = derivative if momentum is None else 0.5 * momentum + 0.5 * derivative
        x = x + momentum * (sigma_next - sigma)
        _report_step(callback, x, denoised, i, sigma)

    return x


def _sample_detail_native(model, x, sigmas, extra_args, callback, split: float):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total_steps = len(sigmas) - 1

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        progress = i / max(total_steps, 1)
        denoised = model(x, sigma * s_in, **extra_args)
        detail_mask = _edge_mask(denoised, 2.5)

        if progress >= split:
            refined = model(x, sigma * 0.95 * s_in, **extra_args)
            denoised = denoised + (refined - denoised) * (0.4 * detail_mask)
        else:
            denoised = denoised + _high_frequency(denoised) * (0.12 * detail_mask)

        x = denoised + (x - denoised) * (sigma_next / sigma.clamp_min(1e-12))
        _report_step(callback, x, denoised, i, sigma)

    return x


def sample_agga_detail_native(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_detail_native(model, x, sigmas, extra_args, callback, 0.60)


def sample_agga_hyper_detail_hybrid(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_detail_native(model, x, sigmas, extra_args, callback, 0.66)


def sample_agga_structural_detail(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total_steps = len(sigmas) - 1
    split_step = int(total_steps * 0.45)
    previous_derivative = None

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        derivative = (x - denoised) / sigma.clamp_min(1e-12)
        dt = sigma_next - sigma

        if i < split_step:
            update = derivative if previous_derivative is None else 0.5 * (derivative + previous_derivative)
            x = x + update * dt
        else:
            progress = (i - split_step) / max(total_steps - split_step, 1)
            detail_mask = _edge_mask(denoised, 2.2)
            x = x + derivative * dt * (1.0 + progress * 0.15 * detail_mask)

        previous_derivative = derivative
        _report_step(callback, x, denoised, i, sigma)

    return x


def _sample_style_repair(model, x, sigmas, extra_args, callback, strength: float):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total_steps = len(sigmas) - 1
    previous_x = x

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        progress = i / max(total_steps, 1)
        denoised = model(x, sigma * s_in, **extra_args)
        derivative = (x - denoised) / sigma.clamp_min(1e-12)
        dt = sigma_next - sigma
        detail_mask = _edge_mask(denoised, 2.8)

        if progress < 0.40:
            boost = 1.20 + progress * 0.5
            x_next = x + derivative * dt * boost
        else:
            x_next = x + derivative * dt
            x_next = x_next + (x - previous_x) * strength * detail_mask
            x_next = x_next + (denoised - x_next) * (0.05 + progress * 0.08) * detail_mask

        previous_x, x = x, x_next
        _report_step(callback, x, denoised, i, sigma)

    return x


def sample_agga_style_repair(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_style_repair(model, x, sigmas, extra_args, callback, 0.035)


def sample_agga_style_repair_ultra(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    return _sample_style_repair(model, x, sigmas, extra_args, callback, 0.053)


def sample_agga_pixel_master(model, x, sigmas, extra_args=None, callback=None, disable=False, **kwargs):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total_steps = len(sigmas) - 1

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)
        x = x + ((x - denoised) / sigma.clamp_min(1e-12)) * (sigma_next - sigma)
        if i == total_steps - 1:
            height, width = denoised.shape[-2:]
            small_size = (max(1, int(height / 1.88)), max(1, int(width / 1.88)))
            # Resize only height and width, keeping any time axis intact.
            planes = denoised.reshape(-1, 1, height, width)
            pixelated = F.interpolate(planes, size=small_size, mode="area")
            x = F.interpolate(pixelated, size=(height, width), mode="nearest").reshape_as(denoised)
        _report_step(callback, x, denoised, i, sigma)

    return x


def sample_agga_smart_combo(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=False,
    mode="auto",
    engine_1="euler",
    engine_2="dpmpp_2m",
    split_percent=50.0,
    **kwargs,
):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    total_steps = len(sigmas) - 1
    old_denoised = None
    current_engine = None
    switch_step = int(total_steps * split_percent / 100.0)

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        denoised = model(x, sigma * s_in, **extra_args)

        if mode == "fusion":
            engine = engine_1 if i < switch_step else engine_2
        elif total_steps > 15:
            engine = "flash"
        elif current_engine is None:
            energy = denoised.std()
            if energy < 0.88:
                engine = "euler"
            elif energy > 1.25:
                engine = "dpmpp_2m"
            else:
                engine = "native"
        else:
            engine = current_engine

        if engine != current_engine:
            # Multistep history is valid only within the same solver.
            old_denoised = None
        current_engine = engine

        if engine == "dpmpp_2m":
            x = _dpmpp_2m_step(x, denoised, old_denoised, sigma, sigma_next, sigmas[max(i - 1, 0)])
        else:
            derivative = (x - denoised) / sigma.clamp_min(1e-12)
            progress = i / max(total_steps, 1)
            multiplier = 1.08 + 0.18 * max(0.0, (progress - 0.5) / 0.5) if engine == "flash" else 1.0
            x = x + derivative * (sigma_next - sigma) * multiplier
            if engine == "flash" and i == total_steps - 1:
                x = x + _high_frequency(denoised) * 0.15

        old_denoised = denoised
        _report_step(callback, x, denoised, i, sigma)

    return x


def sample_agga_universal_bridge(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=False,
    source="SDXL",
    target="PONY",
    power="standard",
    **kwargs,
):
    extra_args = {} if extra_args is None else extra_args
    s_in = x.new_ones([x.shape[0]])
    scale_strength, mean_strength = BRIDGE_POWERS[power]
    source_dna = DNA_LIBRARY.get(source)
    target_dna = DNA_LIBRARY.get(target)
    total_steps = len(sigmas) - 1

    for i in range(total_steps):
        sigma, sigma_next = sigmas[i], sigmas[i + 1]
        progress = i / max(total_steps, 1)
        denoised = torch.nan_to_num(model(x, sigma * s_in, **extra_args), nan=0.0, posinf=4.0, neginf=-4.0)
        magnitude = denoised.std(correction=0)
        if source_dna is None:
            source_name = min(DNA_LIBRARY, key=lambda key: abs(DNA_LIBRARY[key]["std"] - magnitude.item()))
            source_dna = DNA_LIBRARY[source_name]
        if target_dna is None:
            target_dna = source_dna
        influence = 1.0 - (2.0 * progress - 1.0) ** 4

        if power == "neutral":
            if 0.35 < progress < 0.85 and magnitude >= 0.90:
                denoised = denoised + _high_frequency(denoised) * 0.16
        else:
            scale_ratio = (denoised.new_tensor(target_dna["std"]) / (magnitude + 1e-6)).clamp(0.6, 1.4)
            denoised = denoised * (1.0 + (scale_ratio - 1.0) * influence * scale_strength)
            denoised = denoised + (target_dna["mean"] - source_dna["mean"]) * influence * mean_strength
            if magnitude < 0.88:
                # Amplify contrast around the mean so flat latents stay bounded.
                mean = denoised.mean()
                denoised = mean + (denoised - mean) * (0.95 / magnitude.clamp_min(1e-6))

        derivative = (x - denoised) / sigma.clamp_min(1e-4)
        x = x + derivative * (sigma_next - sigma)
        _report_step(callback, x, denoised, i, sigma)

    return x


SAMPLER_FUNCTIONS = {
    "agga_pseudo_hires_soft": sample_agga_pseudo_hires_soft,
    "agga_pseudo_hires_sharp": sample_agga_pseudo_hires_sharp,
    "agga_pseudo_hires_ultra": sample_agga_pseudo_hires_ultra,
    "agga_dpmpp_2m_pseudo_hires": sample_agga_dpmpp_2m_pseudo_hires,
    "agga_smart_combo": sample_agga_smart_combo,
    "agga_pseudo_hires_detail": sample_agga_pseudo_hires_detail,
    "agga_dmd_turbo_landing": sample_agga_dmd_turbo_landing,
    "agga_herrscher_native": sample_agga_herrscher_native,
    "agga_detail_native": sample_agga_detail_native,
    "agga_hyper_detail_hybrid": sample_agga_hyper_detail_hybrid,
    "agga_structural_detail": sample_agga_structural_detail,
    "agga_style_repair": sample_agga_style_repair,
    "agga_style_repair_ultra": sample_agga_style_repair_ultra,
    "agga_pixel_master": sample_agga_pixel_master,
    "agga_universal_bridge": sample_agga_universal_bridge,
}
