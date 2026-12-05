import math

import torch


def _base_sigmas(n: int, sigma_min: float, sigma_max: float, device="cpu") -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = torch.device(device)
    steps = torch.linspace(0.0, 1.0, n, device=device, dtype=torch.float32)
    sigma_min_tensor = torch.tensor(max(float(sigma_min), 1e-12), device=device, dtype=torch.float32)
    sigma_max_tensor = torch.tensor(max(float(sigma_max), float(sigma_min_tensor)), device=device, dtype=torch.float32)
    return steps, sigma_min_tensor, sigma_max_tensor


def _append_zero(sigmas: torch.Tensor) -> torch.Tensor:
    return torch.cat((sigmas, sigmas.new_zeros(1)))


def _log_curve(n: int, sigma_min: float, sigma_max: float, warped_steps: torch.Tensor, device="cpu") -> torch.Tensor:
    steps, sigma_min_tensor, sigma_max_tensor = _base_sigmas(n, sigma_min, sigma_max, device)
    warped_steps = warped_steps.clamp(0.0, 1.0)
    # Keep a small decrease on plateaus for multistep solvers.
    warped_steps = torch.lerp(warped_steps, steps, 0.01)
    sigmas = sigma_max_tensor * torch.pow(sigma_min_tensor / sigma_max_tensor, warped_steps)
    if n == 1:
        sigmas[0] = sigma_max_tensor
    return _append_zero(sigmas)


def get_sigmas_agga_dmd(n, sigma_min, sigma_max, device="cpu"):
    steps, sigma_min_tensor, sigma_max_tensor = _base_sigmas(n, sigma_min, sigma_max, device)
    rho = 7.0
    minimum = sigma_min_tensor.pow(1.0 / rho)
    maximum = sigma_max_tensor.pow(1.0 / rho)
    return _append_zero((maximum + steps * (minimum - maximum)).pow(rho))


def get_sigmas_log_linear(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    return _log_curve(n, sigma_min, sigma_max, steps, device)


def get_sigmas_dynamic_rho(n, sigma_min, sigma_max, device="cpu", rho_start=5.0, rho_end=9.0):
    steps, sigma_min_tensor, sigma_max_tensor = _base_sigmas(n, sigma_min, sigma_max, device)
    rho = rho_start + (rho_end - rho_start) * steps
    minimum = sigma_min_tensor.pow(1.0 / rho)
    maximum = sigma_max_tensor.pow(1.0 / rho)
    return _append_zero((maximum + steps * (minimum - maximum)).pow(rho))


def get_sigmas_pseudo_native(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    warped = steps + 0.08 * torch.sin(steps * math.pi)
    return _log_curve(n, sigma_min, sigma_max, warped, device)


def get_sigmas_style_anchor(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    warped = steps + 0.15 * torch.sin(steps * math.pi)
    return _log_curve(n, sigma_min, sigma_max, warped, device)


def get_sigmas_ultra_anchor(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    warped = steps + 0.28 * torch.sin(steps * math.pi)
    warped = torch.cummax(warped, dim=0).values
    warped = warped / warped[-1].clamp_min(1e-12)
    return _log_curve(n, sigma_min, sigma_max, warped, device)


def get_sigmas_double_anchor(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    style_warp = 0.35 * torch.sin(steps * math.pi)
    eye_anchor = 0.15 * torch.exp(-180.0 * (steps - 0.82).square())
    late_warp = 0.10 * steps.pow(4)
    warped = steps + style_warp + eye_anchor + late_warp
    warped = torch.cummax(warped, dim=0).values
    warped = warped / warped[-1].clamp_min(1e-12)
    return _log_curve(n, sigma_min, sigma_max, warped, device)


def get_sigmas_pixel_staircase(n, sigma_min, sigma_max, device="cpu", hold_steps=3):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    level_count = max(2, math.ceil(n / hold_steps))
    level = torch.floor(steps * (level_count - 1)) / (level_count - 1)
    return _log_curve(n, sigma_min, sigma_max, level, device)


def get_sigmas_pixel_staircase_v2(n, sigma_min, sigma_max, device="cpu", hold_steps=3, decay=0.985):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    indices = torch.arange(n, device=device)
    group = torch.div(indices, hold_steps, rounding_mode="floor")
    within_group = indices.remainder(hold_steps)
    level = group + within_group * (1.0 - decay) / hold_steps
    level = level / level[-1].clamp_min(1e-12)
    return _log_curve(n, sigma_min, sigma_max, level, device)


def get_sigmas_universal_bridge(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    warped = steps + 0.28 * torch.sin(steps * math.pi)
    warped = warped.pow(1.15)
    return _log_curve(n, sigma_min, sigma_max, warped, device)


def get_sigmas_ays_anchor(n, sigma_min, sigma_max, device="cpu"):
    steps, _, _ = _base_sigmas(n, sigma_min, sigma_max, device)
    reference = torch.tensor(
        [14.615, 6.315, 3.771, 2.181, 1.342, 0.862, 0.555, 0.380, 0.234, 0.113, 0.029],
        device=device,
        dtype=torch.float32,
    )
    positions = steps * (len(reference) - 1)
    low = positions.floor().long().clamp(0, len(reference) - 2)
    high = low + 1
    alpha = positions - low
    reference_log = reference.log()
    log_shape = torch.lerp(reference_log[low], reference_log[high], alpha)
    # Use the reference curve's shape with the active model's sigma bounds.
    normalized = (log_shape - reference_log[0]) / (reference_log[-1] - reference_log[0])
    warped = steps + 0.15 * torch.sin(steps * math.pi)
    warped = torch.cummax(warped, dim=0).values
    warped = warped / warped[-1].clamp_min(1e-12)
    normalized = torch.lerp(steps, normalized, 0.65)
    normalized = torch.lerp(normalized, warped, 0.15)
    return _log_curve(n, sigma_min, sigma_max, normalized, device)


def get_sigmas_agga_smart(n, sigma_min, sigma_max, device="cpu"):
    if n <= 8:
        return get_sigmas_agga_dmd(n, sigma_min, sigma_max, device)
    if n < 20:
        return get_sigmas_ays_anchor(n, sigma_min, sigma_max, device)
    if n < 50:
        return get_sigmas_dynamic_rho(n, sigma_min, sigma_max, device)
    return get_sigmas_double_anchor(n, sigma_min, sigma_max, device)


SCHEDULER_FUNCTIONS = {
    "agga_dmd_p": get_sigmas_agga_dmd,
    "agga_log": get_sigmas_log_linear,
    "agga_dyn_rho": get_sigmas_dynamic_rho,
    "agga_pseudo": get_sigmas_pseudo_native,
    "agga_smart": get_sigmas_agga_smart,
    "agga_ays_anchor": get_sigmas_ays_anchor,
    "agga_style_anchor": get_sigmas_style_anchor,
    "agga_style_ultra": get_sigmas_ultra_anchor,
    "agga_double_anchor": get_sigmas_double_anchor,
    "agga_lub": get_sigmas_universal_bridge,
    "agga_pixel": get_sigmas_pixel_staircase,
    "agga_pixel_v2": get_sigmas_pixel_staircase_v2,
}
