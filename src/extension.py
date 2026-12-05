from comfy_api.latest import ComfyExtension, io

import comfy.samplers
from comfy.k_diffusion import sampling as k_diffusion_sampling
from comfy.samplers import SchedulerHandler

from .nodes import NODES
from .sampling import SAMPLER_FUNCTIONS
from .schedulers import SCHEDULER_FUNCTIONS


class AGGAExtension(ComfyExtension):
    async def on_load(self) -> None:
        # ComfyUI resolves KSampler entries by looking up sample_<name> in k-diffusion.
        for name, sampler_function in SAMPLER_FUNCTIONS.items():
            attribute = f"sample_{name}"
            if not hasattr(k_diffusion_sampling, attribute):
                setattr(k_diffusion_sampling, attribute, sampler_function)
            # SAMPLER_NAMES is a separate list that also includes ComfyUI's native solvers.
            for sampler_names in (comfy.samplers.KSAMPLER_NAMES, comfy.samplers.SAMPLER_NAMES):
                if name not in sampler_names:
                    sampler_names.append(name)

        for name, scheduler_function in SCHEDULER_FUNCTIONS.items():
            if name not in comfy.samplers.SCHEDULER_HANDLERS:
                # These schedules consume scalar sigma bounds from the model's sampling settings.
                comfy.samplers.SCHEDULER_HANDLERS[name] = SchedulerHandler(scheduler_function, use_ms=False)
            if name not in comfy.samplers.SCHEDULER_NAMES:
                comfy.samplers.SCHEDULER_NAMES.append(name)

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return NODES


async def comfy_entrypoint() -> ComfyExtension:
    return AGGAExtension()
