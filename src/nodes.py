from comfy_api.latest import io

import comfy.samplers

from .sampling import BRIDGE_POWERS, DNA_LIBRARY, sample_agga_smart_combo, sample_agga_universal_bridge


class AGGAFusionSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="AGGAFusionSampler",
            display_name="AGGA Fusion Sampler",
            category="sampling/custom_sampling/samplers",
            inputs=[
                io.DynamicCombo.Input(
                    "mode",
                    options=[
                        io.DynamicCombo.Option("Auto", []),
                        io.DynamicCombo.Option(
                            "Fusion",
                            [
                                io.Combo.Input(
                                    "engine_1",
                                    options=["Euler", "DPM++ 2M", "Native", "Flash"],
                                    default="Euler",
                                ),
                                io.Combo.Input(
                                    "engine_2",
                                    options=["Euler", "DPM++ 2M", "Native", "Flash"],
                                    default="DPM++ 2M",
                                ),
                                io.Float.Input("split_percent", default=50.0, min=0.0, max=100.0, step=1.0),
                            ],
                        ),
                    ],
                    tooltip="Auto selects an engine by step count and first-step latent energy. Fusion changes engines at the selected step percentage.",
                ),
            ],
            outputs=[io.Sampler.Output()],
        )

    @classmethod
    def execute(cls, mode: dict) -> io.NodeOutput:
        selected_mode = mode.get("mode", "Auto")
        options = {"mode": "auto"}
        if selected_mode == "Fusion":
            engine_names = {
                "Euler": "euler",
                "DPM++ 2M": "dpmpp_2m",
                "Native": "native",
                "Flash": "flash",
            }
            options = {
                "mode": "fusion",
                "engine_1": engine_names[mode["engine_1"]],
                "engine_2": engine_names[mode["engine_2"]],
                "split_percent": mode["split_percent"],
            }
        return io.NodeOutput(comfy.samplers.KSAMPLER(sample_agga_smart_combo, extra_options=options))


class AGGAUniversalBridgeSampler(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        dna_options = ["AUTO", *DNA_LIBRARY]
        return io.Schema(
            node_id="AGGAUniversalBridgeSampler",
            display_name="AGGA Universal Bridge Sampler",
            category="sampling/custom_sampling/samplers",
            inputs=[
                io.Combo.Input("source_model", options=dna_options, default="AUTO"),
                io.Combo.Input("target_model", options=dna_options, default="PONY"),
                io.Combo.Input("power", options=list(BRIDGE_POWERS), default="standard"),
            ],
            outputs=[io.Sampler.Output()],
        )

    @classmethod
    def execute(cls, source_model: str, target_model: str, power: str) -> io.NodeOutput:
        sampler = comfy.samplers.KSAMPLER(
            sample_agga_universal_bridge,
            extra_options={"source": source_model, "target": target_model, "power": power},
        )
        return io.NodeOutput(sampler)


NODES = [AGGAFusionSampler, AGGAUniversalBridgeSampler]
