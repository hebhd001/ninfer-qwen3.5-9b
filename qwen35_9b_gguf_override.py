"""Override recipe: read Qwen3.5-9B text + MTP + vision tensors from GGUF files.

Used together with the official ``qwen3_6_27b`` recipe (which chooses the output
formats); this override only swaps the *source* of every parameter from the
Safetensors checkpoint to the GGUF exports in E:/AI/llama.cpp/models/Qwen3.5-9B:

  --source quantized=Qwen3.5-9B-UD-Q4_K_XL.gguf   (text layers + fused MTP blk.32)
  --source vision_quantized=mmproj-F16.gguf       (vision tower + merger)
"""

from tools.convert.sources.gguf_source import (
    HFAliasSource,
    qwen35_linear_attention_name_map,
    qwen35_mtp_name_map,
    qwen35_vision_name_map,
    standard_dense_name_map,
)

TEXT_PREFIX = "model.language_model."


def configure(model, recipe, sources):
    config = model.config
    layers = config["num_hidden_layers"]

    # ---- text: standard dense roles + Qwen3.5 GDN (linear attention) layers ----
    names, transforms, shapes = standard_dense_name_map(
        layers,
        tie_word_embeddings=config["tie_word_embeddings"],
        text_prefix=TEXT_PREFIX,
    )
    for i, kind in enumerate(config["layer_types"]):
        if kind != "linear_attention":
            continue
        n, t, s = qwen35_linear_attention_name_map(
            i,
            num_k_heads=config["linear_num_key_heads"],
            num_v_heads=config["linear_num_value_heads"],
            head_k_dim=config["linear_key_head_dim"],
            head_v_dim=config["linear_value_head_dim"],
            text_prefix=TEXT_PREFIX,
        )
        names.update(n)
        transforms.update(t)
        shapes.update(s)

    gguf = sources["quantized"]

    # ---- MTP head: fused into the main GGUF as block `layers` (blk.32) ----
    if "mtp" in model.components:
        mn, mt, ms = qwen35_mtp_name_map(layers, hf_prefix="mtp.")
        names.update(mn)
        transforms.update(mt)
        shapes.update(ms)

    text = HFAliasSource(gguf, names, transforms=transforms, shapes=shapes)

    # ---- vision tower + merger from mmproj ----
    vision = None
    if "vision" in model.components:
        vc = model.components["vision"]["config"]
        vn, vt, vs, vcomp = qwen35_vision_name_map(
            vc["depth"],
            hidden_size=vc["hidden_size"],
            patch_size=vc["patch_size"],
            temporal_patch_size=vc["temporal_patch_size"],
            hf_prefix="model.visual.",
        )
        vision = HFAliasSource(
            sources["vision_quantized"], vn, transforms=vt, shapes=vs, composites=vcomp
        )

    for name, parameter in model.parameters.items():
        if parameter.source_factory is None:
            continue
        component = name.split("/", 1)[0]
        if component == "vision":
            if vision is None:
                raise ValueError(f"{name}: vision component not selected")
            recipe.assign(name, source=model.source(name, vision))
        elif component in ("text", "mtp"):
            recipe.assign(name, source=model.source(name, text))
        else:
            raise ValueError(f"{name}: unsupported component {component}")
