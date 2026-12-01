"""text-to-image via diffusers.

Accepts three model shapes:
  * a diffusers-layout model directory (`from_pretrained`),
  * a single-file checkpoint (`from_single_file`, arch via the `arch` param —
    sdxl / sd / flux),
  * a single-file **diffusion GGUF** (the quantized DiT transformer only),
    routed here by the Rust resolver with `gguf=True` + `companion_arch`. The
    only image arch supported today is `qwen_image`: its companion VAE +
    Qwen2.5-VL text encoder + tokenizer + scheduler live next to the GGUF at
    `<models>/companions/qwen_image/` and are assembled into a QwenImagePipeline
    with model-CPU-offload so the ~16.8 GB Q6_K transformer and the ~16.6 GB
    text encoder never co-reside on the GPU (fits 24 GB).

Starting from an image (`init_image`) the same pipeline does two more things:
  * **image-to-image** on a regular text-to-image model (SD / SDXL / Flux /
    Qwen-Image): the loaded pipeline is re-wrapped as its img2img sibling
    (sharing the weights already in memory) and `strength` decides how far the
    result may drift from the input;
  * **instruction editing** on an edit model (FLUX.1 Kontext, Qwen-Image-Edit):
    the model reads the image and the prompt says what to change. Edit models
    have no `strength`; Qwen-Image-Edit requires an image, Kontext without one
    behaves like a text-to-image model.

One model stays cached between jobs; submitting with a different model swaps it
out (VRAM is freed first).

Params:
    model            local path — diffusers dir, .safetensors, or .gguf (required)
    prompt           text prompt (required)
    negative_prompt  optional
    arch             "sdxl" | "sd" | "flux" | "flux_kontext" — single-file loader
                     pick (default sdxl); ignored for diffusers dirs, whose
                     model_index.json names the pipeline
    gguf             bool — single-file diffusion GGUF (with companion_arch)
    companion_arch   "qwen_image" | "qwen_image_edit" when gguf — selects the
                     companion pack + pipeline
    init_image       optional local image path to start from (img2img / edit)
    strength         0.05..1.0, how much img2img may change the input (default
                     0.6); ignored by edit models
    width / height   multiples of 8 (default 1024x1024; with an init_image they
                     default to the image's aspect ratio at the model's native size)
    steps            inference steps (default 30)
    guidance         CFG scale (default 5.0; maps to true_cfg_scale for Qwen)
    num_images       1..8 (default 1)
    seed             optional int; randomized + reported in meta when absent
    offload          bool — enable model CPU offload for low-VRAM (default false;
                     always on for the Qwen GGUF paths)
"""

from __future__ import annotations

import json
from pathlib import Path

from . import _runtime

DEFAULTS = {"width": 1024, "height": 1024, "steps": 30, "guidance": 5.0, "strength": 0.6}

# Single-file diffusion GGUF archs supported by this (image) pipeline. Video
# archs (ltxv / wan) route to text_to_video instead.
_QWEN_GGUF_ARCH = "qwen_image"
_QWEN_EDIT_GGUF_ARCH = "qwen_image_edit"
_GGUF_ARCHS = (_QWEN_GGUF_ARCH, _QWEN_EDIT_GGUF_ARCH)

# Single-file checkpoint archs (`from_single_file`).
_SINGLE_FILE_ARCHS = ("sdxl", "sd", "flux", "flux_kontext")

# Text-to-image pipeline class → its img2img sibling. `from_pipe` builds the
# sibling around the components already in memory, so no weights reload.
_IMG2IMG = {
    "StableDiffusionPipeline": "StableDiffusionImg2ImgPipeline",
    "StableDiffusionXLPipeline": "StableDiffusionXLImg2ImgPipeline",
    "FluxPipeline": "FluxImg2ImgPipeline",
    "QwenImagePipeline": "QwenImageImg2ImgPipeline",
}

# Instruction-edit pipelines: they take the image directly, without strength.
_EDIT_PIPELINES = ("FluxKontextPipeline", "QwenImageEditPipeline", "QwenImageEditPlusPipeline")
# Edit pipelines that cannot run without an input image.
_EDIT_NEEDS_IMAGE = ("QwenImageEditPipeline", "QwenImageEditPlusPipeline")

# Pixel area an init image is scaled to when no size is given: the native
# training resolution class of each family.
_NATIVE_AREA = {"sd": 512 * 512}
_DEFAULT_AREA = 1024 * 1024

_IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

# {"key": load key, "pipe": base pipeline, "derived": {class name: pipeline},
#  "offload": bool, "hooked": the pipeline whose offload hooks are installed}
_cache: dict = {}


def _reject_gguf_diffusion(companion_arch) -> None:
    """Honest guard for an unsupported single-file diffusion GGUF reaching the
    image pipeline. `qwen_image` / `qwen_image_edit` are handled by
    `_load_qwen_gguf`; anything else routed here lacks a loader + companion
    pack."""
    raise RuntimeError(
        f"This single-file diffusion GGUF (companion_arch={companion_arch!r}) "
        "isn't supported by the image pipeline yet — it needs a companion pack "
        "and a loader that don't exist."
    )


def _companion_dir(model: str, companion_arch: str) -> Path:
    """Where the companion pack lives for a single-file diffusion GGUF.

    The GGUF holds only the quantized DiT transformer; the VAE / text encoder /
    tokenizer / scheduler ship as a separate diffusers-layout folder installed
    next to the model weights at `<models>/companions/<arch>/`.
    """
    return Path(model).parent / "companions" / str(companion_arch)


def _strip_redundant_text_config(cfg):
    """Drop a nested `text_config` block from a Qwen2.5-VL config.

    The Qwen-Image text encoder ships a config.json re-saved by transformers
    4.53, which carries the newer Qwen2.5-VL `text_config` sub-block. The pinned
    transformers 4.51.3 doesn't model that field, so it survives as a raw dict
    and later crashes `GenerationConfig.from_model_config`
    ("'dict' object has no attribute 'to_dict'") during model __init__. The
    weights are in the 4.51 layout (`model.layers.*` / `lm_head`), so the
    top-level config already describes the model correctly — removing the
    redundant block lets 4.51.3 build the model unchanged. Returns `cfg`.
    """
    if hasattr(cfg, "text_config"):
        delattr(cfg, "text_config")
    return cfg


def parse_params(params: dict) -> dict:
    model = params.get("model")
    if not model:
        raise ValueError("text_to_image requires 'model' (local path)")
    prompt = params.get("prompt")
    if not prompt:
        raise ValueError("text_to_image requires 'prompt'")
    # ComfyUI-style single-file diffusion GGUF (the DiT transformer only — no
    # VAE, no text encoder). Routed here by the Rust resolver with `gguf` +
    # `companion_arch`; the companion pack supplies the missing components.
    gguf, arch, companion_arch = _parse_arch(params)
    init_image = params.get("init_image") or None
    if init_image is not None:
        init_image = str(init_image)
        if Path(init_image).suffix.lower() not in _IMAGE_EXTS:
            raise ValueError(
                f"the starting image must be one of {', '.join(_IMAGE_EXTS)}: {init_image}"
            )
    if companion_arch == _QWEN_EDIT_GGUF_ARCH and init_image is None:
        raise ValueError("Qwen-Image-Edit needs a starting image to edit")
    # With a starting image and no explicit size, the size follows the image's
    # aspect ratio (resolved in `run`, once the image is open).
    size_default = None if init_image else DEFAULTS["width"]
    p = {
        "model": str(model),
        "prompt": str(prompt),
        "negative_prompt": params.get("negative_prompt") or None,
        "arch": arch,
        "gguf": gguf,
        "companion_arch": companion_arch,
        "init_image": init_image,
        "strength": _runtime.opt(params, "strength", DEFAULTS["strength"], float),
        "width": _runtime.opt(params, "width", size_default, int),
        "height": _runtime.opt(params, "height", size_default, int),
        "steps": _runtime.opt(params, "steps", DEFAULTS["steps"], int),
        "guidance": _runtime.opt(params, "guidance", DEFAULTS["guidance"], float),
        "num_images": max(1, min(_runtime.opt(params, "num_images", 1, int), 8)),
        "seed": params.get("seed"),
        "offload": bool(params.get("offload", False)),
    }
    for dim in ("width", "height"):
        v = p[dim]
        if v is not None and (v < 64 or v % 8):
            raise ValueError("width and height must be multiples of 8, >= 64")
    if (p["width"] is None) != (p["height"] is None):
        raise ValueError("give both width and height, or neither")
    if p["steps"] < 1 or p["steps"] > 150:
        raise ValueError("steps must be 1..150")
    if not 0.0 < p["strength"] <= 1.0:
        raise ValueError("strength must be greater than 0 and at most 1")
    return p


def _parse_arch(params: dict) -> tuple[bool, str, str | None]:
    """(gguf, arch, companion_arch) from the job params, shared by `run` and
    `preload`. `arch` doubles as the cache-key slot on the GGUF path."""
    if params.get("gguf"):
        companion_arch = str(params.get("companion_arch") or "").lower()
        if companion_arch not in _GGUF_ARCHS:
            _reject_gguf_diffusion(params.get("companion_arch"))
        return True, companion_arch, companion_arch
    arch = str(params.get("arch") or "sdxl").lower()
    if arch not in _SINGLE_FILE_ARCHS:
        raise ValueError(f"unknown arch: {arch} (expected {' | '.join(_SINGLE_FILE_ARCHS)})")
    return False, arch, None


def _fit_size(src_w: int, src_h: int, area: int) -> tuple[int, int]:
    """Width/height with the source's aspect ratio and roughly `area` pixels,
    rounded to multiples of 16 (what every supported VAE + patchifier needs)."""
    aspect = src_w / max(src_h, 1)
    w = (area * aspect) ** 0.5
    h = w / aspect
    return max(64, int(round(w / 16)) * 16), max(64, int(round(h / 16)) * 16)


def _companion_pipeline_class(comp: Path, default: str) -> str:
    """The pipeline class a companion pack declares in its model_index.json
    (so a Qwen-Image-Edit-2509/2511 pack selects the Plus pipeline and the
    original Edit pack the plain one), or `default` when it says nothing."""
    try:
        name = json.loads((comp / "model_index.json").read_text(encoding="utf-8")).get(
            "_class_name"
        )
    except (OSError, ValueError):
        return default
    return name if isinstance(name, str) and name else default


def _load_qwen_gguf(model: str, companion_arch: str):
    """Assemble a Qwen-Image pipeline from a single-file GGUF transformer + the
    companion pack: QwenImagePipeline for `qwen_image`, the edit pipeline the
    pack declares (default QwenImageEditPlusPipeline) for `qwen_image_edit`.
    GGUF weights stay quantized (uint8) in VRAM and dequantize on-the-fly per
    forward; model-CPU-offload keeps the transformer and the Qwen2.5-VL text
    encoder from co-residing on the GPU."""
    import diffusers
    import torch
    from diffusers import (
        AutoencoderKLQwenImage,
        FlowMatchEulerDiscreteScheduler,
        GGUFQuantizationConfig,
        QwenImageTransformer2DModel,
    )
    from transformers import Qwen2Tokenizer

    gguf_path = Path(model)
    if not gguf_path.exists():
        raise FileNotFoundError(f"model path does not exist: {model}")
    comp = _companion_dir(model, companion_arch)
    edit = companion_arch == _QWEN_EDIT_GGUF_ARCH
    label = "Qwen-Image-Edit" if edit else "Qwen-Image"
    if not comp.is_dir():
        raise FileNotFoundError(
            f"{label} companion pack not found at {comp}. The single-file GGUF "
            "holds only the quantized transformer; the VAE + Qwen2.5-VL text "
            "encoder + tokenizer + scheduler"
            + (" + processor" if edit else "")
            + " must be installed alongside it before generating."
        )
    default_cls = "QwenImageEditPlusPipeline" if edit else "QwenImagePipeline"
    cls_name = _companion_pipeline_class(comp, default_cls)
    allowed = _EDIT_NEEDS_IMAGE if edit else ("QwenImagePipeline",)
    if cls_name not in allowed:
        raise RuntimeError(
            f"The companion pack at {comp} is for {cls_name}, not a {label} pipeline"
        )
    pipe_cls = getattr(diffusers, cls_name)

    dtype = torch.bfloat16
    transformer = QwenImageTransformer2DModel.from_single_file(
        str(gguf_path),
        quantization_config=GGUFQuantizationConfig(compute_dtype=dtype),
        config=str(comp),
        subfolder="transformer",
        torch_dtype=dtype,
        local_files_only=True,
    )
    text_encoder = _qwen_text_encoder(str(comp), dtype)
    tokenizer = Qwen2Tokenizer.from_pretrained(
        str(comp), subfolder="tokenizer", local_files_only=True
    )
    vae = AutoencoderKLQwenImage.from_pretrained(
        str(comp), subfolder="vae", torch_dtype=dtype, local_files_only=True
    )
    scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
        str(comp), subfolder="scheduler", local_files_only=True
    )
    components = dict(
        scheduler=scheduler,
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        transformer=transformer,
    )
    if edit:
        # The edit pipelines feed the input image through Qwen2.5-VL, which
        # needs the vision processor the base text-to-image pack doesn't ship.
        from transformers import Qwen2VLProcessor

        components["processor"] = Qwen2VLProcessor.from_pretrained(
            str(comp), subfolder="processor", local_files_only=True
        )
    pipe = pipe_cls(**components)
    if _runtime.cuda_available():
        # Required, not optional: encoder (~16.6 GB) + transformer (~16.8 GB)
        # exceed 24 GB if co-resident. Offload runs them one-at-a-time.
        pipe.enable_model_cpu_offload()
    return pipe


def _single_checkpoint(path: Path) -> Path:
    """A downloaded single-checkpoint repo arrives as its folder (no
    `model_index.json`, one root `.safetensors`); load that file. Diffusers
    folders and plain files come back unchanged."""
    if not path.is_dir() or (path / "model_index.json").exists():
        return path
    roots = sorted(path.glob("*.safetensors"))
    return roots[0] if len(roots) == 1 else path


# img2img pipelines that keep `steps - int(steps - steps * strength)` steps
# (effectively rounding up); the SD family keeps `int(steps * strength)`.
_IMG2IMG_ROUNDS_UP = ("FluxImg2ImgPipeline", "QwenImageImg2ImgPipeline")


def _img2img_steps(pipe_cls: str, steps: int, strength: float) -> int:
    """How many denoising steps the pinned diffusers img2img pipeline runs."""
    if pipe_cls in _IMG2IMG_ROUNDS_UP:
        return steps - int(max(steps - steps * strength, 0))
    return min(int(steps * strength), steps)


def _min_img2img_strength(pipe_cls: str, steps: int, strength: float) -> float:
    """`strength` raised just enough that the pipeline runs one step; below
    that it refuses the job (e.g. SDXL at 12 steps and 0.05)."""
    if _img2img_steps(pipe_cls, steps, strength) >= 1:
        return strength
    return min(1.0, 1.0 / steps + 1e-6)


def _qwen_text_encoder(root: str, dtype):
    """The Qwen2.5-VL text encoder under `root/text_encoder`, with the 4.53
    `text_config` block stripped so transformers 4.51.3 can build it (see
    _strip_redundant_text_config)."""
    from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration

    cfg = _strip_redundant_text_config(
        Qwen2_5_VLConfig.from_pretrained(root, subfolder="text_encoder", local_files_only=True)
    )
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        root, subfolder="text_encoder", config=cfg, torch_dtype=dtype, local_files_only=True
    )


def _diffusers_dir_class(path: Path) -> str | None:
    """The pipeline class a diffusers-layout folder declares."""
    try:
        name = json.loads((path / "model_index.json").read_text(encoding="utf-8")).get(
            "_class_name"
        )
    except (OSError, ValueError):
        return None
    return name if isinstance(name, str) else None


def _load(model: str, arch: str, offload: bool, gguf: bool = False, companion_arch=None):
    import torch

    key = (model, arch, offload, gguf, companion_arch)
    if _cache.get("key") == key:
        return _cache["pipe"]
    unload()

    if gguf:
        pipe = _load_qwen_gguf(model, companion_arch)
        _remember(key, pipe, offload=_runtime.cuda_available())
        return pipe

    path = _single_checkpoint(Path(model))
    if not path.exists():
        raise FileNotFoundError(f"model path does not exist: {model}")
    dtype = torch.float16 if _runtime.cuda_available() else torch.float32

    if path.is_dir():
        kwargs: dict = dict(torch_dtype=dtype, local_files_only=True)
        if _runtime.has_fp16_variant(path):
            kwargs["variant"] = "fp16"
        dir_class = _diffusers_dir_class(path) or ""
        if dir_class.startswith("QwenImage"):
            kwargs["torch_dtype"] = torch.bfloat16 if _runtime.cuda_available() else dtype
            kwargs["text_encoder"] = _qwen_text_encoder(str(path), kwargs["torch_dtype"])
        if dir_class in _EDIT_PIPELINES:
            kwargs["torch_dtype"] = torch.bfloat16 if _runtime.cuda_available() else dtype
        # Load the class the folder's model_index.json names. Not
        # AutoPipelineForText2Image: in diffusers 0.38 importing it imports
        # every pipeline it maps, and NucleusMoE-Image needs a transformers
        # newer than the 4.51.3 VibeVoice pins, so the import fails for all
        # models.
        from diffusers import DiffusionPipeline

        pipe = DiffusionPipeline.from_pretrained(str(path), **kwargs)
    else:
        if arch == "sdxl":
            from diffusers import StableDiffusionXLPipeline as Cls
        elif arch == "sd":
            from diffusers import StableDiffusionPipeline as Cls
        elif arch == "flux_kontext":
            from diffusers import FluxKontextPipeline as Cls
        else:  # flux
            from diffusers import FluxPipeline as Cls
        pipe = Cls.from_single_file(str(path), torch_dtype=dtype)

    use_offload = offload and _runtime.cuda_available()
    if use_offload:
        pipe.enable_model_cpu_offload()
    elif _runtime.cuda_available():
        pipe.to("cuda")

    _remember(key, pipe, offload=use_offload)
    return pipe


def _remember(key, pipe, offload: bool) -> None:
    _cache["key"] = key
    _cache["pipe"] = pipe
    _cache["derived"] = {}
    _cache["offload"] = offload
    _cache["hooked"] = pipe if offload else None


def _pipeline_for(pipe, has_image: bool):
    """The pipeline to run and its mode ("txt2img" | "img2img" | "edit").

    Edit pipelines run as loaded. A text-to-image pipeline given a starting
    image is re-wrapped as its img2img sibling with `from_pipe`, which shares
    the components already in memory (no reload); the wrapper is cached with
    the model. Model-CPU-offload hooks live on the shared modules but are
    sequenced by the pipeline that installed them, so the pipeline about to
    run re-installs them whenever it isn't the one that did.
    """
    name = type(pipe).__name__
    if name in _EDIT_PIPELINES:
        if name in _EDIT_NEEDS_IMAGE and not has_image:
            raise ValueError("This edit model needs a starting image to edit")
        # Kontext without an image is plain text-to-image.
        chosen, mode = pipe, ("edit" if has_image else "txt2img")
    elif name in _IMG2IMG.values():
        # A folder that declares the img2img class itself (SDXL Refiner).
        if not has_image:
            raise ValueError("This model needs a starting image to edit")
        chosen, mode = pipe, "img2img"
    elif not has_image:
        chosen, mode = pipe, "txt2img"
    else:
        target = _IMG2IMG.get(name)
        if target is None:
            raise ValueError(f"{name} can't start from an image")
        derived = _cache.setdefault("derived", {})
        if target not in derived:
            import diffusers

            # torch_dtype=None: from_pipe defaults to float32 and casts the
            # shared modules in place, which doubles an fp16 model's memory
            # and leaves the base pipeline in fp32 too.
            derived[target] = getattr(diffusers, target).from_pipe(pipe, torch_dtype=None)
        chosen, mode = derived[target], "img2img"
    if _cache.get("offload") and _cache.get("hooked") is not chosen:
        chosen.enable_model_cpu_offload()
        _cache["hooked"] = chosen
    return chosen, mode


def _call_kwargs(pipe, kwargs: dict) -> dict:
    """Drop the arguments this pipeline's __call__ doesn't take (SD/SDXL
    img2img have no width/height; only Qwen has true_cfg_scale, ...)."""
    import inspect

    params = inspect.signature(pipe.__call__).parameters
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in params}


def _open_image(path: str):
    from PIL import Image, ImageOps

    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"starting image not found: {path}")
    with Image.open(src) as im:
        # Honour camera rotation, flatten alpha onto white, force RGB.
        im = ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.split()[-1])
            return bg
        return im.convert("RGB")


def preload(params: dict, ctx) -> dict:
    """Load the model into memory without generating (W1 explicit preload)."""
    model = params.get("model")
    if not model:
        raise ValueError("preload requires 'model' (local path)")
    gguf, arch, companion_arch = _parse_arch(params)
    ctx.progress(pct=5.0, stage="loading model")
    if gguf:
        _load(str(model), arch, True, gguf=True, companion_arch=companion_arch)
    else:
        _load(str(model), arch, bool(params.get("offload", False)))
    ctx.progress(pct=100.0, stage="loaded")
    return {"vram_mb": _runtime.vram_used_mb(), "model": str(model)}


def run(params: dict, ctx) -> tuple[list[str], dict]:
    p = parse_params(params)

    init = _open_image(p["init_image"]) if p["init_image"] else None

    ctx.progress(pct=0.0, stage="loading model")
    base = _load(p["model"], p["arch"], p["offload"], p["gguf"], p["companion_arch"])
    pipe, mode = _pipeline_for(base, init is not None)
    vram_mb = _runtime.vram_used_mb()
    ctx.check_cancelled()

    width, height = p["width"], p["height"]
    if width is None:
        area = _NATIVE_AREA.get(p["arch"], _DEFAULT_AREA)
        width, height = _fit_size(init.width, init.height, area)
    if mode == "img2img":
        # img2img denoises the input's own latents, so it has to be the output
        # size already.
        from PIL import Image

        init = init.resize((width, height), Image.LANCZOS)

    seed = _runtime.resolve_seed(p["seed"])
    total = p["steps"]
    if mode == "img2img":
        # img2img runs only the tail of the schedule; raise strength if the
        # pipeline would otherwise run zero steps and refuse the job.
        cls = type(pipe).__name__
        p["strength"] = _min_img2img_strength(cls, p["steps"], p["strength"])
        total = max(1, _img2img_steps(cls, p["steps"], p["strength"]))

    def on_step(pipeline, step, timestep, callback_kwargs):
        ctx.check_cancelled()
        ctx.progress(
            pct=min(step + 1, total) / total * 95.0,
            stage="denoising",
            step=min(step + 1, total),
            total_steps=total,
        )
        return callback_kwargs

    kwargs = dict(
        prompt=p["prompt"],
        negative_prompt=p["negative_prompt"],
        width=width,
        height=height,
        num_inference_steps=p["steps"],
        guidance_scale=p["guidance"],
        num_images_per_prompt=p["num_images"],
        generator=_runtime.make_generator(seed),
        callback_on_step_end=on_step,
    )
    if type(pipe).__name__.startswith("QwenImage"):
        # Qwen-Image drives CFG via true_cfg_scale (+ a negative prompt);
        # guidance_scale is inert on the current checkpoints.
        kwargs["negative_prompt"] = p["negative_prompt"] or " "
        kwargs["true_cfg_scale"] = p["guidance"]
        kwargs.pop("guidance_scale")
    if init is not None:
        kwargs["image"] = init
    if mode == "img2img":
        kwargs["strength"] = p["strength"]
    result = pipe(**_call_kwargs(pipe, kwargs))

    ctx.progress(pct=97.0, stage="saving")
    outputs = []
    for i, image in enumerate(result.images):
        out = ctx.output_dir / f"image-{ctx.job_id}-{i:02d}.png"
        image.save(out)
        outputs.append(str(out))

    first = result.images[0] if result.images else None
    meta = {
        "seed": seed,
        "width": first.width if first is not None else width,
        "height": first.height if first is not None else height,
        "steps": p["steps"],
        "guidance": p["guidance"],
        "mode": mode,
        "vram_mb": vram_mb,
    }
    if mode == "img2img":
        meta["strength"] = p["strength"]
    return outputs, meta


def unload() -> None:
    for k in ("pipe", "key", "derived", "offload", "hooked"):
        _cache.pop(k, None)
    import gc

    gc.collect()
    _runtime.free_cuda_cache()
