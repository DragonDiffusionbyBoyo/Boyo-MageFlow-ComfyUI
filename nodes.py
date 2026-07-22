"""
ComfyUI wrapper for Microsoft Mage-Flow (microsoft/Mage, mage_flow submodule).

Confirmed against the public README/HF card as of 2026-07-22:

    from mage_flow import MageFlowPipeline
    pipe = MageFlowPipeline.from_pretrained("microsoft/Mage-Flow", device="cuda")
    img = pipe.generate([prompt], steps=20, cfg=5.0, heights=[1024], widths=[1024])[0]

    pipe = MageFlowPipeline.from_pretrained("microsoft/Mage-Flow-Edit", device="cuda")
    img = pipe.edit([prompt], [ref_image], steps=30, cfg=5.0, max_size=1024)[0]

UNCONFIRMED / assumed, because the public snippets don't show them:
  - No `seed`/`generator` kwarg is documented on generate()/edit(). We fall back to
    torch.manual_seed() around the call, which will only be reliably reproducible
    if MageFlowPipeline seeds its internal RNG from the global torch RNG (typical
    for diffusers-style pipelines, but NOT verified against this specific repo).
    If mage_flow exposes a `generator=` kwarg once you've actually inspected the
    installed package, swap it in — it'll be more correct than the global seed.
  - No explicit negative_prompt kwarg is shown; cfg is presumably classifier-free
    guidance against an unconditional/empty prompt baked into the pipeline.
  - Batch behaviour: generate() takes lists of prompts/heights/widths and packs
    them into one forward pass per step. We use this for batch_size > 1 by
    repeating the prompt, rather than looping calls (matches the "packed" design
    the repo advertises).

Because the model shipped today (2026-07-22) and the mage_flow package isn't on
PyPI (installed via `uv venv` + editable install from the cloned repo per the
README), this file couldn't be tested against a live install. Treat it as a
scaffold — check tracebacks against your actual installed mage_flow signature
and adjust the two call sites marked CALL SITE below if anything's changed.
"""

import os
import torch
import numpy as np
from PIL import Image

import folder_paths

# ---------------------------------------------------------------------------
# Pipeline cache — keyed by (repo_id, device, dtype) so switching nodes in a
# workflow doesn't reload multi-GB weights every queue.
# ---------------------------------------------------------------------------
_PIPE_CACHE = {}

REPO_IDS = {
    "Mage-Flow (Base, t2i)": "microsoft/Mage-Flow-Base",
    "Mage-Flow (RL-aligned, t2i)": "microsoft/Mage-Flow",
    "Mage-Flow (Turbo 4-step, t2i)": "microsoft/Mage-Flow-Turbo",
    "Mage-Flow-Edit (Base)": "microsoft/Mage-Flow-Edit-Base",
    "Mage-Flow-Edit (RL-aligned)": "microsoft/Mage-Flow-Edit",
    "Mage-Flow-Edit (Turbo 4-step)": "microsoft/Mage-Flow-Edit-Turbo",
}

DTYPE_MAP = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}


def _get_pipe(model_choice, device, dtype_str, models_dir_override=""):
    repo_id = REPO_IDS[model_choice]
    key = (repo_id, device, dtype_str, models_dir_override)
    if key in _PIPE_CACHE:
        return _PIPE_CACHE[key]

    try:
        from mage_flow import MageFlowPipeline
    except ImportError as e:
        raise ImportError(
            "Couldn't import mage_flow. Install it into ComfyUI's venv per the "
            "microsoft/Mage repo instructions (mage_flow/README.md): "
            "`cd Mage/mage_flow && pip install -e .` (plus flash-attn built "
            "separately against your torch/CUDA)."
        ) from e

    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError(
            "huggingface_hub is required to fetch Mage-Flow weights, and "
            "should already be a dependency of mage_flow/diffusers."
        ) from e

    # DELIBERATELY explicit and self-contained. The previous version relied
    # on huggingface_hub's own cache resolution (HF_HOME/HF_HUB_CACHE env
    # vars, or a cache_dir= kwarg passed through to it) — that ties this node
    # pack to whatever environment setup happens to exist on a given
    # machine: OS-level env vars that may or may not persist across reboots,
    # may or may not be inherited depending on how ComfyUI is launched, and
    # differ from person to person and machine to machine. None of that
    # belongs baked into a node pack that's meant to work the same way for
    # anyone who installs it.
    #
    # Instead: we resolve one explicit folder ourselves, check directly
    # whether the model is already there, fetch it with snapshot_download()
    # if not (safe to re-run — it resumes/verifies rather than re-pulling
    # everything), and load MageFlowPipeline directly from that local path
    # rather than from a bare repo id string. No environment variables are
    # read or written anywhere in this function. Same behaviour on every
    # machine, every launch method, every reboot, no coupling to any one
    # person's drive layout.
    models_root = models_dir_override.strip() or os.path.join(
        folder_paths.models_dir, "mage_flow"
    )
    os.makedirs(models_root, exist_ok=True)
    local_dir = os.path.join(models_root, repo_id.split("/")[-1])

    # model_index.json is the standard root marker for a diffusers-style
    # repo — if it's present, treat the download as already complete rather
    # than re-checking every file against the Hub on every load.
    marker = os.path.join(local_dir, "model_index.json")
    if not os.path.exists(marker):
        snapshot_download(repo_id=repo_id, local_dir=local_dir)

    # CALL SITE 1: load from the explicit local folder path, not the bare
    # "org/repo" string — this bypasses HF's cache/env resolution entirely
    # for the load step too, same reasoning as above. dtype is NOT shown in
    # the public snippet — passing it as a kwarg is an assumption based on
    # standard diffusers-style pipelines. If the installed mage_flow rejects
    # `dtype=`, drop it and instead do pipe.to(dtype=...) after construction.
    try:
        pipe = MageFlowPipeline.from_pretrained(
            local_dir, dtype=DTYPE_MAP[dtype_str], device=device
        )
    except TypeError:
        pipe = MageFlowPipeline.from_pretrained(local_dir, device=device)
        if hasattr(pipe, "to"):
            pipe.to(dtype=DTYPE_MAP[dtype_str])

    _PIPE_CACHE[key] = pipe
    return pipe


def _pil_to_comfy(images):
    """List[PIL.Image] -> ComfyUI IMAGE tensor [B,H,W,C] float32 0-1."""
    arrs = []
    for img in images:
        img = img.convert("RGB")
        arr = np.array(img).astype(np.float32) / 255.0
        arrs.append(arr)
    # Pad to common size if the batch has mixed native resolutions.
    max_h = max(a.shape[0] for a in arrs)
    max_w = max(a.shape[1] for a in arrs)
    if any(a.shape[0] != max_h or a.shape[1] != max_w for a in arrs):
        padded = []
        for a in arrs:
            h, w, c = a.shape
            canvas = np.zeros((max_h, max_w, c), dtype=np.float32)
            canvas[:h, :w, :] = a
            padded.append(canvas)
        arrs = padded
    batch = np.stack(arrs, axis=0)
    return torch.from_numpy(batch)


def _comfy_to_pil(image_tensor):
    """ComfyUI IMAGE tensor [B,H,W,C] float32 0-1 -> List[PIL.Image]."""
    out = []
    arr = image_tensor.cpu().numpy()
    for i in range(arr.shape[0]):
        frame = (np.clip(arr[i], 0.0, 1.0) * 255.0).astype(np.uint8)
        out.append(Image.fromarray(frame))
    return out


def _call_with_fallbacks(fn, args, base_kwargs, optional_kwarg_sets):
    """
    Try fn(*args, **base_kwargs, **extra) for each `extra` dict in
    optional_kwarg_sets, in order (most-complete first), falling back to
    fewer/renamed optional kwargs on TypeError. Pass {} as the last entry
    to fall back to base_kwargs alone. Returns the first successful call's
    result; re-raises the last TypeError if every attempt fails.

    This exists because several mage_flow kwargs (seeds, neg_prompts,
    static_shift) are confirmed to exist from the CLI docs, but their exact
    Python-API names/plurality are inferred by analogy (e.g. CLI --seed is
    singular but the Python API takes a plural seeds=[...] list — height/
    heights and width/widths follow the same singular-CLI/plural-Python
    pattern). Rather than hard-crash on a wrong guess, we try the most
    likely shape first and degrade gracefully.
    """
    last_err = None
    for extra in optional_kwarg_sets:
        kwargs = dict(base_kwargs)
        kwargs.update(extra)
        try:
            return fn(*args, **kwargs)
        except TypeError as e:
            last_err = e
            continue
    raise last_err


class BoyoMageFlowLoader:
    """Loads (and caches) a Mage-Flow pipeline variant."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": (list(REPO_IDS.keys()), {"default": "Mage-Flow (RL-aligned, t2i)"}),
                "device": (["cuda", "cpu"], {"default": "cuda"}),
                "dtype": (list(DTYPE_MAP.keys()), {"default": "bf16"}),
            },
            "optional": {
                "models_dir": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("MAGE_FLOW_PIPE",)
    RETURN_NAMES = ("pipe",)
    FUNCTION = "load"
    CATEGORY = "BoyoNodes/MageFlow"

    def load(self, model, device, dtype, models_dir=""):
        # Blank = ComfyUI/models/mage_flow/<repo-name>. Fill in an explicit
        # path only if you want this particular checkpoint stored somewhere
        # else — e.g. a separate drive. No environment variables are
        # consulted either way.
        pipe = _get_pipe(model, device, dtype, models_dir)
        # Tag the pipe with whether it's an edit variant, since generate()/edit()
        # are different methods on (presumably) the same class.
        is_edit = "Edit" in model
        return ((pipe, is_edit),)


class BoyoMageFlowTextToImage:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("MAGE_FLOW_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "BoyoNodes/MageFlow"

    def run(self, pipe, prompt, width, height, steps, cfg, batch_size, seed):
        mf_pipe, is_edit = pipe
        if is_edit:
            raise ValueError(
                "This pipe was loaded with an Edit variant (Mage-Flow-Edit-*). "
                "Use BoyoMageFlowLoader with a plain 'Mage-Flow (...)' t2i variant, "
                "or use the BoyoMageFlowEdit node with this pipe instead."
            )

        prompts = [prompt] * batch_size
        heights = [height] * batch_size
        widths = [width] * batch_size
        # Confirmed via the CLI docs/Python batch example: MageFlowPipeline
        # takes a real per-sample seeds= list (CLI: "sample i uses --seed + i").
        # torch.manual_seed() does nothing to it — the pipe has its own
        # internal generator, which is exactly why every image came out
        # identical regardless of the seed widget. This replaces that
        # non-working workaround.
        seeds = [seed + i for i in range(batch_size)]

        # CALL SITE 2: generate() signature per the README snippet + seeds=
        # confirmed from the CLI docs / Python batch example.
        try:
            images = mf_pipe.generate(
                prompts, steps=steps, cfg=cfg, heights=heights, widths=widths,
                seeds=seeds,
            )
        except TypeError:
            # Fallback if the installed mage_flow uses a different kwarg name
            # (e.g. singular `seed=`) — worth checking inspect.signature if
            # this branch fires, since it means the confirmed docs don't
            # match this build.
            try:
                images = mf_pipe.generate(
                    prompts, steps=steps, cfg=cfg, heights=heights, widths=widths,
                    seed=seed,
                )
            except TypeError:
                torch.manual_seed(seed)
                images = mf_pipe.generate(
                    prompts, steps=steps, cfg=cfg, heights=heights, widths=widths
                )
        return (_pil_to_comfy(images),)


class BoyoMageFlowAdvancedTextToImage:
    """
    Same as BoyoMageFlowTextToImage, plus the extra knobs confirmed from the
    mage_flow CLI docs: negative prompt and the flow-matching sigma shift
    override. Kept as a separate node (rather than adding these to the
    Simple node) so the common case stays uncluttered — same split
    principle as ComfyUI's own KSampler / KSamplerAdvanced.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("MAGE_FLOW_PIPE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "neg_prompt": ("STRING", {"multiline": True, "default": ""}),
                # 0.0 means "not set" — flow-matching shift is never
                # meaningfully zero, so we treat 0.0 as "don't override,
                # let the pipeline use its own default" rather than
                # actually passing shift=0.0 through.
                "static_shift": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "BoyoNodes/MageFlow"

    def run(self, pipe, prompt, width, height, steps, cfg, batch_size, seed,
             neg_prompt="", static_shift=0.0):
        mf_pipe, is_edit = pipe
        if is_edit:
            raise ValueError(
                "This pipe was loaded with an Edit variant (Mage-Flow-Edit-*). "
                "Use BoyoMageFlowLoader with a plain 'Mage-Flow (...)' t2i variant, "
                "or use the BoyoMageFlowEdit/Advanced Edit node with this pipe instead."
            )

        prompts = [prompt] * batch_size
        heights = [height] * batch_size
        widths = [width] * batch_size
        seeds = [seed + i for i in range(batch_size)]

        base_kwargs = {"steps": steps, "cfg": cfg, "heights": heights, "widths": widths}

        # Build the optional-kwarg fallback chain, richest first. neg_prompt
        # and static_shift are only included at all if the person actually
        # set them — leaving neg_prompt blank or static_shift at 0.0 means
        # "don't pass this", not "pass an empty/zero value through".
        extras = {}
        if neg_prompt.strip():
            extras["neg_prompts"] = [neg_prompt] * batch_size
        if static_shift > 0.0:
            extras["static_shift"] = static_shift

        # CALL SITE 2-ADV: richest attempt first (seeds + confirmed extras),
        # then peel off pieces on TypeError. neg_prompts is guessed plural
        # by analogy with seeds/heights/widths; if it's actually singular
        # `neg_prompt=`, that's the second tier below.
        attempt_seeds = {"seeds": seeds, **extras}
        attempt_singular_neg = {"seeds": seeds}
        if "neg_prompts" in extras:
            attempt_singular_neg = {"seeds": seeds, "neg_prompt": neg_prompt}
            if "static_shift" in extras:
                attempt_singular_neg["static_shift"] = extras["static_shift"]
        attempt_seed_only = {"seed": seed}
        attempt_none = {}

        try:
            images = _call_with_fallbacks(
                mf_pipe.generate, (prompts,), base_kwargs,
                [attempt_seeds, attempt_singular_neg, attempt_seed_only, attempt_none],
            )
        except TypeError:
            torch.manual_seed(seed)
            images = mf_pipe.generate(prompts, **base_kwargs)

        return (_pil_to_comfy(images),)


class BoyoMageFlowEdit:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipe": ("MAGE_FLOW_PIPE",),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "steps": ("INT", {"default": 30, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 5.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "max_size": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                # Second reference image for multi-image edit
                # (pipe.edit ref_images[i] can be a LIST of sources, e.g.
                # "blend the object from image 2 into image 1").
                "image_2": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "BoyoNodes/MageFlow"

    def run(self, pipe, image, prompt, steps, cfg, max_size, seed, image_2=None):
        mf_pipe, is_edit = pipe
        if not is_edit:
            raise ValueError(
                "This pipe was loaded with a plain t2i variant. Use "
                "BoyoMageFlowLoader with one of the 'Mage-Flow-Edit (...)' variants "
                "for editing."
            )

        ref_pils = _comfy_to_pil(image)
        if image_2 is not None:
            ref2_pils = _comfy_to_pil(image_2)
            # Only the first frame of each batch is used for a single edit call.
            ref_images = [[ref_pils[0], ref2_pils[0]]]
        else:
            ref_images = [ref_pils[0]]

        # CALL SITE 3: edit() signature per the README snippet + seeds= per
        # the same reasoning as the t2i node — see comment there.
        try:
            images = mf_pipe.edit(
                [prompt], ref_images, steps=steps, cfg=cfg, max_size=max_size,
                seeds=[seed],
            )
        except TypeError:
            try:
                images = mf_pipe.edit(
                    [prompt], ref_images, steps=steps, cfg=cfg, max_size=max_size,
                    seed=seed,
                )
            except TypeError:
                torch.manual_seed(seed)
                images = mf_pipe.edit(
                    [prompt], ref_images, steps=steps, cfg=cfg, max_size=max_size
                )
        return (_pil_to_comfy(images),)


# ---------------------------------------------------------------------------
# Low-VRAM Turbo nodes.
#
# Boyo's ask: potato-GPU Turbo t2i/edit nodes that load the text encoder,
# use it, flush it off GPU BEFORE the transformer+VAE load for diffusion,
# instead of the whole pipe sitting on GPU at once. Known and accepted
# trade: real CPU<->GPU shuffling on every single run, so this is slower
# than the normal nodes on purpose. That's the deal being asked for.
#
# HONESTY CHECKPOINT (same stance as the rest of this file on guessing):
# mage_flow's public API only shows a single monolithic pipe.generate()/
# pipe.edit() call — there is no confirmed, documented way to run text
# encoding and denoising as two separate calls. This code TRIES to find
# that split by duck-typing common component/method names a diffusers-style
# pipeline would expose. If the installed mage_flow doesn't expose them,
# this degrades to "load everything, run the one call, dump it all back to
# CPU afterwards" — real peak-VRAM savings only kick in once mage_flow
# actually exposes the pieces. It prints exactly which mode it landed in on
# every run rather than silently pretending the ideal path happened — check
# the console the first time you run either of these against your real
# install to see whether true sequential mode is actually engaging.
# ---------------------------------------------------------------------------

_LOWVRAM_PIPE_CACHE = {}

# Candidate attribute names for locating pipeline submodules by duck-typing
# — mage_flow's actual component names aren't confirmed (no public
# component-level docs as of 2026-07-22), so we try the common
# diffusers-style names in order and use whichever actually exists.
_TE_ATTR_CANDIDATES = ("text_encoder", "txt_encoder", "txt_enc", "te", "language_model", "llm", "text_model")
_TRANSFORMER_ATTR_CANDIDATES = ("transformer", "dit", "denoiser", "model", "unet")
_VAE_ATTR_CANDIDATES = ("vae", "autoencoder", "ae")

# Candidate method names for a text-encode-only step.
_ENCODE_METHOD_CANDIDATES = ("encode_prompt", "get_text_embeddings", "encode_text", "_encode_prompt", "text_encode")

# Candidate kwarg names for handing pre-computed embeddings back into
# generate()/edit() instead of raw prompt strings.
_EMBED_KWARG_CANDIDATES = ("prompt_embeds", "text_embeds", "embeds", "encoder_hidden_states")


def _find_component(pipe, candidates):
    for name in candidates:
        comp = getattr(pipe, name, None)
        if comp is not None and hasattr(comp, "to"):
            return name, comp
    return None, None


def _find_method(obj, candidates):
    if obj is None:
        return None, None
    for name in candidates:
        fn = getattr(obj, name, None)
        if callable(fn):
            return name, fn
    return None, None


def _flush_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _sync_pipe_device(pipe, device_str):
    """
    Best-effort fix for a real, confirmed bug: mage_flow's pipeline tracks
    its own "what device am I on" bookkeeping (used internally to build
    auxiliary tensors like cu_seqlens for flash-attn) SEPARATELY from the
    actual device of its weights. Manually moving submodules with .to()
    changes where the weights live but does NOT update that bookkeeping,
    so internal code can build a CPU tensor while the weights it's meant
    to pair with are on CUDA — exactly the "cu_seqlens_q must be on CUDA"
    crash. We loaded the pipe with device="cpu" explicitly (see
    _get_lowvram_pipe) specifically so we control placement ourselves, so
    we're responsible for keeping this in sync too.

    Tries the common attribute names on both the pipe itself and its
    nested `model` wrapper (confirmed real for mage_flow — see the
    self.model.txt_enc traceback). Silently no-ops for any name that
    doesn't exist; this is defence, not a guarantee — if mage_flow uses a
    different internal name for this, the crash will resurface and we'll
    need the actual pipeline.py source to fix it properly rather than
    duck-typing further.
    """
    device = torch.device(device_str)
    targets = [pipe, getattr(pipe, "model", None)]
    for target in targets:
        if target is None:
            continue
        for attr in ("device", "_device", "dev"):
            if hasattr(target, attr):
                try:
                    setattr(target, attr, device)
                except Exception:
                    pass


def _get_lowvram_pipe(repo_id, dtype_str, models_dir_override=""):
    """
    Same fetch/load logic as _get_pipe() above, but cached separately and
    always left CPU-resident between runs — _PIPE_CACHE's whole premise is
    "keep it on GPU, ready to go", which is exactly what these nodes exist
    to avoid. Loading from disk is still expensive, so the object itself is
    still cached across queue runs — it just never gets assumed to be on
    GPU when idle.
    """
    key = (repo_id, dtype_str, models_dir_override)
    if key in _LOWVRAM_PIPE_CACHE:
        return _LOWVRAM_PIPE_CACHE[key]

    try:
        from mage_flow import MageFlowPipeline
    except ImportError as e:
        raise ImportError(
            "Couldn't import mage_flow. Install it into ComfyUI's venv per the "
            "microsoft/Mage repo instructions (mage_flow/README.md)."
        ) from e
    try:
        from huggingface_hub import snapshot_download
    except ImportError as e:
        raise ImportError(
            "huggingface_hub is required to fetch Mage-Flow weights."
        ) from e

    models_root = models_dir_override.strip() or os.path.join(
        folder_paths.models_dir, "mage_flow"
    )
    os.makedirs(models_root, exist_ok=True)
    local_dir = os.path.join(models_root, repo_id.split("/")[-1])
    marker = os.path.join(local_dir, "model_index.json")
    if not os.path.exists(marker):
        snapshot_download(repo_id=repo_id, local_dir=local_dir)

    # Load onto CPU explicitly — we move pieces to GPU ourselves, on our own
    # schedule, rather than letting from_pretrained put the whole thing on
    # cuda immediately and defeating the point of this node.
    try:
        pipe = MageFlowPipeline.from_pretrained(local_dir, dtype=DTYPE_MAP[dtype_str], device="cpu")
    except TypeError:
        pipe = MageFlowPipeline.from_pretrained(local_dir, device="cpu")
        if hasattr(pipe, "to"):
            pipe.to(dtype=DTYPE_MAP[dtype_str])
    if hasattr(pipe, "to"):
        pipe.to("cpu")

    _LOWVRAM_PIPE_CACHE[key] = pipe
    return pipe


def _run_sequential_lowvram(pipe, mode, call_fn, prompts, extra_positional_args, extra_call_kwargs):
    """
    mode: "generate" or "edit", used only for clearer print statements.
    call_fn: the bound pipe.generate or pipe.edit method.
    extra_positional_args: e.g. (ref_images,) for edit(), () for generate().

    Sequencing:
      1. Locate TE / transformer / VAE submodules by duck-typing. If none
         are found at all, there's nothing smarter to do than run it as one
         call — falls through to that with a clear print, no VRAM savings,
         no crash.
      2. If a TE is found: TE -> cuda, transformer/VAE -> cpu, try a
         text-encode-only method. If that exists too, this is the real win
         — the TE drops off GPU entirely before the heavy transformer step
         ever loads.
      3. If no separable encode method exists, the encode and denoise still
         have to happen in the same monolithic call with everything on GPU
         at once — printed plainly so it's obvious no VRAM was actually
         saved on that particular run.
      4. Always ends with every located component moved back to CPU and the
         CUDA cache flushed, win or lose, so the GPU is clear for whatever
         node runs next in the workflow.
    """
    te_name, te = _find_component(pipe, _TE_ATTR_CANDIDATES)
    transformer_name, transformer = _find_component(pipe, _TRANSFORMER_ATTR_CANDIDATES)
    vae_name, vae = _find_component(pipe, _VAE_ATTR_CANDIDATES)

    if not any((te_name, transformer_name, vae_name)):
        print(f"[BoyoMageFlow LowVRAM] Couldn't locate any named submodules "
              f"on this mage_flow pipeline — running as a single whole-pipe "
              f"call on GPU. No sequential VRAM savings this run; this build "
              f"of mage_flow doesn't expose the pieces needed for that yet.")
        if hasattr(pipe, "to"):
            pipe.to("cuda")
        _sync_pipe_device(pipe, "cuda")
        try:
            result = call_fn(prompts, *extra_positional_args, **extra_call_kwargs)
        finally:
            if hasattr(pipe, "to"):
                pipe.to("cpu")
            _sync_pipe_device(pipe, "cpu")
            _flush_cuda()
        return result

    print(f"[BoyoMageFlow LowVRAM] Found components: "
          f"{[n for n in (te_name, transformer_name, vae_name) if n]}. "
          f"Sequential mode engaged.")

    encode_method_name, encode_fn = _find_method(te, _ENCODE_METHOD_CANDIDATES)
    if encode_fn is None:
        encode_method_name, encode_fn = _find_method(pipe, _ENCODE_METHOD_CANDIDATES)

    embeds = None
    if encode_fn is not None:
        print(f"[BoyoMageFlow LowVRAM] Text-encode-only method found "
              f"({encode_method_name}) — running true sequential TE flush.")
        if te is not None:
            te.to("cuda")
        if transformer is not None:
            transformer.to("cpu")
        if vae is not None:
            vae.to("cpu")
        try:
            embeds = encode_fn(prompts)
        except TypeError:
            embeds = None
            print(f"[BoyoMageFlow LowVRAM] {encode_method_name} exists but "
                  f"rejected our call signature — falling back to the "
                  f"monolithic call for this run.")
        finally:
            if te is not None:
                te.to("cpu")
            _flush_cuda()
    else:
        print("[BoyoMageFlow LowVRAM] No text-encode-only method found on "
              "the TE or pipe — can't pre-compute embeddings, so the TE "
              "will have to be on GPU for the same call as the transformer. "
              "Still flushing it off afterwards, just not before.")

    if transformer is not None:
        transformer.to("cuda")
    if vae is not None:
        vae.to("cuda")

    try:
        if embeds is not None:
            for kwarg_name in _EMBED_KWARG_CANDIDATES:
                kwargs = dict(extra_call_kwargs)
                kwargs[kwarg_name] = embeds
                try:
                    _sync_pipe_device(pipe, "cuda")
                    result = call_fn(*extra_positional_args, **kwargs)
                    break
                except TypeError:
                    continue
            else:
                print(f"[BoyoMageFlow LowVRAM] Got text embeddings but "
                      f"couldn't find a matching kwarg on {mode}() to pass "
                      f"them back in — re-running the monolithic call "
                      f"instead. TE has to come back to GPU for this one.")
                if te is not None:
                    te.to("cuda")
                _sync_pipe_device(pipe, "cuda")
                result = call_fn(prompts, *extra_positional_args, **extra_call_kwargs)
        else:
            if te is not None:
                te.to("cuda")
            _sync_pipe_device(pipe, "cuda")
            result = call_fn(prompts, *extra_positional_args, **extra_call_kwargs)
    finally:
        if te is not None:
            te.to("cpu")
        if transformer is not None:
            transformer.to("cpu")
        if vae is not None:
            vae.to("cpu")
        _sync_pipe_device(pipe, "cpu")
        _flush_cuda()

    return result


class BoyoMageFlowTurboLowVRAMTextToImage:
    """
    Turbo t2i, low-VRAM sequential mode. See the module-level comment above
    _LOWVRAM_PIPE_CACHE for the honesty checkpoint on what's confirmed vs.
    duck-typed here. Hardcoded to the Turbo t2i checkpoint — this mode only
    really makes sense paired with Turbo's 4-step/cfg-1.0 speed, since the
    CPU<->GPU shuffling has real overhead on every single run.

    Self-contained: uses its own _LOWVRAM_PIPE_CACHE rather than the shared
    _PIPE_CACHE / BoyoMageFlowLoader path, because that cache keeps the
    whole pipe resident on GPU, which defeats the point of this node.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dtype": (list(DTYPE_MAP.keys()), {"default": "bf16"}),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "width": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "height": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "batch_size": ("INT", {"default": 1, "min": 1, "max": 8}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "models_dir": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "BoyoNodes/MageFlow/LowVRAM"

    def run(self, dtype, prompt, width, height, steps, cfg, batch_size, seed, models_dir=""):
        repo_id = REPO_IDS["Mage-Flow (Turbo 4-step, t2i)"]
        pipe = _get_lowvram_pipe(repo_id, dtype, models_dir)

        prompts = [prompt] * batch_size
        heights = [height] * batch_size
        widths = [width] * batch_size
        seeds = [seed + i for i in range(batch_size)]

        call_kwargs = {"steps": steps, "cfg": cfg, "heights": heights, "widths": widths, "seeds": seeds}
        try:
            images = _run_sequential_lowvram(pipe, "generate", pipe.generate, prompts, (), call_kwargs)
        except TypeError:
            call_kwargs.pop("seeds", None)
            call_kwargs["seed"] = seed
            try:
                images = _run_sequential_lowvram(pipe, "generate", pipe.generate, prompts, (), call_kwargs)
            except TypeError:
                call_kwargs.pop("seed", None)
                torch.manual_seed(seed)
                images = _run_sequential_lowvram(pipe, "generate", pipe.generate, prompts, (), call_kwargs)

        return (_pil_to_comfy(images),)


class BoyoMageFlowTurboLowVRAMEdit:
    """
    Turbo Edit, low-VRAM sequential mode — same TE-flush-then-diffuse
    approach as BoyoMageFlowTurboLowVRAMTextToImage above; see that
    class's docstring and the module-level comment for the full rationale,
    not repeated here. Hardcoded to the Edit-Turbo checkpoint.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "dtype": (list(DTYPE_MAP.keys()), {"default": "bf16"}),
                "image": ("IMAGE",),
                "prompt": ("STRING", {"multiline": True, "default": ""}),
                "steps": ("INT", {"default": 4, "min": 1, "max": 100}),
                "cfg": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 20.0, "step": 0.1}),
                "max_size": ("INT", {"default": 1024, "min": 256, "max": 2048, "step": 64}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
            },
            "optional": {
                "image_2": ("IMAGE",),
                "models_dir": ("STRING", {"default": "", "multiline": False}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "run"
    CATEGORY = "BoyoNodes/MageFlow/LowVRAM"

    def run(self, dtype, image, prompt, steps, cfg, max_size, seed, image_2=None, models_dir=""):
        repo_id = REPO_IDS["Mage-Flow-Edit (Turbo 4-step)"]
        pipe = _get_lowvram_pipe(repo_id, dtype, models_dir)

        ref_pils = _comfy_to_pil(image)
        if image_2 is not None:
            ref2_pils = _comfy_to_pil(image_2)
            ref_images = [[ref_pils[0], ref2_pils[0]]]
        else:
            ref_images = [ref_pils[0]]

        call_kwargs = {"steps": steps, "cfg": cfg, "max_size": max_size, "seeds": [seed]}
        try:
            images = _run_sequential_lowvram(pipe, "edit", pipe.edit, [prompt], (ref_images,), call_kwargs)
        except TypeError:
            call_kwargs.pop("seeds", None)
            call_kwargs["seed"] = seed
            try:
                images = _run_sequential_lowvram(pipe, "edit", pipe.edit, [prompt], (ref_images,), call_kwargs)
            except TypeError:
                call_kwargs.pop("seed", None)
                torch.manual_seed(seed)
                images = _run_sequential_lowvram(pipe, "edit", pipe.edit, [prompt], (ref_images,), call_kwargs)

        return (_pil_to_comfy(images),)


NODE_CLASS_MAPPINGS = {
    "BoyoMageFlowLoader": BoyoMageFlowLoader,
    "BoyoMageFlowTextToImage": BoyoMageFlowTextToImage,
    "BoyoMageFlowAdvancedTextToImage": BoyoMageFlowAdvancedTextToImage,
    "BoyoMageFlowEdit": BoyoMageFlowEdit,
    "BoyoMageFlowTurboLowVRAMTextToImage": BoyoMageFlowTurboLowVRAMTextToImage,
    "BoyoMageFlowTurboLowVRAMEdit": BoyoMageFlowTurboLowVRAMEdit,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BoyoMageFlowLoader": "Mage-Flow Loader",
    "BoyoMageFlowTextToImage": "Mage-Flow Text-to-Image",
    "BoyoMageFlowAdvancedTextToImage": "Mage-Flow Text-to-Image (Advanced)",
    "BoyoMageFlowEdit": "Mage-Flow Edit",
    "BoyoMageFlowTurboLowVRAMTextToImage": "Mage-Flow Turbo Text-to-Image (Low VRAM)",
    "BoyoMageFlowTurboLowVRAMEdit": "Mage-Flow Turbo Edit (Low VRAM)",
}
