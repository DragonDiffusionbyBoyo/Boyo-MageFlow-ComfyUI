# Boyo-MageFlow-ComfyUI

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/E1E01W3X6E)

Unofficial ComfyUI wrapper for Microsoft's [Mage-Flow](https://github.com/microsoft/Mage/tree/main/mage_flow)
(4B native-resolution text-to-image + instruction editing, released 2026-07-22).

**Full setup instructions, the packaged installer, and ongoing support are on my Ko-fi page above** —
that's where members get the gated installer, dependency pins kept up to date, and help if something
breaks on your box. This README covers what the nodes do; it isn't the install guide.

## Status: working

Confirmed running end-to-end: text-to-image (Simple + Advanced), single-reference edit, and same-subject
structural conditioning (depth/pose/canny reference into Edit). The `CALL SITE` comments in `nodes.py`
mark the spots that started as best-effort guesses against the public API and have since been confirmed
or corrected against a real install — worth a glance if you're extending this yourself.

## Nodes

All under **BoyoNodes/MageFlow**:

- **Boyo Mage-Flow Loader** — picks a checkpoint variant (Base / RL-aligned / Turbo, for both t2i and
  edit), device, dtype. Caches the loaded pipeline so repeat queues don't reload weights.
- **Boyo Mage-Flow Text-to-Image** — prompt in, IMAGE out. Batches by packing N copies of the prompt
  into one call (matches the model's native packed-batch design).
- **Boyo Mage-Flow Text-to-Image (Advanced)** — adds negative prompt and a flow-matching `static_shift`
  override.
- **Boyo Mage-Flow Edit** — IMAGE + instruction prompt in, IMAGE out. Optional second reference image
  for same-subject structural conditioning (e.g. a depth map of the same shot) — genuinely useful for
  transferring pose/composition. Not a multi-subject compositor: dual-image *blend* edits produce a
  seam/collage rather than integration, confirmed by direct test.

Under **BoyoNodes/MageFlow/LowVRAM**:

- **Boyo Mage-Flow Turbo Text-to-Image (Low VRAM)** and **Boyo Mage-Flow Turbo Edit (Low VRAM)** —
  self-contained Turbo-only nodes for smaller cards. They shuffle model components between CPU and GPU
  around the run rather than keeping the whole pipeline resident on GPU at once, and fully release VRAM
  back to CPU when done. Deliberately slower in exchange for a lower peak — the console log tells you
  which mode actually engaged on a given run, since how much this helps depends on what your installed
  `mage_flow` build exposes. Real-world testing so far: it runs clean and does use less VRAM, but not as
  little as a fully split text-encoder/diffusion-transformer handoff would give you, since the two are
  fused into one object in the current `mage_flow` release.

## Dependencies the installer pins

Handled automatically by the Ko-fi installer — noted here for reference, not as manual install steps:

- `torch` / `torchvision` / `torchaudio` — pinned as a matched trio, floor 2.11.0
- `loguru` — required by `mage_flow` itself, no version pin
- `accelerate==1.14.0`
- `diffusers==0.38.0`
- `flash-attn` 2.8.3, matched wheel per your Python/torch/CUDA combination (cu126/cu130/cu132 lanes;
  cu128 deliberately unsupported)
- `triton-windows`, with any conflicting `triton`/`triton-windows` pair cleaned up first

## Known gaps / next steps

- **Advanced Edit node not built yet** — same treatment as Advanced Text-to-Image, plus a
  `vl_cond_long_edge` control for grid/multi-panel reference images.
- **No LoRA hook.** If Mage-Flow exposes diffusers-style `load_lora_weights` once you've confirmed it
  against the installed package's transformer submodule, that's the obvious next node.
- **Batch edit** (multiple ref-image sets in one call) isn't wired up — `edit()` supports it per the
  public API, the node just does one edit per call for now.
- **Low-VRAM nodes' TE-flush split is best-effort**, not a confirmed clean separation — see the node
  description above.
