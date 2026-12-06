"""crispz-krea2 - mask inpainting / outpainting on Krea 2, through the AnyPaint LoRA.

WHY THIS MODULE EXISTS
  diffusers has no Krea2InpaintPipeline. yijunwang2/krea2-anypaint is a rank-32 LoRA that
  teaches Krea 2 to repaint the white area of a mask, but like the edit LoRAs it ADDS no
  input: it learned to read a conditioning the sampler has to build. Loaded on its own in a
  LoRA slot it does nothing useful. This module builds that conditioning on the stock
  Krea2Pipeline -- the repo's own pipeline.py is NOT executed (no trust_remote_code).

THE CONDITIONING - three parts
  1. THE REFERENCE. The canvas, with the area to paint flattened to the median colour of
     what is kept, reduced to 384 px on its longest side. It is VAE-encoded and sits on
     RoPE frame 1, stretched over the whole target grid (a 24x24 reference over a 64x64
     target: fractional coordinates, RoPE is continuous).
  2. AN ISOLATED REFERENCE. Unlike the edit LoRAs of cz_krea2_edit (reference tokens
     prepended to the sequence, attending to everything), this one was trained with
     AI-Toolkit's `kv_cache`: the reference tokens attend ONLY to each other, at flow time
     t = 0. Their per-block key/value are therefore independent of the step and of the
     rest of the sequence: computed ONCE (_precompute_ref_kv), then appended as extra keys
     to every attention of every step. Putting the reference tokens in the sequence
     instead would be a conditioning the LoRA has never seen.
  3. THE SEMANTICS. The same reference goes through Qwen3-VL with the prompt, behind a
     "Picture 1: " label (grounded_embeds(picture_labels=True)).

KEEPING WHAT IS NOT PAINTED
  After each step the tokens to keep are put back from the source, noised to the level the
  sampler has just reached:  known + sigma_next * (noise - known). At the last step sigma is
  0 and they are the source's own latents. A 32 px band around the painted area is left
  free, so the join is drawn by the model rather than cut.

Mechanism read from yijunwang2/krea2-anypaint (pipeline.py + anypaint.py, Apache-2.0,
Copyright Ostris LLC for the reference-conditioned pipeline). The LoRA weights are under
the Krea 2 Community License.
"""

from collections import namedtuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import cz_krea2_edit as E
from cz_core import _dbg

REFERENCE_MAX_EDGE = 384     # the reference's longest side, as trained
SEAM_PX = 32                 # the band around the painted area the model may redraw

# condition   : the reference image (<= 384 px, /16), painted area flattened
# known_image : the canvas at full working size (what the kept tokens are restored from)
# keep_mask   : L, white = token restored at every step (the painted area + SEAM_PX is black)
# paint_mask  : L, white = painted (the binarised input mask)
Prepared = namedtuple("Prepared", "condition known_image keep_mask paint_mask canvas_size")


def _median_color(values):
    """The per-channel median of an (N, 3) uint8 array; mid-grey when there is nothing."""
    if values.size == 0:
        return np.array([127, 127, 127], dtype=np.uint8)
    return np.median(values.reshape(-1, 3), axis=0).round().astype(np.uint8)


def _resize_max_edge(image, max_edge):
    """Never enlarges; lands on the /16 grid (floor), 16 px at least."""
    scale = min(1.0, max_edge / max(image.size))
    size = (max(16, int(round(image.width * scale)) // 16 * 16),
            max(16, int(round(image.height * scale)) // 16 * 16))
    return image.resize(size, Image.LANCZOS)


def _dilate(binary, px):
    """A (H, W) bool array grown by `px` pixels (a square structuring element)."""
    if px <= 0:
        return binary
    t = torch.from_numpy(binary.astype(np.float32))[None, None]
    return F.max_pool2d(t, kernel_size=2 * px + 1, stride=1, padding=px)[0, 0].numpy() > 0.5


def prepare(image, mask, reference_max_edge=REFERENCE_MAX_EDGE, seam_px=SEAM_PX):
    """One inpaint / outpaint request -> the three images the sampler needs.

    image : the canvas, RGB, both sides multiples of 16. For an outpaint the caller has
            already placed the source in a larger canvas.
    mask  : same size, white (> 127) = to paint, black = to keep. BINARY: a grey value is
            not a partial strength, the LoRA was trained on hard masks.
    """
    image = image.convert("RGB")
    width, height = image.size
    if width < 16 or height < 16 or width % 16 or height % 16:
        raise ValueError(f"the canvas must be a positive multiple of 16 on both sides, "
                         f"got {width}x{height}")
    if mask.size != image.size:
        raise ValueError(f"the mask ({mask.size[0]}x{mask.size[1]}) must match the canvas "
                         f"({width}x{height})")
    paint = np.asarray(mask.convert("L"), dtype=np.uint8) > 127
    if not paint.any():
        raise ValueError("the mask has no white pixel: nothing to paint")

    pixels = np.asarray(image, dtype=np.uint8)
    condition = pixels.copy()
    condition[paint] = _median_color(pixels[~paint])
    keep = ~_dilate(paint, seam_px)
    return Prepared(
        condition=_resize_max_edge(Image.fromarray(condition, mode="RGB"), reference_max_edge),
        known_image=image,
        keep_mask=Image.fromarray(np.where(keep, 255, 0).astype(np.uint8), mode="L"),
        paint_mask=Image.fromarray(np.where(paint, 255, 0).astype(np.uint8), mode="L"),
        canvas_size=(width, height))


def _pixels(image):
    """PIL RGB -> a (1, 3, h, w) float tensor in [0, 1]."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 255.0


def _keep_tokens(keep_mask, grid, device):
    """The keep mask at TOKEN resolution, (1, gh*gw, 1) bool. A token is kept only when
    every pixel it covers is: one painted pixel frees the whole token."""
    gh, gw = grid
    m = torch.from_numpy(np.asarray(keep_mask.convert("L"), dtype=np.uint8).copy()).float() / 255.0
    cell_h, cell_w = m.shape[0] // gh, m.shape[1] // gw
    m = -F.max_pool2d(-m[None, None], kernel_size=(cell_h, cell_w), stride=(cell_h, cell_w))
    return (m > 0.5).reshape(1, gh * gw, 1).to(device)


def _reference_ids(grid, target_grid, device):
    """Rotary coordinates of the reference: frame 1, its (gh, gw) grid stretched over the
    whole (th, tw) target grid, cell centres on cell centres."""
    gh, gw = grid
    th, tw = target_grid
    ids = torch.zeros(gh, gw, 3, device=device, dtype=torch.float32)
    ids[..., 0] = 1.0
    ys = (torch.arange(gh, device=device, dtype=torch.float32) + 0.5) * (th / gh) - 0.5
    xs = (torch.arange(gw, device=device, dtype=torch.float32) + 0.5) * (tw / gw) - 0.5
    ids[..., 1] = ys[:, None]
    ids[..., 2] = xs[None, :]
    return ids.reshape(gh * gw, 3)


class Krea2KVAttnProcessor:
    """Krea2AttnProcessor with the two hooks an isolated reference needs.

    capture : a list; the rotary-embedded (key, value) of this call is appended to it
              (the precompute pass over the reference tokens alone).
    cache   : a (key, value) pair appended to this call's own keys/values, so that every
              query also attends to the reference (the denoising passes).

    The grouped-query heads are expanded by hand, like Krea2EditAttnProcessor: the same
    computation as SDPA's enable_gqa, on its memory-efficient path.
    """

    def __init__(self, capture=None, cache=None):
        self.capture, self.cache = capture, cache

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        from diffusers.models.transformers.transformer_krea2 import apply_rotary_emb
        query = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
        key = attn.to_k(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        value = attn.to_v(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
        gate = attn.to_gate(hidden_states)
        query, key = attn.norm_q(query), attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
        query, key, value = (x.permute(0, 2, 1, 3) for x in (query, key, value))
        if self.capture is not None:
            self.capture.append((key, value))
        if self.cache is not None:
            ref_key, ref_value = self.cache
            key = torch.cat([key, ref_key.to(key.dtype)], dim=2)
            value = torch.cat([value, ref_value.to(value.dtype)], dim=2)
            if attention_mask is not None:
                # A (B, 1, 1, L) key-padding mask: the cached keys are always valid.
                extra = attention_mask.new_ones(attention_mask.shape[:-1] + (ref_key.shape[2],))
                attention_mask = torch.cat([attention_mask, extra], dim=-1)
        groups = attn.num_heads // attn.num_kv_heads
        if groups > 1:
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(query, key, value, attn_mask=attention_mask)
        out = out.permute(0, 2, 1, 3).flatten(2, 3)
        return attn.to_out[0](out * torch.sigmoid(gate))


class _block_processors:
    """Context manager: one processor per transformer block for the duration of a pass,
    the original ones ALWAYS put back (txt2img must find the model unchanged). Only the
    main blocks are touched -- the text-fusion blocks have no reference to read."""

    def __init__(self, transformer, processors):
        self.blocks = list(transformer.transformer_blocks)
        if len(processors) != len(self.blocks):
            raise ValueError(f"{len(processors)} processors for {len(self.blocks)} blocks")
        self.processors, self.saved = processors, []

    def __enter__(self):
        for block, proc in zip(self.blocks, self.processors):
            self.saved.append(block.attn.processor)
            block.attn.processor = proc
        return self

    def __exit__(self, *exc):
        for block, proc in zip(self.blocks, self.saved):
            block.attn.processor = proc
        return False


def _precompute_ref_kv(pipe, ref_tokens, ref_ids):
    """The reference tokens ALONE through the blocks, at t = 0 -> one (key, value) per
    block. No text, no target: that isolation is what the LoRA was trained with."""
    tr = pipe.transformer
    # The submodules are called directly, so the accelerate hook that model offload puts
    # on transformer.forward would not fire: it is triggered by hand, the way diffusers
    # does it for vae.encode (apply_forward_hook).
    hook = getattr(tr, "_hf_hook", None)
    if hook is not None and hasattr(hook, "pre_forward"):
        try:
            hook.pre_forward(tr)
        except Exception as e:
            _dbg(f"anypaint: transformer pre_forward hook: {e}")
    stores = [[] for _ in tr.transformer_blocks]
    with torch.no_grad(), _block_processors(
            tr, [Krea2KVAttnProcessor(capture=s) for s in stores]):
        timestep = torch.zeros(ref_tokens.shape[0], device=ref_tokens.device,
                               dtype=ref_tokens.dtype)
        temb = tr.time_embed(timestep, dtype=ref_tokens.dtype)
        temb_mod = tr.time_mod_proj(F.gelu(temb, approximate="tanh"))
        hidden = tr.img_in(ref_tokens)
        rotary = tr.rotary_emb(ref_ids)
        for block in tr.transformer_blocks:
            hidden = block(hidden, temb_mod, rotary, None)
    if any(len(s) != 1 for s in stores):
        raise RuntimeError("anypaint: a transformer block did not go through its attention "
                           "exactly once (unexpected Krea 2 transformer layout)")
    return [s[0] for s in stores]


def start_index(steps, strength):
    """How many leading steps a denoise < 1 skips. 1.0 -> 0 (the painted area starts from
    pure noise); always leaves one step to run."""
    s = min(1.0, max(0.0, float(strength)))
    return min(int(steps) - 1, max(0, int(round(int(steps) * (1.0 - s)))))


def generate(pipe, prepared, prompt, steps, generator, guidance_scale=0.0,
             negative_prompt="", strength=1.0, system_prompt="", callback=None):
    """Paints the white area of `prepared` (see prepare()). Returns a PIL image at the
    canvas size: the RAW decode -- the caller composites the source back at full
    resolution.

    The AnyPaint LoRA has to be loaded on `pipe` already (cz_pipeline does it).
    strength < 1 starts the painted area from the source noised to that level instead of
    pure noise: the new content keeps the shape of what was there.
    """
    width, height = prepared.canvas_size
    steps = int(steps)
    device = pipe._execution_device
    pipe._guidance_scale = float(guidance_scale)
    pipe._attention_kwargs = None
    pipe._current_timestep = None
    pipe._interrupt = False
    do_cfg = pipe.do_classifier_free_guidance
    tr = pipe.transformer
    tdtype = tr.dtype

    # --- 1. semantics: the prompt, grounded on the reference -------------------------
    embeds, mask = E.grounded_embeds(pipe, prompt, [prepared.condition], grounding_px=0,
                                     system_prompt=system_prompt, picture_labels=True)
    neg_embeds = neg_mask = None
    if do_cfg:
        neg_embeds, neg_mask = E.grounded_embeds(
            pipe, negative_prompt or "", [prepared.condition], grounding_px=0,
            system_prompt=system_prompt, picture_labels=True)

    # --- 2. the reference and the known canvas, as clean latents ---------------------
    ref_tokens, ref_grid = E._pack(pipe, E._vae_encode(pipe, _pixels(prepared.condition)))
    known, grid = E._pack(pipe, E._vae_encode(pipe, _pixels(prepared.known_image)))
    known = known.float()
    keep = _keep_tokens(prepared.keep_mask, grid, device)
    _dbg(f"anypaint: target grid {grid}, reference grid {ref_grid}, "
         f"{int(keep.sum())}/{keep.numel()} tokens kept")

    # --- 3. the noise (float32 across the scheduler steps, like the reference) -------
    channels = tr.config.in_channels // (pipe.patch_size ** 2)
    noise = pipe.prepare_latents(1, channels, height, width, torch.float32, device,
                                 generator, None)

    # --- 4. coordinates: text @ 0, target @ frame 0 (the reference lives in the cache) -
    image_ids = E._grid_ids(0, grid[0], grid[1], device=device)

    def _with_text(n):
        return torch.cat([torch.zeros(n, 3, device=device, dtype=torch.float32), image_ids])

    position_ids = _with_text(embeds.shape[1])
    neg_position_ids = _with_text(neg_embeds.shape[1]) if do_cfg else None

    # --- 5. timesteps: identical to the txt2img path ---------------------------------
    from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift, retrieve_timesteps
    sigmas = np.linspace(1.0, 1 / steps, steps)
    if pipe.config.is_distilled:
        mu = 1.15
    else:
        mu = calculate_shift(
            noise.shape[1],
            pipe.scheduler.config.get("base_image_seq_len", 256),
            pipe.scheduler.config.get("max_image_seq_len", 6400),
            pipe.scheduler.config.get("base_shift", 0.5),
            pipe.scheduler.config.get("max_shift", 1.15),
        )
    timesteps, steps = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=mu)
    sched_sigmas = getattr(pipe.scheduler, "sigmas", None)
    if sched_sigmas is None or len(sched_sigmas) != len(timesteps) + 1:
        raise RuntimeError(
            "anypaint needs a one-sigma-per-step flow scheduler (Euler): the kept area is "
            "put back at the sigma each step lands on, and this sampler does not expose "
            "one. Switch the sampler back to Euler for the inpaint.")
    first = start_index(steps, strength)
    pipe.scheduler.set_begin_index(first)
    timesteps = timesteps[first:]

    def _known_at(index):
        sigma = sched_sigmas[index].to(device=device, dtype=torch.float32)
        return known + sigma * (noise - known)

    latents = _known_at(first) if first else noise

    # --- 6. the reference's key/value, once; then the denoising passes ----------------
    ref_kv = _precompute_ref_kv(pipe, ref_tokens.to(tdtype),
                                _reference_ids(ref_grid, grid, device))
    with torch.no_grad(), _block_processors(
            tr, [Krea2KVAttnProcessor(cache=kv) for kv in ref_kv]):
        for i, t in enumerate(timesteps):
            if getattr(pipe, "interrupt", False):
                continue
            pipe._current_timestep = t
            timestep = (t / pipe.scheduler.config.num_train_timesteps).expand(
                latents.shape[0]).to(tdtype)
            hidden = latents.to(tdtype)
            pred = tr(hidden_states=hidden, encoder_hidden_states=embeds, timestep=timestep,
                      position_ids=position_ids, encoder_attention_mask=mask,
                      attention_kwargs=None, return_dict=False)[0]
            if do_cfg:
                neg_pred = tr(hidden_states=hidden, encoder_hidden_states=neg_embeds,
                              timestep=timestep, position_ids=neg_position_ids,
                              encoder_attention_mask=neg_mask, attention_kwargs=None,
                              return_dict=False)[0]
                # Krea 2's convention: guidance_scale is DIRECT (see cz_pipeline._cfg).
                pred = pred + pipe.guidance_scale * (pred - neg_pred)
            latents = pipe.scheduler.step(pred.float(), t, latents, return_dict=False)[0]
            # What is not painted is put back, at the noise level this step landed on.
            latents = torch.where(keep, _known_at(first + i + 1), latents)
            if callable(callback):
                callback(i, len(timesteps))
    pipe._current_timestep = None

    # --- 7. decode ------------------------------------------------------------------
    return E._decode(pipe, latents, height, width)
