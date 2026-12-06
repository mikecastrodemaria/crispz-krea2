"""crispz-krea2 - instruction editing on Krea 2 (PROTOTYPE).

WHY THIS MODULE EXISTS
  diffusers exposes exactly ONE Krea 2 pipeline: Krea2Pipeline, txt2img. Its __call__ takes
  no image parameter at all, so `pipe.load_lora_weights(<an edit LoRA>)` on its own cannot
  edit anything: it loads weights that then never receive a source image. The community
  edit LoRAs (conradlocke/krea2-identity-edit -> identity_edit_v2 / general_edit_v2) do not
  ADD an image input. They LEARN to read a conditioning the sampler has to build, and this
  module builds it.

THE CONDITIONING - two halves, BOTH required (dropping either degrades badly, and silently)
  1. APPEARANCE. The source is VAE-encoded and PREPENDED to the token sequence:
         [ text | ref(s)... | target ]
     Nothing marks the reference tokens: no mask, no flag, no separate timestep. The ONLY
     thing that separates them from the target is the `frame` axis of the RoPE coordinates
     (refs at frame 1..N, target at frame 0). That axis already existed in
     Krea2Pipeline.prepare_position_ids and was always zero -- the LoRA is what learned to
     read frame 1 as "the reference". On the base model frame 1 means nothing, which is why
     cz_pipeline.generate_edit() refuses to run without an edit LoRA loaded.
  2. SEMANTICS. The instruction is encoded THROUGH Qwen3-VL *with* the image in the user
     turn (<|vision_start|><|image_pad|><|vision_end|>), and 12 layers are tapped, exactly
     as the text-only path does. The VAE tokens carry appearance; this carries scene
     semantics ("the man on the left", "the sign in the back"). Krea 2's own text_encoder
     IS a complete Qwen3VLModel, vision tower included (315 of its 713 tensors), which the
     text-only path never touches: the grounded path costs no extra weights.

GEOMETRY IS NOT FREE
  The trainer snaps the reference to the /16 grid, and the reference node pack reproduces
  that arithmetic byte-for-byte, because train/infer geometry has to match: one pixel of
  difference in the source moves the centered offset and shows up as a doubled band at the
  reference edge. _fit_source() mirrors it. Do not "simplify" it.

NOT SUPPORTED HERE
  ref_boost (the reference-fidelity dial) is an additive (L, L) bias on the attention
  logits. Krea2Transformer2DModel only accepts a (B, 1, 1, L) key-padding mask, so a value
  other than 1.0 is REFUSED rather than quietly ignored: ignoring it would hand back an
  image the caller did not ask for.

Geometry and template read from lbouaraba/comfyui-krea2edit v2.0.0 (Apache-2.0); weights
are under the Krea 2 Community License (V2 edit LoRAs: non-commercial).
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from cz_core import _dbg

# Reference placement on the h/w RoPE axes. The frame axis is untouched (refs stay 1..N).
#   aligned: ref token (h, w) sits on target token (h, w)       <- how the LoRAs were trained
#   beside : the ref is shifted right of the target canvas, so there is no h/w overlap; the
#            identity still flows but the layout pin is gone -> a person restages freely
#   bag    : every token of a ref collapses onto one position (the target centre), so
#            attention to it is decided by content alone. Experimental, layout discarded.
REF_POSITIONS = ("aligned", "beside", "bag")
FIT_MODES = ("fit", "crop")

# The training template. The system turn is Krea 2's own (identical to the text-only path,
# so the drop index below stays consistent); the user turn OPENS with the vision block,
# which is what makes the encoder read the image while reading the instruction.
DEFAULT_SYSTEM = (
    "Describe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:"
)
VISION_BLOCK = "<|vision_start|><|image_pad|><|vision_end|>"
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

# Processor for the vision tower. Krea 2's repo ships `tokenizer/` only (the text-only path
# needs nothing else), so the image preprocessor comes from the matching Qwen3-VL release.
# Only its config files are read (a few kB): the WEIGHTS used are Krea's own vision tower.
PROCESSOR_REPO = os.environ.get("KREA2_EDIT_PROCESSOR") or "Qwen/Qwen3-VL-4B-Instruct"

_PROCESSOR = {}


def _system_prefix(system_prompt=""):
    """The template segment that is dropped from the tapped states (system turn + the
    opening of the user turn). Everything after it -- vision tokens included -- is kept."""
    sp = (system_prompt or "").strip() or DEFAULT_SYSTEM
    return f"<|im_start|>system\n{sp}<|im_end|>\n<|im_start|>user\n"


def _get_processor(pipe):
    """A Qwen3VLProcessor pairing Krea 2's OWN tokenizer with a Qwen3-VL image processor.
    Keeping Krea's tokenizer matters: the vocabulary has to be the one the text encoder was
    trained against. Cached per tokenizer instance."""
    key = id(getattr(pipe, "tokenizer", None))
    hit = _PROCESSOR.get(key)
    if hit is not None:
        return hit
    from transformers import AutoProcessor
    # The whole processor is loaded (Qwen3VLProcessor refuses to be built without its video
    # processor), then its tokenizer is swapped for Krea 2's.
    proc = AutoProcessor.from_pretrained(PROCESSOR_REPO)
    proc.tokenizer = pipe.tokenizer
    _PROCESSOR.clear()
    _PROCESSOR[key] = proc
    _dbg(f"krea2 edit: processor from {PROCESSOR_REPO} "
         f"({type(proc.image_processor).__name__}), tokenizer = the pipeline's own")
    return proc


def _cap_longest_side(img, grounding_px):
    """Caps the longest side fed to the VLM. The edit LoRAs trained with 384-768px jitter,
    so 640-768 is in distribution; 0 means native resolution. LOWER makes the instruction
    land harder, HIGHER preserves the likeness better."""
    if not grounding_px:
        return img
    w, h = img.size
    if max(w, h) <= grounding_px:
        return img
    s = grounding_px / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.LANCZOS)


def grounded_embeds(pipe, prompt, images, grounding_px=768, system_prompt="",
                    select_layers=None, picture_labels=False):
    """The SEMANTIC half: the instruction encoded together with the source image(s).

    Returns `(hidden_states, None)`: states shaped `(1, seq, num_text_layers, dim)` like the
    text-only path, and no attention mask (see the note at the end of this function).

    For CFG the negative must be grounded TOO (empty prompt, same images): that is the
    unconditional the LoRAs were trained against. generate_edit() does it for you.

    picture_labels: each vision block is announced by "Picture N: ", the template of the
    LoRAs trained with Ostris' AI-Toolkit (cz_krea2_anypaint). The edit LoRAs of this module
    were trained WITHOUT it: the template is part of what a LoRA learned, never a detail.
    """
    proc = _get_processor(pipe)
    device = pipe._execution_device
    layers = tuple(select_layers if select_layers is not None
                   else pipe.text_encoder_select_layers)

    prefix = _system_prefix(system_prompt)
    imgs = [_cap_longest_side(im, grounding_px) for im in images]
    if picture_labels:
        vision = "".join(f"Picture {i + 1}: {VISION_BLOCK}" for i in range(len(imgs)))
    else:
        vision = VISION_BLOCK * len(imgs)
    text = prefix + vision + (prompt or "") + SUFFIX

    inputs = proc(text=[text], images=imgs or None, padding=True, return_tensors="pt").to(device)
    # position_ids is deliberately NOT passed: Qwen3VLModel computes multimodal mRoPE
    # itself (get_rope_index). The text-only path has to build them by hand only because it
    # pads in the MIDDLE of the template; here nothing is padded, so there is no phase to fix.
    enc_kw = dict(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
        output_hidden_states=True,
    )
    # Recent transformers REFUSE multimodal inputs without mm_token_type_ids (it is what
    # M-RoPE is computed from); older builds neither return nor know it.
    if inputs.get("mm_token_type_ids") is not None:
        enc_kw["mm_token_type_ids"] = inputs["mm_token_type_ids"]
    with torch.no_grad():
        outputs = pipe.text_encoder(**enc_kw)
    hidden = torch.stack([outputs.hidden_states[i] for i in layers], dim=2)

    # Drop the template prefix, keeping the vision tokens: they ARE the grounding.
    drop = len(pipe.tokenizer(prefix, add_special_tokens=False).input_ids)
    mask = inputs["attention_mask"].bool()
    hidden, mask = hidden[:, drop:], mask[:, drop:]
    # Padding would only appear with a batch; keep real tokens so the mask stays honest.
    if not bool(mask.all()):
        keep = mask[0]
        hidden, mask = hidden[:, keep], mask[:, keep]
    _dbg(f"krea2 edit: grounded embeds seq={hidden.shape[1]} (dropped {drop} template tokens), "
         f"{len(imgs)} image(s) @ <={grounding_px or 'native'}px")
    # Every token is valid here (nothing is padded), so NO mask is handed to the transformer.
    # This is not cosmetic: with a mask, scaled_dot_product_attention materialises the full
    # (heads, L, L) matrix, and L doubles with a reference -- 12 GiB per attention call at
    # 832x1216, an instant OOM on 32 GB. Without one it takes the memory-efficient path.
    return hidden.to(pipe.transformer.dtype), None


class Krea2EditAttnProcessor:
    """Krea2AttnProcessor, minus the quadratic memory.

    Krea 2 uses grouped-query attention (48 query heads over 12 key/value heads), and the
    stock processor asks scaled_dot_product_attention for `enable_gqa=True` -- which takes
    torch's MATH path and materialises the whole (heads, L, L) matrix. txt2img survives it;
    a reference DOUBLES L, so memory quadruples: 12 GiB per attention call at 832x1216, an
    instant OOM on a 32 GB card.

    Expanding the key/value heads by hand is the very same computation (it is what
    enable_gqa does internally) but lets SDPA pick its memory-efficient kernel, O(L).
    A masked call is handed back to the stock processor untouched.
    """

    def __init__(self, fallback):
        self.fallback = fallback

    def __call__(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
        if attention_mask is not None:
            return self.fallback(attn, hidden_states, attention_mask, image_rotary_emb)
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
        groups = attn.num_heads // attn.num_kv_heads
        if groups > 1:
            key = key.repeat_interleave(groups, dim=1)
            value = value.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(query, key, value)
        out = out.permute(0, 2, 1, 3).flatten(2, 3)
        return attn.to_out[0](out * torch.sigmoid(gate))


class _edit_attention:
    """Context manager: swaps the memory-efficient processor in for the duration of an
    edit and ALWAYS puts the original ones back (txt2img must find the model unchanged)."""

    def __init__(self, transformer):
        self.transformer, self.saved = transformer, []

    def __enter__(self):
        for m in self.transformer.modules():
            if type(m).__name__ == "Krea2Attention" and m.num_heads != m.num_kv_heads:
                self.saved.append((m, m.processor))
                m.processor = Krea2EditAttnProcessor(m.processor)
        return self

    def __exit__(self, *exc):
        for m, proc in self.saved:
            m.processor = proc
        return False


def _fit_source(img, px_h, px_w, fit_mode="fit"):
    """Pixel-space source preparation, mirroring the trainer's geometry.

    Returns a (1, 3, h, w) float tensor in [0, 1]. Pixel space on purpose: resizing LATENTS
    softens them, so the source is never resized after encoding.

    fit  : resample the source to the TARGET grid density, AR-preserving, no grey canvas.
           Near-matched AR -> a minimal centre crop fills the target exactly (a 1-2 token
           margin is not harmless: target edge columns with no reference correspondence get
           filled by repeating adjacent reference content). Genuine mismatch -> snap to the
           /16 grid exactly as the trainer does, cropping the source so the fitted axis
           lands on that grid at scale `sc` with zero squash.
    crop : centre-crop to the target AR then resize (the v1/v1.1 legacy geometry).
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.uint8)
    t = torch.from_numpy(arr.copy()).permute(2, 0, 1)[None].float() / 255.0
    ih, iw = t.shape[-2:]

    if fit_mode == "crop":
        s = max(px_h / ih, px_w / iw)
        ch, cw = min(ih, int(round(px_h / s))), min(iw, int(round(px_w / s)))
        y0, x0 = (ih - ch) // 2, (iw - cw) // 2
        t = t[..., y0:y0 + ch, x0:x0 + cw]
        return F.interpolate(t, size=(px_h, px_w), mode="bicubic", antialias=True).clamp(0, 1)

    sc = min(px_h / ih, px_w / iw)
    crop_tol = 0.08
    if ih * sc >= px_h * (1 - crop_tol) and iw * sc >= px_w * (1 - crop_tol):
        s = max(px_h / ih, px_w / iw)
        ch, cw = min(ih, int(round(px_h / s))), min(iw, int(round(px_w / s)))
        y0, x0 = (ih - ch) // 2, (iw - cw) // 2
        t = t[..., y0:y0 + ch, x0:x0 + cw]
        nh, nw = px_h, px_w
    else:
        nh = min(max(16, int(ih * sc) // 16 * 16), max(16, px_h // 16 * 16))
        nw = min(max(16, int(iw * sc) // 16 * 16), max(16, px_w // 16 * 16))
        ch, cw = min(ih, max(1, int(round(nh / sc)))), min(iw, max(1, int(round(nw / sc))))
        y0, x0 = (ih - ch) // 2, (iw - cw) // 2
        t = t[..., y0:y0 + ch, x0:x0 + cw]
    return F.interpolate(t, size=(nh, nw), mode="bicubic", antialias=True).clamp(0, 1)


def _vae_encode(pipe, pixels):
    """(1, 3, h, w) in [0, 1] -> the NORMALISED latent the transformer consumes.
    The normalisation is the exact algebraic inverse of Krea2Pipeline's decode."""
    vae = pipe.vae
    device, dtype = pipe._execution_device, vae.dtype
    x = (pixels.to(device=device, dtype=dtype) * 2.0 - 1.0).unsqueeze(2)   # B,C,T=1,H,W
    with torch.no_grad():
        lat = vae.encode(x).latent_dist.mode()
    mean = torch.tensor(vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(
        1, vae.config.z_dim, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(
        1, vae.config.z_dim, 1, 1, 1)
    return ((lat - mean) / std)[:, :, 0]                                    # B,C,h,w


def _grid_ids(frame, gh, gw, off_h=0.0, off_w=0.0, device=None):
    """(gh*gw, 3) rotary coordinates on one frame, stride 1, at a (possibly fractional)
    centred offset. RoPE is continuous, so half-token offsets are exact -- an integer floor
    put odd-gap references 8px off their true centre."""
    ids = torch.zeros(gh, gw, 3, device=device, dtype=torch.float32)
    ids[..., 0] = frame
    ids[..., 1] = (torch.arange(gh, device=device, dtype=torch.float32) + off_h)[:, None]
    ids[..., 2] = (torch.arange(gw, device=device, dtype=torch.float32) + off_w)[None, :]
    return ids.reshape(gh * gw, 3)


def _place(ids, mode, th, tw, x0):
    """Applies a placement mode to one reference's coordinates. Returns (ids, next_x0)."""
    if mode == "aligned":
        return ids, x0
    ids = ids.clone()
    if mode == "beside":
        ids[..., 2] = ids[..., 2] - ids[..., 2].min() + x0
        return ids, float(ids[..., 2].max()) + 1.0
    if mode == "bag":
        ids[..., 1] = (th - 1) / 2.0
        ids[..., 2] = (tw - 1) / 2.0
        return ids, x0
    raise ValueError(f"unknown ref position {mode!r} (expected one of {REF_POSITIONS})")


def _pack(pipe, latent):
    """(B, C, h, w) latent -> (B, (h/p)*(w/p), C*p*p) tokens, and the token grid."""
    p = pipe.patch_size
    b, c, h, w = latent.shape
    if h % p or w % p:
        raise ValueError(f"latent {h}x{w} is not divisible by the patch size {p}: "
                         f"the source geometry did not land on the /16 grid")
    return pipe._pack_latents(latent, b, c, h, w), (h // p, w // p)


def _denoise(pipe, timesteps, latents, refs, srclen, embeds, mask, neg_embeds, neg_mask,
             position_ids, neg_position_ids, do_cfg, callback):
    """The sampling loop. The references are CLEAN and constant: they are re-prepended at
    every step and only the target slice of the velocity is kept and stepped."""
    with torch.no_grad():
        for i, t in enumerate(timesteps):
            if getattr(pipe, "interrupt", False):
                continue
            pipe._current_timestep = t
            timestep = (t / pipe.scheduler.config.num_train_timesteps).expand(
                latents.shape[0]).to(latents.dtype)
            hidden = torch.cat([refs, latents], dim=1) if refs is not None else latents

            noise_pred = pipe.transformer(
                hidden_states=hidden, encoder_hidden_states=embeds, timestep=timestep,
                position_ids=position_ids, encoder_attention_mask=mask,
                attention_kwargs=None, return_dict=False)[0][:, srclen:]
            if do_cfg:
                neg_pred = pipe.transformer(
                    hidden_states=hidden, encoder_hidden_states=neg_embeds, timestep=timestep,
                    position_ids=neg_position_ids, encoder_attention_mask=neg_mask,
                    attention_kwargs=None, return_dict=False)[0][:, srclen:]
                # Krea 2's convention: guidance_scale is DIRECT (see cz_pipeline._cfg).
                noise_pred = noise_pred + pipe.guidance_scale * (noise_pred - neg_pred)

            latents = pipe.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            if callable(callback):
                callback(i, len(timesteps))
    return latents


def generate_edit(pipe, images, prompt, width, height, steps, generator,
                  guidance_scale=0.0, negative_prompt="", ref_positions=None,
                  fit_mode="fit", grounding_px=768, system_prompt="", ref_boost=1.0,
                  callback=None):
    """Krea 2 instruction editing. Returns a PIL image.

    `images`: one source, or two as [scene, subject] -- the order the multi-reference
    workflows were trained in; the LAST reference is the subject by that convention, which
    is why `ref_positions` applies its last entry to it.

    An edit LoRA has to be loaded on `pipe` already (cz_pipeline.generate_edit checks it).
    `ref_boost` must stay 1.0 -- see the module docstring.
    """
    if float(ref_boost) != 1.0:
        raise NotImplementedError(
            "ref_boost is not supported on the diffusers path: it is an additive (L, L) "
            "attention-logit bias and Krea2Transformer2DModel only accepts a key-padding "
            "mask. Leave it at 1.0 (refusing rather than silently ignoring it).")

    imgs = [im.convert("RGB") for im in
            (images if isinstance(images, (list, tuple)) else [images]) if im is not None]
    if not imgs:
        raise ValueError("Instruction editing needs at least one source image.")
    if len(imgs) > 2:
        raise ValueError(f"At most two references ([scene, subject]); got {len(imgs)}.")

    fit_mode = (fit_mode or "fit").strip().lower()
    if fit_mode not in FIT_MODES:
        raise ValueError(f"fit_mode must be one of {FIT_MODES}, got {fit_mode!r}")
    if ref_positions is None:
        modes = ["aligned"] * len(imgs)
    elif isinstance(ref_positions, str):
        modes = [ref_positions.strip().lower()] * len(imgs)
    else:
        modes = [str(m).strip().lower() for m in ref_positions]
        if len(modes) != len(imgs):
            raise ValueError(f"ref_positions has {len(modes)} entries for {len(imgs)} image(s)")

    device = pipe._execution_device
    pipe._guidance_scale = float(guidance_scale)
    pipe._attention_kwargs = None
    pipe._current_timestep = None
    pipe._interrupt = False
    do_cfg = pipe.do_classifier_free_guidance

    # --- 1. semantics: the instruction, grounded on the source(s) -------------------
    embeds, mask = grounded_embeds(pipe, prompt, imgs, grounding_px, system_prompt)
    neg_embeds = neg_mask = None
    if do_cfg:
        # The trained unconditional: empty prompt, SAME images. A text-only negative would
        # not match what the LoRA saw at training time.
        neg_embeds, neg_mask = grounded_embeds(pipe, negative_prompt or "", imgs,
                                               grounding_px, system_prompt)

    # --- 2. appearance: the source(s) as clean in-context tokens --------------------
    ref_tokens, ref_grids = [], []
    for im in imgs:
        pixels = _fit_source(im, height, width, fit_mode)
        tok, grid = _pack(pipe, _vae_encode(pipe, pixels).to(pipe.transformer.dtype))
        ref_tokens.append(tok)
        ref_grids.append(grid)
    _dbg(f"krea2 edit: ref grids {ref_grids} fit={fit_mode} placement={modes}")

    # --- 3. the noisy target --------------------------------------------------------
    num_channels_latents = pipe.transformer.config.in_channels // (pipe.patch_size ** 2)
    latents = pipe.prepare_latents(1, num_channels_latents, height, width,
                                   pipe.transformer.dtype, device, generator, None)
    th = height // (pipe.vae_scale_factor * pipe.patch_size)
    tw = width // (pipe.vae_scale_factor * pipe.patch_size)

    # --- 4. coordinates: text @ 0, refs @ frames 1..N, target @ frame 0 -------------
    ids, x0 = [], float(tw)
    for i, (gh, gw) in enumerate(ref_grids):
        off_h, off_w = max(0.0, (th - gh) / 2), max(0.0, (tw - gw) / 2)
        rid = _grid_ids(i + 1, gh, gw, off_h, off_w, device)
        rid, x0 = _place(rid, modes[i], th, tw, x0)
        ids.append(rid)
    image_ids = torch.cat(ids + [_grid_ids(0, th, tw, device=device)], dim=0)

    def _with_text(n):
        return torch.cat([torch.zeros(n, 3, device=device, dtype=torch.float32), image_ids])

    position_ids = _with_text(embeds.shape[1])
    # The negative is a DIFFERENT prompt, hence a different text length: it needs its own
    # coordinates (nothing is padded to a common length on this path).
    neg_position_ids = _with_text(neg_embeds.shape[1]) if do_cfg else None

    # --- 5. timesteps: identical to the txt2img path --------------------------------
    from diffusers.pipelines.krea2.pipeline_krea2 import calculate_shift, retrieve_timesteps
    sigmas = np.linspace(1.0, 1 / steps, steps)
    if pipe.config.is_distilled:
        mu = 1.15
    else:
        mu = calculate_shift(
            latents.shape[1],
            pipe.scheduler.config.get("base_image_seq_len", 256),
            pipe.scheduler.config.get("max_image_seq_len", 6400),
            pipe.scheduler.config.get("base_shift", 0.5),
            pipe.scheduler.config.get("max_shift", 1.15),
        )
    timesteps, steps = retrieve_timesteps(pipe.scheduler, steps, device, sigmas=sigmas, mu=mu)
    pipe.scheduler.set_begin_index(0)

    # --- 6. denoise. The references are CLEAN and constant: they are re-prepended at
    #        every step and only the target slice of the velocity is kept. -----------
    refs = torch.cat(ref_tokens, dim=1) if ref_tokens else None
    srclen = refs.shape[1] if refs is not None else 0
    ctx = _edit_attention(pipe.transformer)
    ctx.__enter__()
    try:
        latents = _denoise(pipe, timesteps, latents, refs, srclen, embeds, mask, neg_embeds,
                           neg_mask, position_ids, neg_position_ids, do_cfg, callback)
    finally:
        ctx.__exit__()
    pipe._current_timestep = None

    # --- 7. decode ------------------------------------------------------------------
    return _decode(pipe, latents, height, width)


def _decode(pipe, latents, height, width):
    """Packed target tokens -> a PIL image (the inverse of _vae_encode + _pack)."""
    lat = pipe._unpack_latents(latents, height, width).to(pipe.vae.dtype)
    mean = torch.tensor(pipe.vae.config.latents_mean, device=lat.device, dtype=lat.dtype).view(
        1, pipe.vae.config.z_dim, 1, 1, 1)
    std = torch.tensor(pipe.vae.config.latents_std, device=lat.device, dtype=lat.dtype).view(
        1, pipe.vae.config.z_dim, 1, 1, 1)
    with torch.no_grad():
        image = pipe.vae.decode(lat * std + mean, return_dict=False)[0][:, :, 0]
    out = pipe.image_processor.postprocess(image, output_type="pil")[0]
    pipe.maybe_free_model_hooks()
    return out
