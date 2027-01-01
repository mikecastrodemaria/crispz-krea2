# Changelog

All notable changes to crispz-krea2. One versioned entry per feature.
The app version lives in `cz_core.py` (`APP_VERSION`) and is shown in the browser tab title.

## Unreleased — Asset Browser: a direct link, a live index

- **Opening the Asset Browser is a plain static link** (the Fooocus2026 behavior). With
  `asset_browser.enabled`, the per-image hook keeps the day manifests and `days.json`
  current, so the link rendered at boot opens the SPA with no server round-trip — and
  opening no longer launches a full rescan of the output folder. The full reindex now
  runs only when the index is missing (a one-off backfill on the first boot after
  enabling, in the background) or when the hook is off; "Rebuild ALL thumbnails
  (force)" still forces it.

## Unreleased — torch 2.10 (cu128) in the lock

- **`requirements-lock.txt` moves to torch 2.10.0, torchvision 0.25.0 and torchaudio 2.10.0**,
  all `+cu128`. It closes the high severity alert GHSA-63cw-57p8-fm3p (code execution through an
  untrusted checkpoint file). Compared with 2.8 on an RTX 5090: txt2img, a LoRA and an edit give
  equivalent images, not pixel-identical at a fixed seed, with the same VRAM. The time is the
  same.
- An existing install keeps its torch until its dependencies are updated.

## Unreleased — OOM cascade on the emergency offload switch fixed (ported from crispz-zimage)

- When the VRAM guard fired mid-render and switched offload 'none' -> 'model', the old
  pipeline could stay pinned and the reload stacked a second copy next to it -> OOM. In
  CPython a pipe passed as an ARGUMENT stays referenced by the caller's frame and by the
  `_gpu_serial` wrapper's `*args` for the whole call, so no callee-side cleanup could
  release it. `_refine_whole` and `_refine_tiled` now take no pipe argument: each
  attempt/tile fetches the current one itself via `get_pipe("img2img")` (a dict hit when
  nothing changed). The detailer and the A/B tool follow; a regression test pins the
  signatures.
- Wedged-context hardening: after a hard "CUDA error: out of memory" (the raw driver
  form) every CUDA call fails, `torch.cuda.empty_cache()` included - `free_vram` and
  `retry_on_oom` now treat freeing as best-effort, and the second hard failure raises a
  clear "restart crispz-krea2" message naming the likely cause.
- OOM diagnostics: the "another process is using X GB of VRAM" warning now also fires the
  moment an OOM is caught, not only before a pipeline load - a process that grabs the GPU
  mid-session (another crispz instance, ComfyUI, Ollama) was invisible. Where the
  `gpu_busy_warn_gb` guard was missing, it arrives with this port.

## Unreleased — Vision Mix: a real merge (no more "image 1, image 2") + ✎ directives

- **Compose instruction hardened** (2026-12-24, whole family): the default now tells
  the LLM to describe ONE unified scene and forbids citing the numbered references
  ("image 1", "the second photo"); one lighting, one palette, one style. Still
  overridable with `ollama_compose_prompt` in config.txt (an old legacy copy of the
  sample is detected and ignored).
- **Anti-leak retry**: if the merged prompt still cites the numbered references, ONE
  corrective retry asks the model to rewrite it as a single scene (the retry is kept
  only if it is clean).
- **✎ Mix directives** (one call, never saved), like Improve's panel: steer the merge
  ("the person from image 1 wears the outfit from image 2, image 3 is only the
  background") with the "Mix with these directives" button; the plain Vision Mix
  buttons keep their one-click behaviour. The composed prompt lands in the prompt box,
  so "Improve prompt" can still rewrite it afterwards.

## Unreleased — Click-to-zoom lightbox on the render

- **Click-to-zoom lightbox** (2026-12-23, whole family): the render always showed
  scaled-to-fit; our CSS put a zoom-in cursor on it, but the click did nothing, in the
  base view as in the native fullscreen — the Gradio gallery never zooms. Clicking the
  preview image now opens a lightbox (fit to screen); a second click zooms to 1:1,
  scrolled to the clicked point; Esc, the backdrop or the X close it. Thumbnails keep
  their native click (select into the preview).


## Unreleased: the Input mode follows the tab that is open (ported from crispz-moss)

The radio sat in the left column and silently decided what the main **Generate** button
did, duplicating the tabs right under it: being in the **Edit (references)** tab and
having to tell a radio that you mean an edit is asking the same question twice.
crispz-moss settled this on 23/12/2026 (`fcc0c5f`, also in flux3, ideogram, klein and
qwen-edit); this fork had kept the old radio.

- `input_tabs.select` -> `_ui_input_tab_mode`: the **Edit (references)** tab open means an
  edit run, any other tab means Upscale / img2img. One handler on the tab group, not one
  per tab.
- The radio is `visible=False`, **not** removed: `_ui_generate` routes on it, the job
  queue snapshots it (`_Q_IDX["input_mode"]`) and the X/Y/Z grids tell an edit cell apart
  by it.
- `IMG2IMG_MODE` joins `REF_MODE` as a named constant, same name as in the other forks.
- This also closes a real hole in **Vision Mix**. It blends its own references into ONE
  prompt and then runs a Generate over the same `_gen_inputs`, and its tab only exists
  while Input Image is ticked. The mode left on the edit value after an edit turned
  *Vision Mix & Generate* into an edit of Ref 1 instead of a generation from the prompt it
  had just written, and with Ref 1 empty it raised "add at least one reference image" from
  a tab that carries its own references. Opening the tab now sets the mode.
- `tools/check_gen_inputs.py` walks **every** `_force_*_mode` helper, not just the Edit
  one, and fails on any that writes a position which is neither `use_input` nor
  `input_mode`.

Tests in `tests/test_input_mode.py` (6 cases, no GPU). One of them pins the two paths
together: the value the Edit button forces and the value the tab returns must be the same.

## Unreleased: the Asset Browser's viewer zooms to 1:1

The grid cells have always carried a `zoom-in` cursor, and the viewer behind them only
ever showed the image scaled to fit (`max-height:96vh; object-fit:contain`). On a
2000x2000 render the cursor promised a zoom that never came: the same gap the render
gallery's lightbox closed, left open one tab away.

- Clicking the image in the viewer toggles **fit <-> 1:1**, and the box scrolls. The
  clicked point is kept in view, so zooming into a face lands on the face.
- **Escape** deflates the zoom first and closes on the second press. The arrows and
  `open()` reset it, so navigating never lands zoomed on the next image.
- The zoomed image is centred with `margin:auto` and the flex centring is dropped: a
  flex-centred child that overflows puts its own top and left out of reach of the
  scrollbars.
- The click stops propagating, or the viewer's backdrop handler would close it instead of
  zooming.

`index.html` is rewritten on every opening of the Asset Browser, so reopening it is enough
to pick this up.

Tests in `tests/test_asset_browser_zoom.py` (6 cases, no browser, no dependency:
`cz_assets` imports nothing, so the SPA's own source is read as a string). Each case
stands for one of the traps above.


## Unreleased: the Edit (references) run can be stacked in the job queue

`_ui_edit_generate` is `_ui_generate` with use_input and input_mode forced by POSITION in
`_gen_inputs`, so an edit is not a job kind of its own: `+ Queue (edit)` freezes the same
snapshot with the same two positions forced, and `_ui_queue_run` replays it as it stands.
`queue.json` keeps its format, a queue saved before this still loads.

- **`+ Queue (edit)`** sits under Edit in the **Edit (references)** tab. Created only when
  `job_queue.enabled` is on (the zero-cost contract of the feature).
- Both paths force the mode through one helper, `_force_edit_mode`. The two positions used
  to be inlined twice: a queued edit that lost them runs as a txt2img, which is a plausible
  image, no exception, nothing in the log.
- The queue label reads `edit` instead of `img2img` (`_Q_IDX` gains `input_mode`).
- The references already survived a restart and still do: `_q_json_ready` walks the
  snapshot and writes Ref 1-4 to `cache/queue_assets`.
- The model state already carried `edit_loras`, `edit_ref_position` and
  `edit_size_from_settings`, so three edits with three presets queue together, each
  restoring its own.

Tests in `tests/test_queue_edit.py` (8 cases, no GPU, no render): the first pins the forced
positions to `_Q_IDX`, so a component inserted into `_gen_inputs` fails there instead of
producing a wrong render. `tools/check_gen_inputs.py` generalises that guard to the
whole positional contract (`_gen_inputs` against `_ui_generate`'s arity, every `_Q_IDX`
entry, `_Q_HISTORY_IDX`, the Edit positions) and runs in the fast CI stage, with no torch:
insert a component without its parameter and every value after it is silently passed to the
wrong one.


## Unreleased — Inpaint / Outpaint / Reframe on Krea 2 (AnyPaint LoRA)

diffusers has no `Krea2InpaintPipeline`, so the Inpaint / Outpaint tab was hidden.
[yijunwang2/krea2-anypaint](https://huggingface.co/yijunwang2/krea2-anypaint) is a
rank-32 LoRA that repaints a masked area, given a conditioning the sampler has to build.
`cz_krea2_anypaint.py` builds it on the stock pipeline (the repo's `pipeline.py` is not
executed): the masked canvas as a ≤ 384 px reference whose per-block keys/values are
computed once at t = 0 and appended to every attention (`kv_cache`), the same image
grounding the prompt in Qwen3-VL behind a "Picture 1:" label, and the kept tokens put
back from the source after each step.

- The **Inpaint / Outpaint** tab is back: Brush, Expand sides, Reframe-Contain. Also
  `--inpaint-mask`, `--expand`, `--reframe --reframe-fit contain`, the **Extend
  (outpaint)** force-ratio mode and the protocol op `inpaint`
  (`caps.supports.inpaint` is now true).
- The LoRA (229 MB, Krea 2 Community License) is fetched on first use, applied hot for
  the call on top of the user's slots, and swapped back out by the next render. Edit
  LoRAs sit out for the call.
- Brush works on a crop around the mask (context = half the mask's size, 96 px at
  least), enlarged to ~0.6 MP when small, and pastes it back with a feathered join.
- **Harmonize** (an img2img pass) stays hidden: Krea 2 still has no img2img.

Tests in `tests/test_anypaint.py` (a tiny random `Krea2Transformer2DModel`, no GPU).


## Unreleased — Krea 2 Turbo renders in 3 steps (step-distill LoRA)

[lvladikov/Krea2-Turbo-Distill-3step-LoRA](https://huggingface.co/lvladikov/Krea2-Turbo-Distill-3step-LoRA)
is a rank-64 LoRA distilled from the Turbo's 8-step trajectories: 3 steps instead of 8,
guidance 0.0, strength 1.0, Turbo base only. It already loaded through a slot (its
`.alpha` keys are folded like any Krea 2 LoRA), but nothing set the steps, nothing
fetched the file, and nothing said when it was used at the Turbo's 8 steps.

- Performance preset **"Turbo 3 steps (distill LoRA)"**: 3 steps, guidance 0.0, the LoRA
  in slot 1 at 1.0, slots 2+ kept (a style LoRA on top at 4-6 steps is a normal use). A
  matching ⭐ preset `Krea-2-Turbo-3step` ships in `presets/`.
- **`owner/repo:file`** is accepted wherever a LoRA name is (`default_loras`,
  `performance_presets`, `presets/*.json`, `--lora`) and fetched from the Hugging Face Hub
  into `loras_dir` on first use (`cz_pipeline.ensure_lora`). A failed download empties the
  slot with the reason in the log; the preset's steps/guidance still apply.
- A registry of step-distill LoRAs (`cz_pipeline.STEP_LORAS`, matched on the file-name
  prefix so the `_comfyui` twin and re-uploads count): with one active, a render at more
  than 6 steps, with guidance on, or on a Raw base logs a WARNING naming the preset to
  pick. The render is never blocked.
- `config-sample.txt`'s `performance_presets` now shows the Krea 2 presets (the Z-Image
  Lightning / 24 / 40-step leftovers are gone).

Tests in `tests/test_step_lora.py` (no GPU, no network).

## 1.17.1 — 2026-12-05 — `czp edit`: the CLI protocol runs the Edit (references) path

- **`czp edit` and refs in the family CLI protocol** (2026-12-05): the protocol's `edit`
  op, and `refs` on `gen`, now run the Edit (references) tab's path instead of answering
  "not supported". `spec.input` + an instruction, an optional second image as the subject
  (`max_refs` 2), an edit preset named in `spec.loras` (`caps.edit_loras` lists them, with
  `downloaded`), applied for that call only. `caps.supports.edit` / `.refs` are true once
  an edit LoRA is on disk; without one `edit` is refused with exit 3, and a protocol call
  never starts a download. A spec carrying `width` and `height` renders at that size
  (`generate_omni(honor_size=True)`), otherwise at the input's own. Checked with the real
  weights (`czp edit --local`, General edit v2, 1024x1024).

## 1.17.0 — 2026-12-05 — Release: Edit (references) tab, Civitai single-file checkpoints, LoRA robustness, text-encoder swap

Consolidates everything since **1.16.0** (50 entries, details in the sections below).
The headline is **instruction editing**: the **Edit (references)** tab edits an image
from a prompt through the community Krea 2 edit LoRAs. Also in this release: Civitai
**single-file checkpoints** (bf16 / FP8 / INT8 / GGUF) loaded through the app's own
conversion, with a quantization cache; **LoRA loading that says why** when a file is
refused, plus LoKr and DoRA support and the LoRA library outside the app folder; the
**text-encoder swap**; **AI provenance** (C2PA reading, TrustMark watermark);
`{a|b|c}` **variants** in every prompt; a **persistent job queue** with a soft pause;
CPU offload on `auto` (a boot VRAM test picks the mode); **Upscale after generate**;
third-party **style catalogs** imported as native styles and wildcards; metadata that
names the input image and what really ran; and the app's messages in English.

### Edit (references) tab

- **Instruction editing in the UI** (2026-12-05): the **Edit (references)** tab of
  crispz-moss comes to Krea 2. Ref 1 + an instruction prompt -> an edited image, through
  the community Krea 2 edit LoRAs (`conradlocke/krea2-identity-edit`) and the
  conditioning `cz_krea2_edit` builds for them. Two presets, *Identity edit v2* and
  *General edit v2* (new `cz_edit_loras` registry, the family's shape): fetched from
  Hugging Face on first use, or used in place when the file is already in a LoRA folder.
  The edit LoRA is applied for the edit only and swapped back out on the next txt2img.
  Options: reference placement (aligned keeps pose and framing, beside frees them),
  output size from Ref 1 or from Settings, an optional Ref 2 (a subject placed into
  Ref 1). Image number, Upscale after generate, the job queue and the metadata follow.
  New config keys: `edit_ref_position`, `edit_size_from_settings`, `edit_max_edge`,
  `edit_loras_dir`, `edit_loras`. `CAPABILITIES['edit']` is the switch;
  `CAPABILITIES['omni']` stays false (no native Omni model) and the family CLI protocol
  (`czp edit`) is not wired to it yet.

### Third-party style catalogs as native styles and wildcards

- `tools/omniforge_import.py` converts a ComfyUI style pack (OmniForge Krea2 MegaStyles)
  into the two systems the app already has: style JSON files for the picker and
  wildcard files for the prompt. The custom node is never needed at runtime. The
  generated catalogs are not versioned (the pack's licence forbids redistribution):
  only the importer is. Credit the pack's author for anything published from it.
- Style hover previews work for imported styles: the sample file name is now sanitized
  (`:` and `&` in a style name made the file impossible on Windows); the legacy name is
  still tried first. `tools/style_thumbs.py` renders the previews, `tools/style_sheet.py`
  assembles a contact sheet.

### Performance presets and config.txt

- **Extra folder lists on Linux** (2026-11-07, whole family): `loras_extra_dirs` and the
  other 'a;b' folder lists were split on os.pathsep blindly, so on Linux (the CI) a
  Windows path in a shared preferences.json broke on its drive colon ('X:/a;Y:/b' into
  'X', '/a', 'Y', '/b'; `test_lora_extra_dirs` was red on the CI of crispz-krea2 and
  crispz-studio). One rule now, `cz_core.split_dir_spec`, used by cz_pipeline,
  cz_civitai_batch, cz_edit_loras and cz_protocol: ';' and the POSIX ':' separate, a
  drive colon never does.
- **CivitAI consensus at 0 steps** (2026-11-07, whole family): CivitAI publishes
  `steps: 0` / `cfgScale: 0` for images without the value; the median kept them and a
  sidecar could carry steps 0, which selecting the checkpoint or "Apply CivitAI
  recommended settings" pushed into the steps slider (minimum 2): Gradio then refused
  every click ("Value 0 is less than minimum value 2", seen in crispz-moss). The median
  ignores zeros, and `cz_ui._sane_reco` keeps a sidecar's steps / CFG inside the sliders'
  bounds (zero = ignored, above the maximum = clamped, said in the log).
- A `performance_presets` list copied into config.txt used to replace the app's list
  entirely, hiding every preset added since (seen on crispz-moss, 2026-11-07, fixed
  across the family). Now the config's entries come first (they win on a name) and the
  app's missing presets are appended, said in the log at start;
  `performance_presets_merge: false` keeps the config's list alone.
- The built-in list in `cz_ui.py` is the sample's Krea 2 list (Turbo 8 steps, Turbo 3 steps
  with the distill LoRA, Quality 20, Base CFG 28), so a config.txt without
  `performance_presets` and one with an old list both show the 3-step preset.

### The LoRA library can live outside the app folder

`loras_dir` was the only folder the app ever looked in. A library shared with ComfyUI or
Forge — the normal setup — meant moving it or keeping a second copy.

`loras_extra_dirs` (config, preferences, or the env var `LORAS_EXTRA_DIRS` as 'a;b') is
merged with `loras_dir` into a single list, and everything reads that list: the slots,
the listing, the Asset Browser catalogue and the CivitAI enrichment. On a duplicate file
name the main folder wins, so a LoRA of your own is never shadowed by one from a shared
library. Models > LoRA carries the field, applied live and persisted.

Ported from crispz-klein. Tests in `tests/test_lora_extra_dirs.py`.

### A card that refuses an offload mode no longer ends in a traceback

In offload `none` the whole model is copied onto the card at once. With a big model that
can fail in the DRIVER rather than in torch's allocator — `CUDA error: out of memory`, or
the opaque `CUDA error: unknown error` — and the answer was a raw traceback with nothing
to act on.

The placement now walks DOWN the offload ladder, each mode needing less VRAM than the one
before: `none` → `model` (one model at a time on the card) → `sequential` (one layer at a
time). The log says which mode worked and which setting to change to go straight there
next time. When every mode fails, the FIRST error is re-raised — the one describing the
mode that was actually asked for, not the fallback's.

Tests in `tests/test_offload_fallback.py`.

### CivitAI finds the checkpoints kept outside the app folder

🔎 Fetch from CivitAI answered `model file not found` for every checkpoint of the
extra folder, while the Asset Browser listed it perfectly well. Found on crispz-klein,
ported here.

The catalogue scans the main folder **and** the extra one (`checkpoints_extra_dir`), but
the per-model button joined the relative path to `CHECKPOINTS_DIR` alone. It now goes
through `resolve_checkpoint`, the same resolution the rest of the app uses, and
🔄 Fetch all missing is given the live folder list rather than the main folder.

`resolve_dirs` is aligned with crispz-klein at the same time: it returns a LIST of LoRA
folders and reads `loras_extra_dirs`, so the setting would be honoured the day this fork
gains it (it has none today — one LoRA folder, period). `--loras-dir` /
`--checkpoints-dir` now scan that folder only.

Tests in `tests/test_civitai_extra_dirs.py`, plus two in `tests/test_civitai_batch.py`.

### The dropdown popup: `spellcheck` was only half of it

`spellcheck="false"` went in and the bar of word candidates ("Latin / latine / latins")
kept appearing over the open LoRA list. Measured on the running app, the field reported
`spellcheck === false` **and** `writingSuggestions === "true"`: they are two separate
browser features. The underline and the right-click list are spellcheck; the floating
candidate bar is **`writingsuggestions`**, a newer attribute Chrome and Edge honour on
their own. Both are now set on the dropdown inputs.

Set per field rather than on `<body>` — the attribute inherits, and the prompt
`<textarea>`s keep both features, which is what you want on prose. Verified live: 11/11
dropdowns off on both, 18/18 textareas untouched, and a dropdown Gradio remounts gets both
within a tick.

### A long load no longer kills the progress bar for good

**The symptom.** Loading a new Krea 2 checkpoint (a 13 GB single file, ~400 s for the
one-off conversion) ended in a wall of Gradio/Starlette traceback — `404` on the SSE
stream, `RuntimeError: Caught handled exception, but response already started.`, and
`KeyError` in `Queue.start_progress_updates` — while the render itself carried on and
finished.

**What actually breaks.** `gradio.queueing.Queue.send_message` reads
`pending_messages_per_session[event.session_hash]` with no guard, and `routes.py` deletes
that entry the moment a session's SSE stream ends. A blocking event easily outlives the tab
that started it: a reload, a dropped stream, seven minutes of patience. The push then
raises `KeyError` inside `start_progress_updates` — and that coroutine is a **single
long-lived asyncio task**. It dies for good: no progress is sent again, for *any* session,
until the app is restarted. The event keeps running, which is why the image lands in the
output folder while the UI sits frozen.

**The fix.** `send_message` is patched to drop an update whose session is gone instead of
raising, so the task survives and the bar works again as soon as the browser reconnects.
Same approach as the existing `_disable_brotli` patch — the symbol is replaced, the
behaviour is otherwise untouched, and it is idempotent. A test fails loudly if upstream
changes that function, so the patch does not quietly become dead weight.

### Asset Browser: delete really deletes

**The bug.** `delete_asset(rel)` resolved the file against `DEFAULT_OUTPUT_DIR` — the
folder from `config.txt` — while the Asset Browser opens on the folder the **UI** currently
points at. As soon as those differed the endpoint answered `not found`… and the SPA removed
the card anyway, without ever reading the answer. The image looked deleted and was back on
the next refresh.

**The fix.** The SPA is served from *inside* the folder it shows
(`/gradio_api/file=<output folder>/index.html`), so it reads that folder off its own URL
and sends it with the delete; `delete_asset` resolves against it. And it now **checks the
answer**: a failure raises an alert instead of quietly dropping the card.

Because that folder comes from the page, only one the app itself opened the browser for is
accepted (`register_output_dir`, called where the runtime path is already allow-listed);
the configured folder is registered at import so the common case needs nothing. A path
climbing out of the folder was already refused and still is.

### LoRA: every file in the folder now loads, or says why not

Three more shapes diffusers' Krea 2 converter cannot read, on top of the alphas (below).
It walks the keys matching `\.lora_[AB]\.weight$`, maps them and pops them; anything else
survives the conversion and dies on `state_dict should be empty at this point`.

- the **`lora_down`/`lora_up` form**, which it never matches → renamed to `lora_A`/`lora_B`.
  When the modules already carry their **diffusers names** under the non-diffusers
  `diffusion_model.` prefix, the prefix becomes `transformer.` and the file is in its final
  form, skipping the conversion; with the trainer names (`blocks.N.attn.wq`) the prefix has
  to stay, or the converter can no longer map `wq` → `to_q`.
- the **`.diff` / `.diff_b` keys** (LyCORIS direct weight/bias deltas): not a LoRA pair,
  nothing in the peft path can apply them, and leaving them in fails the whole file. They
  are dropped, and the log says how many.
- **3 Z-Image LoRAs** sitting in the Krea 2 folder. Nothing to repair there: their blocks
  (`layers.N.attention.to_q`, `adaLN_modulation`) have no counterpart in Krea 2.
  `foreign_lora_reason` recognises them from the header alone and skips them with a line
  saying what the file is — instead of a failed hot-swap and a **full model reload on every
  render** while the slot stayed selected.

Swept over the whole folder: **496 files → 479 convert, 14 LoKr on their own merge path, 3
refused with a reason, 0 unexplained failures.**

### LoRA: the Krea 2 trainers' alphas no longer block the load

diffusers' Krea 2 converter walks the `.lora_A`/`.lora_B` keys, maps them
(`wq/wk/wv/wo/gate` → `to_q/to_k/to_v/to_out.0/to_gate`) and pops them — but it never pops
the `.alpha` keys, and never applies them either. Any LoRA carrying alphas therefore died
at the end of the conversion on `state_dict should be empty at this point but has
...attn.gate.alpha`. The alphas are now folded into the up weights before the load, which
removes the orphan keys **and** restores the scaling the converter was dropping (with no
`.alpha` left, diffusers sets `lora_alpha = rank`, i.e. a runtime scale of 1.0).

Measured on the whole folder: 6 files of 496 unblocked. A file diffusers already handles
keeps the untouched folder + `weight_name` route, and a LoKr is never claimed by this path
— those go through `_apply_lokrs_to`. Two gaps are left untouched because they are other
bugs: 14 LoKr files (handled by the app's own merge path, not by diffusers) and 1 file in
the `lora_down`/`lora_up` form, which that converter does not read at all.


### LoRA: a meta parameter no longer poisons every later load

A LoRA load can leave parameters on the `meta` device. One is terminal: `pipe.to(DEVICE)`
raises `Cannot copy out of meta tensor; no data!`, and peft builds each adapter on the
device of the layer it wraps, so every later LoRA inherits it and loops on *"copying from a
non-meta parameter ... which is a no-op"*. `_meta_params` now checks the transformer
**before** any `.to(DEVICE)`: a cached pipe is reloaded from disk, a fresh one is reloaded
without any adapter (and without reusing the transformer override, which is where the meta
parameter lives), so the render runs LoRA-free rather than not at all. The hot-swap
fallback also wipes the half-injected adapters instead of leaving them for the next load to
reuse under the same `cz_lora_i` names.

### UI: no more spell-check popup over the dropdowns

A Gradio dropdown is an `<input role="listbox">` holding the current value — here a file
name. The browser spell-checked it and dropped its suggestion bar straight over the open
LoRA list. The injected JS now sets `spellcheck="false"` (plus `autocorrect`,
`autocapitalize` and `autocomplete` off) on those inputs, on load and through a
`MutationObserver` for the ones Gradio mounts later or rebuilds when their choices change.

`role="listbox"` matches the closed lists and nothing else in this UI: the prompts are
`<textarea>`s and keep their spell-check. The debounce uses `setTimeout` and not
`requestAnimationFrame`, which is paused while the tab is hidden.
### The app's own messages are in English

Part of what the app printed was still French, inside an otherwise English interface:
the two out-of-VRAM panels in the UI, the `[VRAM]` peak report, the time-log warning,
a handful of pipeline log lines (sampler fallback, offload, auto-tiling, guidance),
and every line of `_hw_check.py` (the boot hardware report), `_update_check.py` (the
GitHub update proposal and the `update.bat` / `update.sh` guard) and `cli_interactive.py`.
All of it reads English now, same wording otherwise. The interactive CLI shows `[Y/n]`
and still takes `o` / `oui` as yes.

Two contracts changed with it: `--report-vram` prints
`[VRAM] peak allocated: X.XX GB | peak reserved: Y.YY GB` (was `pic alloue ... Go`), so a
script parsing that line needs updating, and `_update_check.py`'s `why` field is English
(the exit codes 0 / 10 / 11 are untouched — the launchers only read those).

The launchers speak English as well: `boot_check.bat`, `install.bat` / `install.sh`,
`update.bat` / `update.sh`, `run.bat` / `run.sh`, `cli.sh`, including the python
one-liners they carry (the model count, the new-config-keys notice). The boot update
prompt is now `choice /C YN` — **Y** updates, and **N** is still the default after
20 s, so an unattended boot behaves exactly as before.

The code comments went the same way, and that pass is done too: `cz_protocol.py` first
(the family's public contract), then `cz_pipeline.py` and `cz_ui.py`, the `REM` / `#`
comments of every launcher, the six modules that come next by size (`cz_face.py`,
`cz_cli.py`, `cz_assetbrowser.py`, `cz_core.py`, `cz_ollama.py`, `cz_detailer.py`), the
smaller modules with the `tools/` scripts, and the tests. Two test files are left in
French on purpose -- `tests/test_queue.py` and `tests/test_quant_formats.py` are being
worked on locally and are not ours to rewrite mid-flight.

### `czp`: an op the tool does not implement answers JSON, not an argparse usage

The CLI validated the op name against `OPS`, the list of ops **this tool** implements, so a
tool without (say) `edit` refused it with an argparse usage dump on stderr and exit 2 — which
a machine caller cannot read — and the explicit `op 'edit' not supported by <tool>` reply in
`main()` was unreachable dead code. The op vocabulary of protocol v1 now lives in
`PROTOCOL_OPS` (frozen, identical in every family tool) and `OPS` stays what the tool
implements: every op of the vocabulary gets the one-line JSON answer, with exit code 3 when
the tool does not implement it. Nothing changes for a caller of this build, which implements
all five (`caps`, `gen`, `upscale`, `edit`, `inpaint`).

The protocol test suite hid it: the test that simulates a tool without `edit` shrank `OPS`,
which shrank the argparse choices with it, so its `SystemExit(2)` escaped the test and cut the
file short — 9 of 24 tests ran, all printing OK, and the file exited 2. `tests/test_protocol.py`
runs 24 of 24 now and pins `OPS` as a subset of the vocabulary.

### A DoRA LoRA no longer takes the whole session down

Picking a DoRA LoRA could fail to apply with `LoRA hot-swap failed (Cannot copy out of
meta tensor)`, and cost a full model reload every time. Found on crispz-klein (1.36.6),
fixed the same way here.

diffusers creates the adapter layers on the `meta` device and copies the weights in
afterwards. It also drops the `dora_scale` keys of a DoRA checkpoint, so some parameters
never receive data and the first move raises. LoRAs are now loaded with
`low_cpu_mem_usage=False`: the layers hold real tensors, and a missing key keeps its
initial value. A DoRA still applies as a plain LoRA — diffusers drops its magnitude.

diffusers also removes the offload hooks before loading a LoRA and puts them back after.
When the load fails in between, nobody puts them back: the pipeline stays on the CPU, its
execution device becomes `cpu`, and every render after that fails on `Cannot generate a
cpu tensor from a generator of type cuda`. A failed load now restores the offload in
place, and the cached base pipeline is checked before it is handed out
(`restore_offload`), so a pipeline left on the CPU repairs itself instead of asking for a
restart.

Tests in `tests/test_lora_offload.py`.

### CPU offload defaults to `auto`: a boot VRAM test picks the fastest safe mode

On Windows, a model that does not fit in VRAM does not crash: the NVIDIA driver's
*Sysmem Fallback* silently spills it to shared RAM and renders become 50–100× slower
with no error (measured on a 20 GB RTX A4500 running crispz-studio in `none`).

CPU offload now has an `auto` mode, the default everywhere. At model load it measures
the real free VRAM (`torch.cuda.mem_get_info`, every process counted) against the
model footprint plus an activation margin, and promotes to `none` only when the card
provably has room; otherwise `model` or `sequential`. Krea 2 runs fp8-quantized (~22.8 GB measured all-in, default footprint 26 GB with headroom): `auto` promotes `none` on a free 32 GB card and falls back to `model` below.
The verdict is cached per GPU + torch build + model in `cache/hw_profile.json` (a
*Re-test VRAM* button in Models re-runs the test after closing another GPU app). A
runtime safety net checks VRAM saturation after the first denoise step in `none`, and
if the estimate was too optimistic switches to `model`, retries the job once and
records the downgrade so the next boot starts in the safe mode. Resolution order:
explicit UI/CLI choice, then the `CZ_OFFLOAD` env var, then `default_cpu_offload` in
config.txt, then `auto`. Presets no longer force `cpu_offload: none` (Low VRAM keeps
`sequential`). The logic lives in the standalone `cz_hw.py`, vendored from
crispz-studio to the whole family.

### An out-of-VRAM error in a batch no longer leaves the app stuck

Ported from crispz-klein 1.36.4. There, a Reference (Omni) batch with Upscale after
generate and the detailer ran out of VRAM at the fourth image (`CUDA error: out of
memory` on the face and hand passes), then every later render failed until a restart.
Two causes: torch keeps freed VRAM in its cache and only gives it back when its own
allocator fails, and a pass that failed half way left weights on the GPU in `model`
offload.

Each generation, upscale and detailer pass that runs out of VRAM now frees it (torch's
cache, and in `model` offload the weights that any loaded pipeline left on the GPU) and
retries once. If the retry fails too, the VRAM is freed again before the error is
reported, so the next render can run, and the report says what to lower. The detailer
skips the remaining faces or hands instead of failing on each one. Between two images
of a batch (Omni and txt2img), the cache goes back to the driver. The log gives the free
VRAM after each release. Tests in `tests/test_vram_retry.py`.

### Describe writes a prose prompt that rebuilds the image, in the style you pick

Ported from crispz-klein 1.36.0-1.36.1. Describe asked the vision model for
comma-separated tags in six categories: about 40 words, padded with "8k resolution",
vague about the medium. Measured on 2026-09-11/12 with Agents-A1-4B and muse-glimmer
(three images of known prompt, each description regenerated at the same seed): without
the medium, a pencil portrait came back as a photograph; a text quoted line by line came
back with its lines mixed; naming the era raised the portrait's fidelity from 0.54 to
0.65. The default instruction is now one prose paragraph that starts with the medium and
style, places every element, names camera, lighting, palette, era and mood, quotes a
sign once in reading order, and never states absences or hedges; a deterministic cleanup
removes those a small model writes anyway.

**Prompt AI → Describe style**: *Prompt (prose)*, *Prompt (tags)*, *Photo (technical)*,
*Art & style*, *Composition & layout*, *Character sheet*, *Text & typography*, *Dataset
paragraph* (after Captionz) and *Short caption*; **Length** from 60 to 300 words; the
instruction sent is shown, and the choice is remembered. Vision Mix describes its
references in the same style. The pre-1.36 config samples no longer count as
customizations. Ollama calls send `num_ctx` 8192 and `num_predict` 700 (Describe at
temperature 0.3), and a reasoning model's monologue is stripped from every answer.
Ollama is detected when the page loads and the vision model is remembered; Describe
falls back to the caption model when Ollama fails; the caption model can be an Ollama
vision model, with BLIP as fallback. Tests in `tests/test_describe_styles.py` and
`tests/test_ollama_thinking.py`.

### Reference (Omni) gets the batch, the detailer and Upscale after generate

Ported from crispz-klein 1.36.3. Reference (Omni) made one image and ignored three
settings without a word: **Image number** (always one image), the face / hand
**detailer**, and **Upscale after generate**. It now runs like txt2img: the batch replays
the composition with seed + i (variants, wildcards and random style drawn per image);
with the toggle on, each image goes through the Upscale pipeline (ESRGAN + refine, with
the Upscale / img2img settings), saved as `omni_upscaled` with the `omni+upscale` mode in
its metadata, and `save_pre_upscale` keeps the image from before; then the face and hand
detailers run on the final image. An upscale that fails keeps the Omni image and says
why; an Omni error in the middle of a batch keeps the images already made. The Omni
tab's **Edit** button and the job queue go through the same path. Tests in
`tests/test_omni_batch.py`.

### Improve prompt and negative: directives, format and syntax kept

Improve is rebuilt on `prompt_improve.py`, the module shared by the crispz family
(instructions and pure functions from Fooocus2026 custom-28, custom-31, custom-34).

Two instructions, positive and negative. **Improve negative** starts from a standard
negative on an empty box and inserts it as is, with a warning, when Ollama is down. A
**✎** button next to each Improve opens a directives box for one rewrite. The input
format (tags or prose) is detected and stated to the model, and the `{a|b|c}` /
`__wildcard__` syntax is protected. CLI: `--improve`, `--improve-negative`,
`--directives`, `--improve-model`.

Improve lists every installed model (not only vision ones). A failure keeps the text
and says why: the silent local keyword fallback and `improve_local_keywords` are gone.
New config block `ollama_improve`; a custom `ollama_improve_prompt` is still honored,
`keep_alive` stays 0. The Ollama transport, shared with Describe and Vision Mix, uses
127.0.0.1 (a configured `localhost` is rewritten), ignores system proxy variables and
replays without `think` on HTTP 400.

Tests: `tests/test_prompt_improve.py` (the 31 reference tests + transport and
settings), `tests/test_improve_wiring.py` (UI handlers, CLI, config compatibility).

### `{a|b|c}` variant groups in every prompt entry point

Prompts accept the *dynamic prompts* syntax (`{a|b|c}`, `{a|}`, `{2$$a|b|c}`,
`{1-3$$a|b|c}`, `{2$$ and $$a|b|c}`, nesting), from `prompt_variants.py`, the module
shared by the whole crispz family (copied unchanged from Fooocus2026 custom-29).
Groups resolve inside `cz_prompt._apply_wildcards`, one level per pass and before any
`__wildcard__`, seed-bound or in order with *Read wildcards in order*. A prompt
without group makes no random draw: existing seeds give the same image.

Expansion now runs everywhere a prompt enters: UI Generate (txt2img, img2img, Omni),
the Inpaint / Outpaint tab, queue and X/Y/Z (per cell in the CLI), the CLI, `--serve`
and the `czp` protocol. Before, `__wildcards__` were only expanded by the UI Generate
button. The negative is expanded too, a seed `-1` is resolved to a concrete value on
every such path, and the protocol reads `<lora:...>` tags on the expanded text, so a
LoRA written in an option that was not picked is never applied. `czp upscale` now
returns `seed_used`. The hidden img2img, Omni and Inpaint handlers are wired the same
way.

Tests: `tests/test_prompt_variants.py` (the 23 reference tests),
`tests/test_variants_wiring.py` (no-regression against the previous
`_apply_wildcards`, and each wired path).

### The text-encoder list shows the Hugging Face cache

Ported from crispz-klein 1.35.1. An encoder downloaded from Hugging Face lives in the HF
cache, and the Text encoder list only scanned `text_encoders` folders: it showed nothing
but *Default*, and the id had to be pasted by hand. It now also offers the encoders of
the HF cache that fit the current base (same family, width and layer count), marked
*(HF cache)*, with their Hugging Face id as the value: readable in the image metadata.
Diffusers pipelines, configs without weights and other sizes are left out; encoders of
the same family but another size are **named under the list** with the reason instead
of silently missing. The list follows a model change, and an id is looked up in the
cache first, so it also works offline. Regression test in `tests/test_text_encoder.py`.

### The boot check offers the GitHub update

Ported from crispz-klein 1.35.0. `boot_check.bat` (and its `_lan` / `_web` wrappers) now looks for new commits on
GitHub before the diagnostics, and offers them: step `[MAJ]` lists up to eight of them and
asks `O/N`. No answer within 20 s means N, and the app starts as it is: an update never
runs on its own. O calls `update.bat`, which pulls, refreshes the dependencies only when
the lock changed and re-checks torch and the pipelines; the boot then goes on with the new
version. Offline, without git, or on a branch that tracks nothing, the step says so and
moves on. `--no-update` or `CRISPZ_NO_UPDATE_CHECK=1` skips it.

An update is offered only when it is safe (`_update_check.py`, standard library only):
none of the incoming commits touches a file modified here, and none adds a file already
present here outside git. Git refuses the first case; in the second it silently
OVERWRITES an ignored file, which matters here since `tests/` is ignored and tests are
force-added. A diverged branch is not offered either. Otherwise the step names the files
in the way and starts the app untouched.

`update.bat` / `update.sh` use the same guard. They refused any pull as soon as
`git status` showed anything, untracked folders included, so a `wildcards/_backup-*`
folder or one edited test blocked every update; local changes that the incoming commits
do not touch now stay as they are. Their final check, and step [4/5] of `boot_check.bat`, imported the Z-Image
pipelines, a leftover from crispz-studio that passed without proving anything:
they now import the Krea 2 ones (Krea2Pipeline). `update.bat` now ends with an explicit exit
code, so the boot can tell a finished update from a failed one.

Regression tests in `tests/test_update_check.py`, on real temporary git repositories.

### FP8 weights stored at scale, read as such

Ported from crispz-klein 1.34.1. A FLUX.2 file of the library
(`kleinFinalcutFP16FP8_comfyQuant`) stores its FP8 weights **already at scale** and still
ships a `weight_scale`; the same single-file reader applied it and made every weight
1,200 to 1,700 times too small, so the model rendered noise. `_stored_at_scale`
recognises the layout: the stored values fill less than a quarter of the format range
(448 for E4M3, 127 for INT8) AND max / (scale x range) sits between 0.5 and 2. A regular
scaled file fills the range, and its ratio is 1 / scale: 71 to 1,691 across the 16 other
FP8/INT8 files of the library, Krea 2 ones included. The scale is then left out; MX
exponent scales are never concerned, and the load log counts the tensors left alone.

No Krea 2 file of the library has this layout today, so no conversion cached under
`cache/krea2_convert` holds wrong weights. The day one does, its folder there (named after
the checkpoint) must be deleted once: the conversion cache is keyed on the file, not on the
reader. Regression tests in `tests/test_prescaled_fp8.py`.

### Swap the text encoder

Ported from crispz-klein 1.34.0. Models > Checkpoints gets a **Text encoder** picker.
Default is the base repo's own Qwen3-VL, as before. Otherwise a transformers folder
(config.json + safetensors) or a Hugging Face repo id (`owner/repo`, or
`owner/repo/subfolder` when the weights sit in a sub-folder), for instance an
abliterated Qwen3-VL-4B. Only the encoder changes: tokenizer, VAE and transformer still
come from the base repo, and torchao quantization still touches the transformer alone.
The encoder loads in bf16 with the class the base repo's `model_index.json` names
(`Qwen3VLModel`).

A candidate is checked against the base repo's own encoder config **before** anything
loads: same model type (`qwen3_vl`), same hidden size (2560), same layer count (36),
read under `text_config`, where Qwen3-VL keeps them. The layer count matters here:
`Krea2Pipeline.get_text_hidden_states` runs the encoder with `output_hidden_states=True`
and stacks `outputs.hidden_states[i]` for the fixed indices of
`text_encoder_select_layers` -- (2, 5, ..., 35), in `model_index.json` and as the
pipeline's default -- twelve of them, as many as `transformer.config.num_text_layers`.
An encoder with fewer layers runs out of indices at the first prompt; one with more
feeds the transformer states from other depths than it was trained on, silently. A
text-only Qwen3-4B is refused as well (`qwen3`, not `qwen3_vl`): same width and depth,
another architecture. GGUF and single files are refused with the reason: there is no
config.json, give the folder.

Changing the encoder frees the pipeline (the encoder loads with it) and clears the
prompt-embedding cache. The cache key now carries the encoder as well: `id(enc)` alone
was not enough, since CPython reuses the id of a freed object. An encoder that turns out
not to fit at load time (the base repo changed since it was picked, the folder moved,
the weights fail to load) is set aside with a log line and the base encoder runs: a
generation never fails over it. The image says which: `text_encoder` in the metadata
names the encoder that actually ran, by folder name and never by path;
`text_encoder_not_applied` names one that was asked for and skipped. Both are written
with or without a transformer override, unlike `base_repo`. The A1111 `parameters` line
gains `Text encoder:`. The queue snapshot keeps the encoder, so a replayed job runs with
its own.

Choosing **Default** saves an empty `text_encoder` in the preferences, and that empty
value wins over a `text_encoder` set in config.txt at the next start (an empty string used
to count as absent); the environment variable still wins over both.

Config: `text_encoder`, `text_encoders_dir` (the list scans its sub-folders; default
`text_encoders`, `text_encoder` or `clip` next to the checkpoints folder or its parent).
Env `KREA2_TEXT_ENCODER`.

Checked on GPU: the stock encoder, loaded through this path from its own folder,
renders the same image bit for bit (0/255 at 1024 x 1024, 8 steps, same seed), and a
text-only Qwen3 is refused (Krea 2 needs a `qwen3_vl`). Regression tests in
`tests/test_text_encoder.py`.

### CivitAI's CFG, converted to Krea 2's guidance

*Apply CivitAI recommended settings* copied the published `cfgScale` straight into the
guidance slider. CivitAI publishes a **standard** CFG (ComfyUI, A1111):
`uncond + cfg·(cond − uncond)`, 1.0 = no guidance. Krea 2 has its own convention:
`cond + g·(cond − uncond)`, i.e. a standard CFG of `1 + g`, and 0.0 turns guidance off
(the Krea2Pipeline docstring says as much). All 14 Krea 2 checkpoints in the library
recommend 1.0 -- no guidance, for their authors -- and the button set g = 1.0: CFG
**on**, standard scale 2, two passes per step on distilled Turbo merges trained for
g = 0. The opposite of what the community used, at twice the cost.

`guidance_from_standard_cfg` converts `g = max(0, cfg − 1)`, and the status line shows
it: `CFG=1.0 (ComfyUI) -> guidance 0 (Krea 2 convention, 0 = off)`. The sidecar keeps
the value as CivitAI published it; only its application converts. Checked on GPU
(Krea-2-Turbo, 8 steps, 1024 x 1024, same seed): guidance 1.0 renders another image
(mean gap 22.7/255) and takes 1.95 times as long as guidance 0; guidance 0 twice gives
the same image. Regression tests in `tests/test_civitai_guidance.py`.

### The input image, named

Ported from crispz-klein 1.32.0. An img2img, an inpaint or an edit is defined as much
by its input as by its prompt, and one of the four save paths recorded it: the batch
path, with a hardcoded basename. The single img2img recorded nothing, nor did
inpaint / outpaint / reframe, and the edit wrote `refs: 2` -- how many references,
never which. Now `source` on the first three and `ref_images` next to `refs` on the
edit. The four sites are inherited from klein word for word; any this fork does not
expose simply never fire.

**Name by default, not path** (`metadata_source`: `name` | `full` | `off`). The PNG
travels while the sidecar stays local, so a full path would export the folder tree and
the Windows session name. In the UI a full path is worthless anyway: Gradio drops
uploads in a temp folder whose **basename** alone carries the original file name.
`gr.ImageEditor` values are read `background` before `composite`, since a cropped
composite is a fresh image with no name. Unknown source (pasted, generated) = nothing
written: a missing field beats an invented one.

Regression tests in `tests/test_gen_meta.py`.

### Metadata that describes the image, not the intention

Two holes, ported from crispz-klein 1.31.0, both the same kind: an image that cannot be
reproduced from its own file, or worse, one that claims something untrue.

**The list was the LoRAs requested, not the LoRAs applied** — `LORAS`, not
`_APPLIED_LORAS`. A LoRA can be dropped mid-flight (missing file, refused format), and
signing an image with a LoRA it does not carry is a silent lie. What was actually
applied is recorded now, and anything requested but dropped goes to
`loras_not_applied` rather than vanishing.

A **LoKr** disappeared outright: merged into the weights by the support added earlier
today, it sits in no PEFT adapter at all, so nothing recorded it. `_APPLIED_LOKRS` is
folded into the same list.

**The base repo was missing whenever a single file was selected.** A single file
replaces the *transformer* only — the VAE, the text encoder and the architecture config
still come from the base repo — so `model` alone reproduced nothing. `base_repo` sits
beside it.

Both reach the A1111 `parameters` chunk too, the line Civitai and the A1111 viewers
actually read, where no LoRA had ever appeared.

Regression tests in `tests/test_gen_meta.py`.

### LoKr, merged into the weights

A LyCORIS LoKr applied nothing here, and said nothing. Its update is a Kronecker
product, `dW = w1 (x) w2`; peft cannot pose it and diffusers has no conversion for it
-- not one occurrence of `lokr` in `loaders/lora_conversion_utils.py`. And it slipped
past every guard: ai-toolkit writes `diffusion_model.blocks.0.attn.wk.lokr_w1`, which
is neither `.lora_A/B` nor a `lora_unet_` prefix, so the checkpoint guard took it for
a model and the LoRA path handed it straight to `load_lora_weights`, which recognised
none of its keys, applied nothing and raised nothing. The render came out exactly as
if the adapter had not been selected.

It is now **merged into the transformer weights** at load: drop it in the LoRA folder,
pick it in *Models > LoRA*. SNOFS for Krea 2 ships that way
([Ashen3/SNOFS](https://huggingface.co/Ashen3/SNOFS)) -- the full checkpoints beside it
are third-party merges, and one of them, on the klein side, measured **145x** further
from its base than its own adapter could account for.

Key conversion goes through `_krea2_rename`, this fork's own table -- the one that
already converts a Comfy single file into a diffusers folder -- so it cannot drift from
how the model is loaded. Verified on the real file before the code was written: the
**256 modules** of `snofs_krea_v1_4` all land on an existing weight, shape included,
none missing. Anything that fails to find its target is reported, never dropped.

Krea 2 has no fused qkv (`wq`/`wk`/`wv` are separate), so unlike the klein fork there
is no projection to split. The scale follows LyCORIS: no scalar when `w1` and `w2` are
full, `alpha / rank` otherwise -- ai-toolkit writes `alpha = lora_dim` in the full case
(measured 1e10), so both conventions agree on 1.0. Merging runs module by module (the
whole delta would be tens of GB) and the addition is done in float32, since adding a
small delta to a bf16 weight *in* bf16 drops its low bits. Measured on the real
adapter: **63.5 s**, 256/256 merged.

**The trade-off, stated:** a merge is not an adapter. Changing which LoKr is selected,
or its weight, reloads the transformer -- announced in the log -- where a PEFT LoRA is
swapped in place. LoHa remains unsupported and refused by name.

Regression tests in `tests/test_lokr_merge.py`.

### Cache the encoded prompt: stop moving the text encoder per call

Encoding a prompt walks the text encoder onto the GPU. Under
`default_cpu_offload: "model"` — which this fork ships — that transfer is paid on
**every** pipeline call, and the detailer pays it once per face and once per hand,
for the same prompt every time.

Measured on crispz-klein (9B GGUF, offload `model`), per detailer pass:
`prompt+setup` **5.2–6.1 s → 1.7–1.8 s** for 0.3 s of diffusion — **2.1×** per
hand. Without offload the gain falls to ~8 %: the encoder is already resident,
there is nothing to avoid moving.

`encode_prompt()` short-circuits the encoder as soon as it is handed its
embeddings, so the tuple it returns is cached and passed back to `__call__`
through `_EMBED_OUTS` — this family's pipeline returns more than one tensor
(a mask here, `pooled_prompt_embeds` on Flux), and dropping one would break the
call. Cached in RAM (a few MB, no VRAM held, survives offload moves), bounded,
and keyed on the base repo, the encoder identity, the prompt **and the applied
LoRAs** — a LoRA can touch the text encoder, and an embedding computed without it
would be wrong. Cleared whenever the pipeline is freed. Any failure falls back to
passing the prompt through: a cache must never cost a render.
`prompt_embed_cache: 0` disables it.

Regression test: `tests/test_prompt_embed_cache.py`.

### The Models tab was empty on any install that keeps models elsewhere

The Asset Browser catalogue walked only the **main** checkpoints folder and
matched only `.safetensors`. An install whose models live in the *extra* folder —
another disk, a library shared between forks — has an empty main folder, so the
Models tab showed **0 entries** against a real library. GGUF files were never
listed either, whatever the folder.

It now walks the same folders as the rest of the app (`_checkpoint_dirs()`, and
`_lora_dirs()` where that exists), main first, same file name = main wins, with
the same extensions — GGUF included for models, excluded for LoRAs.

Verified against the real libraries on this machine: crispz-krea **0 → 11
models** (its whole library sits in the extra folder, the exact broken case),
crispz-studio 39, crispz-qwen-edit 10, crispz-krea2 16.

Found on crispz-klein (0 → 22). Regression test:
`tests/test_asset_browser_dirs.py`.

### The app finally calls itself by its own name

Everything below the `TOOL` constant still said **crispz-studio**: the README
title and its blockquote (which also advertised *Z-Image* — the parent's model,
not this fork's), the CHANGELOG header, every module docstring, the shell script
banners, `SECURITY.md` end to end, and — visible on every run — the **browser tab
title**, the Asset Browser page and header, the CLI `--help`, and the User-Agent
sent to CivitAI and Hugging Face.

A security policy naming the wrong repository is the worst of these: it routes
vulnerability reports to another project.

Renamed only where the text names **this** application. Provenance is history and
stays untouched: `FORK.md`, "ported from crispz-studio", "measured on
crispz-studio", the family enumerations in `cz_protocol.py` and `install.sh`, and
the cross-references telling you to pass an image through a sibling app.

### The hand detailer was declared missing while it was ready to run

`_hands_available()` tested for the `ultralytics` package. But at run time the
detailer needs only **onnxruntime** plus the detector exported once to
`cache/*.onnx`; ultralytics is required solely for that export, which
`cz_detailer._ensure_hand_onnx()` deliberately runs in a **subprocess** — its
docstring records why, with checksums: YOLO merely resident in the diffusion
process corrupts shared weights during offload transfers, and renders come out
tiled, then NaN.

So the check punished exactly the people who had followed that advice and
exported the `.onnx` from a throwaway venv without installing ultralytics in the
app: the detector was in place, and the app answered `detail_hands: false`. It
now reports available when onnxruntime is there and either ultralytics can do the
export on demand **or** the `.onnx` already exists.

Strictly more permissive: an install that already had the capability keeps it,
and one that genuinely cannot run the detailer still reports `false`.

Found on crispz-klein, where the case actually happened; propagated across the
family, which shares `cz_protocol.py` by copy. Regression test:
`tests/test_hands_available.py`.

### 'Upscale after generate' now available (pure-ESRGAN chaining)

The checkbox was hidden on Krea 2 because the txt2img->upscale chain goes
through process_one(), which includes the img2img refine - unavailable here.
Over-cautious: process_one() at denoise 0 is a PURE ESRGAN upscale, no
diffusion involved. The checkbox is back (label says ESRGAN-only), and the
chain forces the refine denoise to 0 as long as there is no img2img pipeline -
the day diffusers ships Krea2Img2ImgPipeline, the full ESRGAN+refine chain
lights up by itself.

### Quant cache DISABLED by default: unpickled torchao tensors render ~3.3x slower

A/B measured at identical settings (1024x1536, 24 steps, offload model):
316 s per render after a DIRECT load (bf16 + quantize) vs 1060 s after loading
the torchao pickle - the deserialized tensors lose their fast kernels on
torch 2.8 + current torchao ('Unable to import torchao Tensor objects' at
startup). The regression was invisible to the original validation, which
checked load time (~4 s, real) and pixel correctness (corr 1.0000, the math
stays right) but never render speed. Default flips to off; the option stays
for re-testing on a future torch/torchao pair. The CONVERT cache remains the
supported speed layer (bf16 folder -> normal quantized load). If you enabled
the quant cache, cache/krea2_quant can be deleted (~12 GB per entry).

### Aspect ratios capped at ~1.05 Mpx (32 GB VRAM budget)

At 1024x1536 (1.57 Mpx) the quantized 12.9B transformer plus its activations
sit at a measured 32.1/32.6 GB - any third-party allocation tips the render
into shared RAM and a ~2 min render silently becomes 4-5 min. The six >1.2 Mpx
entries are replaced by same-ratio ~1 Mpx equivalents (2:3 exact -> 832x1248,
16:9 -> 1344x768, 4:3 -> 1152x864, 5:4 -> 1120x896...); every ratio is still
served, the final size belongs to the ESRGAN upscale. Legacy labels stored in
presets/preferences resolve automatically to their capped equivalent.

### Prompt & negative boxes: capped growth + a visible scrollbar

A long prompt used to grow the textarea unpredictably (Gradio-version
dependent) and then CLIP silently, the text continuing below the fold with no
scroll cue on the dark theme. The prompt now grows to 12 lines (~+20%) and the
negative to 6, then SCROLLS - with a themed, visible scrollbar (CSS capped at
17em/9em as a version-proof backstop). Same behaviour across the whole family.

### Face & hand detailers brought up to crispz-studio level

The family carried a PRE-FIX copy of the face detailer and no hand detailer at
all. Ported from crispz-studio, current version:

- **🖐 Hand detailer**: same circuit as faces (enlarged crop -> high-res
  img2img refine -> feathered paste), YOLOv8 hand detection running as a PURE
  ONNX session (onnxruntime, CPU by default). The torch/ultralytics model is
  exported once to cache/ in a SUBPROCESS and never imported in the app
  process - that isolation is a hard requirement: a merely-resident torch YOLO
  model corrupts the shared diffusion weights during offload transfers
  (checksum-proven on crispz-studio, 2026-08-17; renders degrade to mosaic
  then NaN). Config hand_detailer* keys; optional 'ultralytics' + 'onnx'
  packages (requirements-extra.txt) for the one-time export.
- **Local crop prompts** (face_detailer_prompt / hand_detailer_prompt, empty
  by default): feeding the SCENE prompt to a crop makes the model repaint the
  scene inside it (observed: a sign's text written on refined cheeks, a tiny
  face between thumb and index). Empty = the refine only sharpens the crop.
- UI: 🖐 checkbox + hand denoise slider (live), wired next to the face ones.

NB crispz-krea2: both detailers stay hidden (HAS_IMG2IMG gate) - diffusers
has no Krea2Img2ImgPipeline yet, and the detail pass is an img2img refine.
The port keeps the family aligned for the day the pipeline lands.

### Quant-cache fix: keyed on the ORIGINAL file, checked BEFORE conversion

Field bug (caught live): the quantization-cache key was built from the
CONVERTED folder, so purging cache/krea2_convert - a legitimate cleanup the
README itself suggested - invalidated every cached quantized form and each
checkpoint selection triggered a full ~10-17 min reconversion despite its
~12 GB pickle sitting on disk. Three changes:

- the cache key now comes from the ORIGINAL checkpoint file (path+size+mtime;
  repo id for HF repos): deleting the convert cache no longer invalidates
  anything;
- the quant cache is consulted BEFORE any conversion (the converter is only
  invoked on a true miss), so a hit never touches krea2_convert at all;
- existing legacy-keyed entries are MIGRATED in place (renamed + restamped,
  same quantization scheme required, stale new-style entries of a modified
  source refused) - no reserialization, no reconversion.

Tests: tests/test_quant_cache.py grows to 7 cases, including
key-survives-convert-purge and legacy-migration.

### Quantization cache: every transformer load drops to ~4 s

Loading Krea 2 - app startup and checkpoint swaps alike - used to read ~26 GB
of bf16 and quantize it with torchao EVERY time (~60-90 s). The quantized form
(~12 GB torchao pickle; tensor subclasses cannot go to safetensors, hence
save_pretrained(safe_serialization=False)) is now serialized ONCE per
(source weights, quantization scheme) into cache/krea2_quant (config
quant_cache, LRU cap quant_cache_max_gb) and reloaded directly: **measured 4 s
in a fresh process, pixel corr 1.0000** with the directly-loaded reference at
the same seed. Works for the official repo AND converted single-file
checkpoints; changing 'quantization' or reconverting a file re-caches; any
serialization failure is non-fatal (direct load continues).
Tests: tests/test_quant_cache.py (5 cases, stubbed - keying, hit/miss,
invalidation, LRU prune, off switch).

### Civitai single-file checkpoints load at last: our own Comfy→diffusers conversion

diffusers has no `from_single_file` for `Krea2Transformer2DModel` — so we wrote
the key mapping ourselves. The Comfy/Civitai single-file layout mirrors the
diffusers model 1:1 (430 keys both sides, verified on the official Comfy
re-export): pure renames (`blocks.N` → `transformer_blocks.N`, `txtfusion` →
`text_fusion`, `attn.wq` → `attn.to_q`…) plus one reshape (`mod.lin` flat →
`scale_shift_table (6, dim)`).

- First selection converts the file ONCE to a diffusers folder in
  `cache/krea2_convert/` (config `convert_cache`, LRU cap
  `convert_cache_max_gb`, ~26 GB per entry), then every load goes through the
  UNCHANGED `from_pretrained` + torchao path. AIO bundles are filtered to the
  transformer; a non-Krea2 file (FLUX, Z-Image…) is refused with a clear
  message, as are conversion mismatches (unknown/missing keys, bad shapes).
- ComfyUI **FP8/INT8 "scaled"** variants (incl. **ConvRot** int8_tensorwise,
  grouped-Hadamard un-rotation) are dequantized to bf16 during conversion —
  the same circuit crispz-studio validated on Z-Image.
- `list_checkpoints()` now lists convertible `.safetensors`; still skipped
  with the reason logged: `.gguf` (no reader for this architecture yet),
  stray LoRA files, SVDQuant/Nunchaku INT4.
- Validated on GPU with an A/B/C protocol: the converted OFFICIAL Comfy
  re-export renders IDENTICALLY to the official repo (pixel corr 1.0000 at the
  same seed - the key mapping is proven), and a real Civitai INT8 fine-tune
  (StableYogi) renders a coherent image (corr 0.76 to base).
- That validation caught a second declaration style: comfy-quants can put the
  int8_tensorwise/ConvRot config CENTRALLY in __metadata__._quantization_metadata
  instead of per-tensor blobs - ignoring it dequantized StableYogi to pure
  noise. Both styles are now read (fix also ported to crispz-studio).
- The one-time dequant math runs on the GPU when available (convert_device:
  auto | cpu; ~1 GB VRAM peak, tensor by tensor): the CPU path measured ~9 min
  on a 12.9B INT8 (memory-bandwidth-bound), GPU cuts conversion to roughly the
  disk-read time.
- **GGUF too**: ComfyUI-GGUF exports (arch 'krea2') go through the same
  conversion - the gguf lib dequantizes Q8_0/Q6_K/... to bf16 (tensor names
  are identical to the Comfy safetensors layout, orientation verified), then
  the same rename + folder cache applies. Validated: the official Turbo Q8_0
  renders at pixel corr 0.959 to the official repo (pure quantization noise),
  the redcraft RedMix fine-tune renders coherent (corr 0.76). NB: unlike
  crispz-studio, a GGUF cannot stay quantized in VRAM here (no
  from_single_file) - it only saves download size, runtime quant is torchao.
- Tests: tests/test_convert.py (12 cases — every rename rule, FP8 descale,
  ConvRot round-trip corr > 0.99, AIO prefix, foreign-architecture refusal,
  missing-key reporting, cache off).

### Queue: persistence + soft ⏸ Pause (ported from crispz-studio)

The job queue now SURVIVES a restart or crash: saved to cache/queue.json after
every mutation (add/move/remove/clear) AND after every job, restored at startup
(the accordion shows the restored count; job_queue.persist=false to disable).
Images in job snapshots are written under cache/queue_assets/. Two loss-free
ways to halt a run: the new ⏸ Pause button finishes the current job then
suspends; Stop interrupts mid-render and the interrupted job now STAYS queued
(it was discarded before) - it re-runs entirely on resume.

### AI provenance: C2PA reading + TrustMark invisible watermark (EU AI Act art. 50)

New optional brick `cz_provenance.py` (CPU only, the GPU is never touched), for
machine-readable AI disclosure as required by EU AI Act Article 50 (applicable
Aug 2 2026; systems already on the market have until Dec 2 2026):

- **Read** (PNG Info + CLI `--provenance -i img.png`): a **Provenance** section shows
  any embedded **C2PA / Content Credentials** manifest (issuer, claim generator,
  signature state — Firefly/ChatGPT/Gemini outputs carry these), automatically and for
  free; the **🔍 Check invisible watermark** button decodes a **TrustMark** watermark
  on demand (lazy model init ~4 s once, then ~0.1 s/image). The UI wording is
  deliberate: *absence of marks proves nothing* — it never claims "not AI"/"authentic".
- **Write** (`save_image()`, the single choke point all saves go through — txt2img,
  upscale, inpaint, reframe, queue, CLI, HTTP endpoints): with
  `provenance_watermark: "on"` every saved image gets an invisible TrustMark watermark
  carrying `provenance_wm_id` (**max 9 ASCII chars** — the error-corrected payload is
  ~68 bits; longer ids are truncated). Verified by test to survive PNG **and JPEG q95**
  re-encoding. Default **off**.
- Deps: `trustmark` + `c2pa-python` in `requirements-extra.txt` (graceful degradation
  when absent, same pattern as rembg). Windows note: install trustmark with
  `PYTHONUTF8=1` (its sdist crashes on cp1252). Tests: `tests/test_provenance.py`
  (7 cases, skip-if-missing so CI stays light). C2PA *writing* (signed manifests) is
  deliberately not included yet — it needs a signing-certificate decision first.
- Caution: TrustMark loads a small torch model **in-process** (CPU). Watch the first renders with
  `provenance_watermark: on` + GGUF/offload `model`; the watermark hook runs at save
  time only, and stays off by default.

### XYZ grid: full-Prompt A/B axis + type-ahead suggestions

**Why.** Comparing whole prompts needed Prompt S/R gymnastics, and filling the
Checkpoint/LoRA value fields meant copy-pasting long file names by hand.

**What.**
- **New `Prompt` axis**: each value is a **complete prompt** (quotes protect embedded
  commas) — true A/B/C testing, combinable with any other axis. CLI too:
  `--xyz "Prompt=a, \"b, with comma\", c"`, and `--prompt` becomes optional when a
  Prompt axis is given. Sheet/job labels truncate long prompts. NB: the shorthand
  `prompt` now resolves to this axis (exact match wins); `prompt s` still reaches
  `Prompt S/R`.
- **Type-ahead in the X/Y/Z value fields** (after 3 typed characters, ↑/↓ + Tab/Enter,
  Escape, click): suggests from the lists validated at startup on the `Checkpoint` /
  `LoRA` / `LoRA + weight` axes (`:1` auto-appended for the latter; on Krea 2 the
  checkpoint list is the base repos only — no single-file loads here), and from the
  local **`__wildcards__`** on the `Prompt` / `Prompt S/R` axes when the current token
  starts with `__`. CSV segments respected. Disable with `xyz_grid.suggest: false`.

### CLI parity flags (capability-gated on Krea 2)

Ported from crispz-studio: **`--reframe-fit contain|cover`** (only **cover** works here
— plain crop, no diffusion; smoke-tested 1376×768), **`--force-ratio W:H`** +
**`--force-ratio-mode`** (crop works; extend unavailable), and **`--expand`** /
**`--inpaint-mask`** which exit with the clear UnsupportedFeature message (no inpaint
pipeline on Krea 2 — verified). The `-o` single-file path now honours the forced ratio
like the standard path. Documented in README_CLI.md with the Krea 2 limitations.

### Force aspect ratio radio (crop only on Krea 2) + README accuracy

Ported from crispz-studio, gated by capabilities: the Upscale/img2img "Force aspect
ratio" checkbox becomes a radio — **Off / Crop to fit**. The family's **Extend
(outpaint)** mode is hidden here (Krea 2 has no inpaint pipeline; forcing
`force_ratio_mode: "extend"` in config raises the clear UnsupportedFeature message).
The config keys `force_ratio_mode` / `force_ratio_extend_denoise` exist for parity.
README fixed where it inherited studio wording: **no single-file checkpoint loads on
Krea 2** (no `from_single_file` on `Krea2Transformer2DModel`) — HF/diffusers repos
only. Unit tests: `tests/test_force_ratio.py` (crop, setter, gated extend, UI mapping).

### Fix: a LoRA picked as checkpoint no longer hunts for an SD1.5 config

**Why.** A LoRA file misfiled in a checkpoints folder (e.g. `ZITnsfwLoRAv3.safetensors`)
could be selected as the transformer: diffusers cannot recognise the state dict, falls
back to its default single-file repo and dies with
`OSError: stable-diffusion-v1-5/stable-diffusion-v1-5 does not appear to have a file
named config.json` — observed on a Pinokio install.

**What.** `_safetensors_unsupported` now detects LoRA state dicts from the header
(kohya `lora_down/up` + `lora_unet_/lora_te` prefixes, peft `lora_A/B`): such files are
skipped from the checkpoint list and force-loading one raises "LoRA file, not a
checkpoint - move it to the LoRA folder and pick it in Models > LoRA". The Z-Image
`from_single_file` also passes `config=BASE_REPO, subfolder="transformer"` (as the Qwen
fork already did), so a valid-but-unrecognised transformer never falls back to SD1.5 and
offline mode keeps working. Validated: 3 real Z-Image LoRAs detected, a real checkpoint
accepted and actually loaded through the new path (25 s, valid model), the forced-LoRA
guard raises the clear error, smoke 22/22.

### Fix: concurrent generations no longer corrupt the shared scheduler

**Why.** Gradio does not serialise events from DIFFERENT listeners: a manual **Generate**
still running while **Run queue** starts its first job (or the face detailer refining)
meant two threads calling the same shared pipeline and stepping the SAME scheduler — its
internal index ran past the end and the job died with
`IndexError: index 31 is out of bounds for dimension 0 with size 31`
(`scheduling_flow_match_euler_discrete.step`), observed live on crispz-qwen-edit.

**What.** A process-wide **GPU lock** (`_GPU_LOCK`, re-entrant) now serialises every
generation entry point (`generate`, `txt2img_run`, `process_one`, `_refine_whole`,
`outpaint`, `inpaint_run`, `generate_omni` — decorator `@_gpu_serial`): a second request
simply waits for the GPU instead of racing it. Same-thread nesting (txt2img→generate,
process_one→refine, detailer) stays free thanks to the RLock. Validated: 4 threads on a
locked function show zero overlap, nesting does not deadlock, all entry points wrapped,
smoke 22/22.

### Thumbnail cache: app-folder default, UI field, and CLI flags for the new features

- **New default location**: the Asset Browser thumbnail cache now lives in **`<app>/cache/`**
  (gitignored) instead of inside the output folder — the app folder is usually on a fast
  disk, so the grid stays fast even when outputs are on an HDD/NAS, with zero configuration.
  The special value **`output`** restores the old next-to-the-images layout
  (`<out>/_index/thumbs`, relative URLs); any path still works as a custom cache.
- **UI field**: *Save > Asset Browser > Thumbnail cache folder* (+ Save) — persisted to
  `preferences.json` (which now overrides `asset_browser.cache_dir` from config), applied
  immediately for writing; a restart is needed to *serve* from a brand-new path
  (`allowed_paths` is fixed at launch).
- **CLI**: the recent features are usable headless too — **`--detail-faces`** (+
  `--detailer-denoise`) runs the auto face detailer after a `--txt2img` render, and
  **`--metadata-scheme a1111`** writes the Civitai-readable `parameters` chunk. `--auth`
  was already in. Validated: default resolves to the app cache (the 10 951 migrated
  thumbnails are picked up unchanged — same output-dir slug), `output`/custom overrides,
  the UI handler, `--help`, build_ui, smoke 22/22.

## 1.16.0 — 2026-08-04 — Release: Fooocus-parity pass (auth, CivitAI consensus, face detailer) + SSD thumb cache

Consolidates everything since **1.15.0** — the gap-analysis pass against Fooocus2026:
optional **login page** (auth) for LAN/tunnel exposure, **CivitAI community recommended
settings** with one-click apply, **PNG Info ✨ Apply all**, one-click **🎲 Vary
(subtle/strong)**, the **🔧 auto face detailer** (ADetailer-style), the Asset Browser
**thumbnail cache on a fast disk** (`asset_browser.cache_dir`), **17 exact aspect
ratios**, the `simple` schedule alias, the same-base-model **⚠ update badge** fix, and
**occlusion-aware Face Swap** blending. Details in the sections below.

### 🔧 Auto face detailer (ADetailer-style)

**Why (last real Fooocus-parity gap).** Small faces in a wide shot come out soft: the
model spends ~1 Mpix on the whole scene, so a 150 px face gets almost none of it.
Fooocus's *Enhance* / A1111's *ADetailer* fix this by re-rendering each face at high
resolution; crispz had nothing equivalent.

**What.** New `cz_detailer.py` + a **🔧 Detail faces** checkbox under the Generate button
(module flag — the queue and X/Y/Z grid snapshots are untouched). After each render (and
after the optional auto-upscale), faces are detected with insightface buffalo_l (already
loaded for Face Swap; detection no longer requires the inswapper model —
`cz_face.detect_faces` / `_ensure_face_detector` factored out) and each face, biggest
first (up to `face_detailer_max_faces`, default 4), is:
enlarged crop (+60 % context) → scaled to the model's ~832 px sweet spot → **Z-Image
img2img** (same prompt/seed, `face_detailer_denoise` 0.35, live slider in Advanced >
Generation) → scaled back → pasted through a **feathered elliptical mask** (no square
edges, same technique as the Face Swap GFPGAN paste). Full-frame portraits are skipped
(nothing to gain), failures degrade to the untouched image.
Validated: geometry/mask units, build_ui, smoke 22/22 — then **end-to-end on a real GPU
render** (832×1216 classical-portrait scene, seed 20260804): txt2img 4.5 s, one face
detected, refined at denoise 0.35 / 12 steps in ~30 s (one-time insightface load +
img2img-pipe derivation included; subsequent images are much faster). Pixel-diff check:
**4.62 mean inside the face crop, 0.0000 outside** — the feathered paste is surgical,
the rest of the image is untouched to the pixel. Visually: a ring-shaped artifact on the
forehead ornament became a clean dot, skin gradients and lashes tightened, identity fully
preserved, no visible seam.

### PNG Info "✨ Apply all" + one-click "🎲 Vary" (Fooocus parity)

- **PNG Info** could only send the prompt and the seed. The new **✨ Apply all** button
  loads *everything* the image carries — prompt, negative, seed, steps, CFG, size
  (width/height), sampler/schedule — like Fooocus's full parameter load. crispz's own
  `sampler/schedule` notation is applied as-is (aliases like `simple` normalised); A1111/
  CivitAI sampler names go through the same conservative mapping as the CivitAI
  recommended settings (`Euler a` → euler, `DPM++ 2M Karras` → keeps the sampler, applies
  the karras schedule) and the status line spells out what was applied vs kept.
- **Vary (subtle / strong)** — two buttons in the Upscale/img2img tab arm a pure img2img
  pass in one click (ESRGAN off, refine on, denoise **0.25** / **0.6**), tick *Input
  Image* and open its panel; drop an image and press Generate. The report line explains
  what was armed.

### Security: optional login page (`auth` / `--auth` / `CRISPZ_AUTH`)

**Why.** The UI can be exposed on a LAN or through a tunnel (cloudflared) — until now with
no protection at all: anyone with the URL could generate images and browse/delete outputs.

**What.** Optional auth, off by default (localhost unchanged). Set config `auth` to
`"user:password"` (several accounts via commas), or pass `--auth user:pw`, or the
`CRISPZ_AUTH` env var: Gradio then shows a login page and gates every route — verified
live: without login, `file=` serving and API endpoints return 401; a wrong password is
rejected; a no-auth launch behaves exactly as before.

### CivitAI: community "recommended settings" (consensus) + one-click apply

**Why (Fooocus2026 parity).** CivitAI's example images publish their generation `meta`
(sampler, cfgScale, steps, size). Fooocus2026 analyses them into consensus settings;
crispz fetched previews/triggers/examples but ignored the settings.

**What.** `cz_civitai.analyze_settings` computes the consensus (median steps/CFG, majority
sampler/size, with the number of images used) and stores it as `"recommended"` in
`<name>.civitai.json` on every fetch. The Asset Browser model card shows a **Community
settings** block. In **Models > Checkpoints**, a new **📊 Apply CivitAI recommended
settings** button fetches (with progress — hashing a 12 GB checkpoint without a cached
hash takes minutes on an HDD) and applies steps/CFG plus sampler/schedule when a Z-Image
equivalent exists (`Euler*` → euler, `UniPC` → unipc, `LCM` → lcm, `*Karras*` → karras
schedule…); DPM++-style samplers with no equivalent are reported and left unchanged.
Validated against live CivitAI: consensus `{steps 9, CFG 1.0, sampler Euler}` from 5
community images, applied as steps=9 / CFG=1.0 / euler.

### Asset Browser: thumbnail cache on a fast disk (`asset_browser.cache_dir`)

**Why.** Thumbnails are the Asset Browser's hot path — one file per image, re-read on
every grid paint — and they were always written next to the images. With the output
folder on a slow HDD (plus antivirus write-scanning), serving a single 84 KB thumbnail
cold took **~1.1 s**; a grid of thousands crawled.

**What.** New `asset_browser.cache_dir` (config, empty by default). When set to a fast
disk (e.g. `"D:/crispz-cache"`), thumbnails go to `<cache_dir>/crispz-thumbs/<slug>/`
(one slug per output folder — several output folders never collide) and the manifests
reference them by absolute `/gradio_api/file=` URL; the launcher serves that folder
automatically. Empty keeps the previous `<out>/_index/thumbs` layout, so nothing changes
for existing setups. The path logic is centralised (`_thumbs_root` / `_thumb_paths`) and
used everywhere thumbs are built, checked, or deleted — `delete_asset` and freshness
checks follow the cache. The cache is disposable: delete it any time, it rebuilds on
demand. Measured on a 10 576-image folder (HDD → SSD): cold thumbnail ~1.1 s → **~3 ms**,
30 grid thumbnails in **88 ms** total.

### Aspect ratio: 8 sizes to 17, sorted, with the exact CivitAI ratios

The dropdown only carried the Fooocus list, whose portrait/landscape entries
(`832 x 1216`, `768 x 1344`, `1536 x 640`) are *approximations* of 2:3, 9:16 and 21:9,
and which had no 5:4 or 4:3 at all. Following a CivitAI or ComfyUI recipe meant accepting
a different framing or dropping to the CLI (`--gen-width` / `--gen-height`).

Nine sizes added, all multiples of 16, all **exact** ratios except where they mirror an
existing Fooocus label: `1280 x 1024` / `1024 x 1280` (5:4, 4:5), `1280 x 960` /
`960 x 1280` (4:3, 3:4), `1536 x 1024` / `1024 x 1536` (3:2, 2:3), `1536 x 864` /
`864 x 1536` (16:9, 9:16), `640 x 1536` (the missing portrait ultra-wide). The Fooocus
entries stay as they are — existing presets and seeds depend on them.

The list is now sorted from squarest to widest, each landscape size followed by its
portrait counterpart, instead of the historical order. Cost runs 1,0 to 1,6 Mpix, so the
largest ones are slower — worth it when the recipe you are following calls for them.


### Schedule: `simple` accepted as an alias of `sgm_uniform`

**Why.** ComfyUI and CivitAI recipes name the native flow schedule `simple`. Ours was
only reachable as `sgm_uniform`, so every copied recipe needed a mental translation and
`--schedule simple` was rejected outright.

**What.** `simple` is now accepted wherever a schedule is written (`default_schedule`,
`ZIMAGE_SCHEDULE`, `--schedule`, the XYZ `Schedule` axis) and normalised back to
`sgm_uniform`, so metadata and presets keep one name for one curve. It is **not** a
second entry in the UI dropdown: same schedule, not a new option. The sigmas the pipeline
hands to the scheduler are `linspace(1, 1/steps, steps)` — exactly what ComfyUI's
`simple` produces on a flow model, so the alias is an equality, not an approximation.

### CivitAI: the ⚠ update badge now compares within the same base model

**The bug.** The check took `modelVersions[0]` from `GET /models/<id>` — the most recent
version of the *page*, whatever it was trained on. LoRA pages routinely move on to a
different base (a *Z-Image* or *FLUX* version sitting on top of the list of a *Krea 2* LoRA), and every local copy was then flagged as
outdated, pointing at a file that would not even load in this app.

**The fix.** `get_latest_version` takes the local `baseModel` (from the sidecar, or
deduced from our own version inside the same response for pre-existing sidecars) and only
considers versions published for that base — normalised comparison, so *Krea 2* / *krea2*
match. No version shares our base → no update, rather than a false positive. If the API
returns no `baseModel` at all, nothing is filtered: the information is missing, not
contradictory. Stale flags clear on the next `civitai_index` pass (or **🔄 Fetch all
missing**), which re-checks already-enriched models without re-downloading.

### Face Swap: occlusion-aware blending, and ONNX actually on the GPU

**The bug.** inswapper renders a 128 px face and insightface pastes it back through a
plain rectangle (`img_white` in `model_zoo/inswapper.py`), which is blind to depth: on a
shot of someone eating, the ice cream and the hand holding it sat inside that rectangle
and were repainted by the generated face. The mouth area came out broken on every image
where an object touches the face.

**The fix.** `_faceswap` now uses `paste_back=False` and composites itself, through a
mask built from an **occlusion pass** (XSeg, `dfl_xseg.onnx`) intersected with a
**face-region pass** (BiSeNet, `bisenet_resnet_34.onnx`), both computed on the *original*
frame — the only place the occluding object is still visible. The restore pass is masked
the same way, so it cannot repaint over an occlusion either. Added **LAB colour matching**
between the swapped and original face, and **CodeFormer** as the default enhancer
(`faceswap_restore_model`, with a `faceswap_restore_fidelity` weight) over GFPGAN.
`faceswap_restore` now defaults to **on**: without it a 128 px swap is visibly soft.
Each model is fetched once and every pass degrades cleanly to a log line if absent.
Cost: ~90 ms per face on GPU.

**GPU.** `requirements-lock.txt` pinned both `onnxruntime` and `onnxruntime-gpu` (rembg
pulls the CPU build). Same module name, so the CPU build **shadowed** the GPU one and
every ONNX pass — swap, restore, masks, rembg — had been running on CPU. The installers
now filter the CPU build out of the lock, like the existing Pillow filter.

**Not** a replacement for Fooocus-style FaceSwap, which conditions the diffusion itself
(IP-Adapter face) rather than pasting afterwards. No IP-Adapter or ControlNet exists for
Z-Image-Turbo today — only LoRAs — so the post-process remains the only route here.

## 1.15.0 — 2026-07-28 — Release: Asset Browser rearchitecture, security, GPU-agnostic tooling

Consolidates everything since **v1.11.2**. Nothing new here beyond the last build change
below — this entry marks the release boundary.

**Asset Browser — the big one.** Opening it re-read the PNG metadata of every image on
every open (**295 s** for 9 278 images) and shipped a **9,42 MB** manifest to the browser,
while the SPA stopped polling after 180 s — so it never finished filling in. Rebuilt on the
Fooocus design: a metadata cache (295 s → **3,7 s**), a tiny `days.json` plus one manifest
per day (**5 400× less data** on open), and incremental indexing at save time (~15 ms/image,
no rescan). Global search was kept, which Fooocus does not have on its Outputs tab.

**Security.** 37 Dependabot alerts triaged against what the code actually calls: Pillow,
protobuf and sentencepiece upgraded (**21 closed, 0 advisories left** on those pins), the
other 16 assessed unreachable and dismissed with per-package reasons — documented in
`SECURITY.md`, and the four Dependabot PRs closed with the reasoning.

**Tooling.** `boot_check.bat` replaces the RTX-5090-only script and works on any card; its
decisive check compares the GPU's `sm_XX` against the installed torch build, catching the
`WinError 127 torch_cuda.dll` class of failure *before* launch. `update.bat`/`.sh` add the
missing post-`git pull` step. New `lcm` sampler; LoRA weights can go negative (`-2..2`).

- Last change in this release: the `pillow==12.3.0` pin stays in `requirements-lock.txt`
  (so Dependabot sees the fixed version) and `install.*` / `update.*` filter that one line
  out before `pip` runs, installing Pillow separately with `--no-deps`. Commenting it out
  had fixed the install but left Dependabot matching the whole advisory range.

## 1.14.1 — 2026-07-27 — Fix install (Pillow/gradio), sampler status, drop the RTX-5090 scripts

Fallout from testing `install.bat` / `update.bat` / `run.bat` end to end.

- **`install.bat` was broken** by the 1.13.1 security bump: `gradio 5.50` declares
  `pillow<12.0`, so pinning `pillow==12.3.0` made a clean install fail with
  `ResolutionImpossible`. The running venv had not noticed because the upgrade used
  `--no-deps`. There is **no Pillow below 12 that fixes those CVEs** (11.3.0 is the last
  11.x and leaves 19 advisories open), so Pillow is now installed **separately, after the
  lock, with `--no-deps`** by `install.bat`/`.sh` — and re-applied by `update.bat`/`.sh` so
  an update cannot silently regress it. gradio's bound is conservative; Pillow 12 is
  verified working here (build_ui, save + metadata round-trip, thumbnails, `RankFilter`,
  `crop`, WebP). The `<6` gradio pin stays deliberate.
- **Sampler dropdown warning fixed**: `set_sampler` / `set_schedule` return a status
  string but were wired to `None` outputs, so Gradio logged *"returned too many output
  values"* on every change (any sampler, not just the new `lcm`). The status is now
  **displayed** next to the dropdowns instead of being discarded.
- **RTX-5090 scripts removed**: `boot_check_rtx5090.bat`, `run_quality_rtx5090.bat`,
  `_lan`, `_web`. They are superseded by `boot_check.bat` / `_lan` / `_web`, which are
  card-agnostic. Their one behaviour not yet covered — a fixed `GRADIO_SERVER_PORT=7860` —
  was carried over. No launcher (including the Pinokio one) referenced them.
- `config.txt` regains the inline `_help` documentation it had lost historically, plus the
  24 keys added since it was created — user values preserved.
- Files: `install.bat`, `install.sh`, `update.bat`, `update.sh`, `requirements-lock.txt`,
  `cz_ui.py`, `boot_check.bat`, `README.md`, `VALIDATION.md`.

## 1.14.0 — 2026-07-27 — Smart boot check (any GPU) + update scripts

`boot_check_rtx5090.bat` only knew one card and hardcoded a model path. Replaced by a
generic diagnostic, and the missing post-`git pull` step now exists.

- **`boot_check.bat`** — works on any NVIDIA card. Beyond driver/VRAM/temperature, it runs
  the check that actually matters: **is the GPU's `sm_XX` in the installed torch build's
  arch list?** That is precisely the *"RTX 50xx + non-cu128 torch"* failure
  (`WinError 127 … torch_cuda.dll`) hit earlier in this project — it is now caught **before
  launch**, with the exact `pip install --index-url …` line to fix it, and the script stops
  instead of letting the app die at the first CUDA allocation.
- **Recommendations scale with the card**: `_hw_check.py` now maps compute capability to a
  generation name (Blackwell / Ada / Ampere / Turing / Pascal) and derives CPU offload,
  ESRGAN tiling, max resolution and dtype from the real VRAM. Thresholds come from figures
  measured in this project (FLUX bf16 ≈ 33 GB with its encoder, GGUF Q8 ≈ 12,7 GB,
  `sequential` ≈ 3 s/step vs `model` ≈ 1,1 s/step). The 12 GB tier is keyed at 11 GB, since
  a "12 GB" card reports ~11,9 — putting it on `sequential` would have cost 3x for nothing.
- **Model folders are read from `config.txt`** instead of a hardcoded `D:\…\Z-Image`.
- **`boot_check_lan.bat` / `boot_check_web.bat`** — same diagnostic then LAN (`0.0.0.0`) or
  Cloudflare tunnel; both print a **no-authentication warning** first, consistent with
  `SECURITY.md`. `boot_check_rtx5090.bat` is kept as an alias.
- **`update.bat` / `update.sh`** — the post-GitHub-update step: refuses to `git pull` over
  uncommitted work (shows what is dirty), reinstalls dependencies **only if the requirements
  file changed** (md5), **warns if `torch` was replaced** (a transitive resolve can swap a
  `+cu128` build for a CPU wheel — that happened here once), re-runs the hardware check,
  verifies diffusers and `cz_ui` still import, and lists **new config keys** from
  `config-sample.txt` (`config.txt` is never overwritten). Flags: `--no-pull`,
  `--force-deps`, `--shared`.
- All `.bat` written with **CRLF**: `goto` silently fails on LF-only batch files.
- Files: `boot_check.bat`, `boot_check_lan.bat`, `boot_check_web.bat`,
  `boot_check_rtx5090.bat` (alias), `update.bat`, `update.sh`, `_hw_check.py`, `README.md`.

## 1.13.1 — 2026-07-27 — Security: upgrade Pillow / protobuf / sentencepiece (21 Dependabot alerts)

Adding `requirements-lock.txt` made Dependabot match **pinned versions** instead of ranges,
raising 37 alerts. Each was triaged against what the code actually calls.

- **Upgraded**: `pillow 11.3.0 -> 12.3.0`, `protobuf 6.31.0 -> 7.35.1`,
  `sentencepiece 0.1.96 -> 0.2.2` — **21 alerts closed**, and the advisory database reports
  **0 remaining** for those three pins.
- Pillow was the priority: it is the only flagged package that parses **files the user
  supplies** (Input image, PNG Info), so its 18 advisories (PSD/FITS/JPEG2000 OOB, font and
  PDF decompression bombs, `RankFilter`, `ImageCmsTransform`, `crop`/`paste` overflow…)
  were genuinely reachable.
- **Deliberately not upgraded** (documented per-package in `SECURITY.md`): rembg (server-only
  flaws, server never started, patched line needs Python 3.11 while this runs 3.10), gradio
  (`gr.load()`/OAuth/audio unused, Windows traversal needs Python 3.13+; fix needs a 6.x
  major bump the `<6` pin deliberately excludes), transformers (`Trainer`/LightGlue unused,
  `trust_remote_code` never set; fix needs 5.x), torch (`jit.script`/`lstm_cell`/
  `unpack_sequence` never called; fixes have no `+cu128` build, so upgrading would break
  RTX 5090 support to close unreachable flaws).
- `torch` was protected during the upgrade (`pip install --no-deps`) — the earlier incident
  where a transitive resolve replaced `2.8.0+cu128` with a CPU build must not repeat.
- Verified on the real environment: `torch 2.8.0+cu128` + CUDA still load, `build_ui()`
  builds, the image chain (save + metadata round-trip + thumbnail + `RankFilter` + `crop` +
  WebP) works under Pillow 12, and the test suites pass.
- `SECURITY.md`'s alert section was rewritten: it still claimed the repo had *no lockfile*,
  which is what changed.
- Files: `requirements-lock.txt`, `SECURITY.md`.

## 1.13.0 — 2026-07-27 — Asset Browser: per-day index + incremental indexing (Fooocus architecture)

Follow-up to 1.12.2. The metadata cache fixed the *server* side (295 s -> 3,7 s), but the
browser still downloaded and rendered a **9,42 MB manifest with all 9 278 images** on every
open. Aligned on the Fooocus design, which was studied for this.

- **`_index/days.json`** — a tiny index (`{date, count}` per day, ~200 bytes for 42 days).
  The page reads *that* on open, so the sidebar and the current day appear immediately
  instead of waiting for a multi-megabyte manifest.
- **One `manifest.json` per day**, written *inside* the day folder (Fooocus convention).
  The SPA loads only the day being displayed: **9,42 MB -> 1,48 MB** for the largest day
  (938 images), and typically far less. **5400x less data** for the initial load.
- **Incremental indexing** — new `on_image_saved()` hook (crispz's `on_image_logged`),
  called from `save_image()`: thumbnail + day manifest + `days.json` are updated **as the
  image is written** (~15 ms), so the browser no longer needs a folder rescan to be current.
  Idempotent (re-saving the same file does not duplicate it) and silent by contract — any
  failure is logged and *never* breaks a generation.
- **Global search preserved.** Fooocus only searches within the LoRA/Models tabs; crispz
  searches all output metadata, so that was kept: typing a query loads the remaining days
  in the background (cached in memory) and searches across everything.
- **Backwards compatible**: the global `_index/manifest.json` is still written, and the SPA
  falls back to it when `days.json` is absent (index not migrated yet).
- `_entry_for()` is now the single definition of a manifest entry, shared by the full
  reindex and the incremental hook, so the two paths cannot drift apart.
- Files: `cz_assetbrowser.py` (`_write_day_manifests`, `on_image_saved`, `_bump_days_index`,
  `_entry_for`, `_INCR_LOCK`), `cz_imageio.py` (hook in `save_image`), `cz_assets.py`
  (SPA: `days.json` -> per-day load, search loads all days), `tests/test_ab_index.py`
  (+5 tests: per-day manifests, incremental add, idempotence, never raises, identical
  entry shape between both paths).

## 1.12.2 — 2026-07-27 — Asset Browser: metadata cache (reindex 80x faster)

Opening the Asset Browser re-read the PNG metadata of **every** image on every open —
~25 ms each. Measured on a real 9 278-image library: **295 s per open**, while the SPA
gives up polling after 180 s (90 x 2 s). The manifest was therefore written *after* the
page stopped listening: "it doesn't refresh" and "images are missing".

- `ab_reindex` now keeps a **metadata cache** (`_index/meta_cache.json`, rel -> mtime+size
  signature + parsed meta). Unchanged files are served from it; only new or modified
  images are re-read.
- Measured on the same 9 278 images: **295 s -> 3,7 s (80x)**. Well under the polling
  window, so the gallery fills in as intended.
- Cache follows deletions (entries for vanished files are dropped, no unbounded growth)
  and is **defensive**: a corrupt/unreadable cache is ignored and rebuilt, never fatal.
- Each pass logs what it did: `indexed N image(s) in X.Xs (H from meta cache, R read)`.
- Files: `cz_assetbrowser.py` (`_load_meta_cache`, `_save_meta_cache`, `_meta_cached`),
  `tests/test_ab_index.py` (5 tests: cache hit, modified file re-read, fresh metadata
  reaches the manifest, deletions pruned, corrupt cache non-fatal).

## 1.12.1 — 2026-07-27 — New `lcm` sampler (LCM flow-matching)

- **Sampler** gains **`lcm`** (`FlowMatchLCMScheduler`) next to `euler` and `unipc`:
  designed for **few steps with guidance ~0-1**, so it suits distilled / Turbo checkpoints.
  Works with all four schedules (`sgm_uniform` / `beta` / `karras` / `exponential`) — the
  12 sampler×schedule combinations were verified to build.
- Falls back to `euler` (with a log line) if the installed diffusers has no
  `FlowMatchLCMScheduler`.
- **Why not `dpmpp_sde`** (recommended by some Civitai model cards): the Z-Image pipeline
  imposes custom `sigmas`, and `DPMSolverSDEScheduler.set_timesteps` does not accept them
  (it also needs the `torchsde` package). Same reason DPM++ 2M / DPM2a are not exposed.
  Note that ComfyUI's **`simple` scheduler == our default `sgm_uniform`**, and ComfyUI's
  **CFG 1.0 == our guidance 0** — so those model cards are already satisfied by the
  defaults.
- Files: `cz_pipeline.py` (`SAMPLER_CHOICES`, `_build_scheduler`), `README.md`,
  `config_modification_tutorial.txt`, `tests/test_xyz.py` (sampler suggestions now derive
  from `SAMPLER_CHOICES` instead of a hardcoded list).

## 1.12.0 — 2026-07-20 — X/Y/Z grid: compare LoRA files (epochs, versions)

Comparing several trainings of the same LoRA — epochs of one run, or successive CivitAI
versions — meant editing the Models panel and rebuilding a grid by hand. Two axes now do
it in one build.

- **`LoRA` axis**: swaps the *file* in LoRA slot 1 and keeps the weight set in the Models
  panel. Other active slots are left untouched. `None` is a valid value → control cell
  with no LoRA.
- **`LoRA + weight` axis**: varies both at once, written `name:weight`
  (`ollie_e10:0.6, ollie_e20:0.9`), for when the best weight differs per epoch. Split on
  the *last* `:` so Windows paths survive.
- **`⤵ suggest` lists the available LoRAs** (same mechanism as Checkpoint): the button
  drops the full list into the field, ready to prune. For `LoRA + weight` each entry is
  pre-filled with the current weight, so only the numbers need editing. The inserted list
  is CSV-quoted, so a filename containing a comma round-trips.
- Names resolve like every other closed list (`_xyz_match`): any unambiguous fragment
  works (`e000020`), ambiguous or unknown ones are rejected at **Build** time rather than
  mid-series.
- Cell labels show the base name without extension, truncated **from the left** — LoRA
  being compared usually differ only by their `_e000020` suffix, so trimming the end
  would have made every column read the same.
- Available from the CLI too: `--xyz "LoRA=ollie_e10, ollie_e20, None"`.
- Files: `cz_ui.py` (`_XYZ_AXES` + `lora_name` / `lora_name_weight` in `_xyz_suggestions`
  / `_xyz_validate_axis` / `_xyz_apply`, new `_xyz_fmt_value` + `_xyz_current_lora_weight`),
  `cz_cli.py` (`_xyz_cli_apply`, labels), `tests/test_xyz.py` (+6 tests: resolution,
  ambiguity, weights, apply, left-truncation, suggest round-trip).

## 1.11.4 — 2026-07-20 — Fix: asset-browser thumbnails corrupted files being served

Generating thumbnails while the Asset Browser SPA was displaying them produced
`h11 LocalProtocolError: Too much data for declared Content-Length` bursts in the console,
and broken images in the page. `FileResponse` takes `Content-Length` from an `os.stat`,
then re-reads the file to send it; `im.save(dst)` truncates `dst` to 0 and grows it, so a
request landing in that window declared one size and sent another. With 8 worker threads
over hundreds of files, the window was wide open.

- Thumbnails are now written to a temp file then `os.replace()`d (atomic): a reader sees
  either the previous complete file or the new one, never one mid-write. Same treatment
  for the other served files rewritten in place — `index.html`, `manifest.json` (both the
  reindex and the stub) and `<kind>.json`; `ab_open_fast` had the same race by design,
  since it spawns a background reindex that rewrites the manifest the SPA is polling.
- Side effect fixed: a truncated thumbnail kept a fresh mtime, so the
  `getmtime(thumb) >= getmtime(src)` check considered it up to date and it stayed corrupt.
- `os.replace` retries on Windows `PermissionError` (a destination held open by the
  serving thread), ~1 s with capped backoff; on definitive failure the thumbnail is
  counted as failed and regenerated next pass rather than written unsafely.
- Measured on a 1 writer / 4 reader race: 1725 Content-Length mismatches before, 0 after.
- Files: `cz_assetbrowser.py` (`_write_atomic_text`, `_replace_retry`, `_ab_make_thumb`).

## 1.11.3 — 2026-07-16 — Fix: LoRA hot-swap left stale adapters ("Already found a peft_config")

Switching LoRA in the UI logged a PEFT warning — *"Already found a `peft_config` attribute
in the model. This will lead to having multiple adapters."* — because
`unload_lora_weights()` does not reliably clear the transformer's `peft_config` in this
diffusers version. Since the hot-swap reuses the same adapter names (`cz_lora_i`), a stale
adapter could remain and the wrong LoRA be applied.

- `_apply_loras` now clears via a new `_clear_loras(pipe)`: `unload_lora_weights()` **then**
  an explicit `delete_adapters(get_list_adapters())` to remove any leftover adapter by name
  — so a swap A→B leaves only B registered, no accumulation.
- Safe by construction: the extra calls are wrapped in try/except and fall back to the
  previous behavior on any error.
- Files: `cz_pipeline.py` (`_clear_loras`), `tests/test_lora_hotswap.py` (+2 tests
  modelling the adapter lifecycle: a swap leaves only the new adapter; removing all clears
  the registry).

## 1.11.2 — 2026-07-16 — Fix: "Image number (batch)" was ignored in img2img / Input image

With **Input image** checked, `_ui_generate` called `run()` exactly once and returned a
single image — the **Image number (batch)** slider was silently dropped, so it only ever
worked in txt2img.

- The img2img/upscale branch now loops like txt2img: **n images**, seed **+1 per image**
  (or fixed if *Fix seed (no +1 per image)* is checked), **wildcards and random style
  re-rolled per image**, **Stop** honoured between images. The report lists each image
  (`1/4 (seed 1234)`); every image keeps its real saved filename for download.
- A **seed `-1`** is now resolved to a concrete value up front (as in txt2img), so
  **♻️ Reuse last seed** and the image metadata finally work in img2img too.
- **Refine (img2img) unchecked** = denoise 0 = no diffusion pass, so the output is
  deterministic and a batch would just write n identical files: the batch is clamped
  to 1 in that case (logged).
- Files: `cz_ui.py` (`_ui_generate`), `tools/smoke_test.py` (3 checks), `VALIDATION.md`.

## 1.11.1 — 2026-07-15 — Fix: SVDQuant/Nunchaku checkpoints were not filtered out

The README says FP8 / SVDQ (ComfyUI) checkpoints do not load in diffusers, and
`_safetensors_unsupported` filtered FP8 and `weight_scale`-style INT8/INT4 — but it
missed **SVDQuant / Nunchaku**, which uses a different convention: no `weight_scale`,
weights named `*.qweight`. Such a file stayed in the checkpoint dropdown and only failed
at load time.

- Detection added: any `*.qweight` tensor -> `"SVDQuant/Nunchaku INT4"`, skipped at
  startup with the reason like FP8. A normal BF16/FP16 checkpoint never has `qweight`,
  so there is no false positive.
- Verified on a real file (`…_svdqInt4R32Flux1Dev.safetensors`: 380 `qweight` keys,
  dtypes I32/BF16/I8, zero `weight_scale` — which is exactly why the old rule missed it)
  and against 9 other real checkpoints (BF16 -> kept, FP8 -> still caught).
- Files: `cz_pipeline.py` (`_safetensors_unsupported`).

## 1.11.0 — 2026-07-15 — "Rebuild ALL thumbnails (force)" button + parallel thumbnail generation

- New **🖼 Rebuild ALL thumbnails (force)** button in the Asset Browser header. It applies
  to the **tab you are on** — **Models**, **LoRAs** or **Outputs** — and force-regenerates
  every thumbnail from scratch (useful after a corrupt/partial thumbnail or a
  `thumbnail_size` change, which the normal "skip if up to date" rule would never redo).
- Runs **in the background with live progress**, reusing the same job + polling
  infrastructure as the CivitAI batch: a toast shows **`Thumbnails 42/177 — name`**, then
  a summary (`X rebuilt · Y failed · Z total`) and the tab reloads.
- **Thumbnail generation is now parallel** (`ThreadPoolExecutor`, `min(8, cpu)` by
  default, tunable via `asset_browser.thumb_workers`). PIL releases the GIL while
  decoding/resizing, so this speeds up the normal background indexing too, not just the
  new button.
- **Cache-busting**: rebuilt thumbnails keep the same URL, so the browser would have kept
  showing the old images — the SPA now appends a token after a rebuild.
- Defensive: a corrupt source counts as `failed` and the batch continues; a missing
  folder or a model with no preview yields no job instead of an error.
- The pre-existing Advanced ▸ Asset Browser "reindex" button (outputs only, synchronous)
  is unchanged.
- Files: `cz_assetbrowser.py` (`_ab_gen_thumbs` gains `force`/`progress`/`workers`,
  new `_thumb_jobs_for` + `rebuild_thumbs`, `_thumb_workers`), `cz_ui.py`
  (`_api_thumbs_rebuild` + `thumbs_rebuild` endpoint; the job registry and its endpoint
  are renamed `_BG_JOBS` / `job_progress` since they now serve three job types),
  `cz_assets.py` (button, handler, cache-buster), `tests/test_thumbs.py`.

## 1.10.2 — 2026-07-15 — Fix: the model SHA256 is cached (re-runs no longer re-hash the library)

`_compute_sha256` computed the hash but **never stored it**, so every batch pass re-read
every model in full just to obtain the same hash. Measured on a real library: **310 of
324 models have no `.metadata.json` sidecar → 416 GB re-read on each run.**

- The hash is now **persisted in `<name>.civitai.json`** (`sha256` + `sha256_size`) and
  reused. Lookup order: external `<name>.metadata.json` (Civitai-Helper convention) →
  our cache → compute (then cache).
- Cached **even when the model is unknown to CivitAI**, so those files stop being
  re-hashed on every pass too.
- **Invalidation**: the cache is rejected if the file size changed (model replaced /
  different version) → recompute.
- The fetch now **merges** the sidecar instead of overwriting it, so writing the CivitAI
  data no longer wipes the hash cache it had just saved. Sidecar writes (fetch +
  update-flag refresh) are now **atomic** (tmp + `os.replace`).
- `_needs_enrich` now tests `modelId` rather than "sidecar exists", so a sidecar holding
  only the cached hash is not mistaken for an enriched model.
- Net effect: the first pass still hashes what it must; **subsequent passes read no model
  bytes at all**.
- Files: `cz_civitai.py` (`_cached_sha256`, `_cache_sha256`, `model_sha256`, merged +
  atomic sidecar writes), `cz_civitai_batch.py` (`_needs_enrich`), `tests/test_civitai.py`
  (+4 tests: cache reused, stale-on-size-change, external sidecar wins, fetch keeps the
  cache).

## 1.10.1 — 2026-07-15 — Fix: example prompts were never fetched + API key ignored on some calls

Every CivitAI example was stored with an empty prompt (measured: **1130 / 1130**), so the
viewer showed "no prompt" for all of them.

- **Root cause**: examples came from the `/images` endpoint, which now returns
  **`"meta": null`** — CivitAI no longer publishes generation parameters there. The
  prompt was never in the response we were reading.
- **Fix**: the **`/model-versions/by-hash` response — which we already request — carries
  an `images` array with a *populated* `meta`** (prompt, steps, cfg, sampler…).
  `get_version_by_hash` now returns it and the fetch uses it, so prompts arrive with
  **zero extra requests** (`/images` is kept only as a fallback when a version has no
  showcase image). Verified end-to-end on a real model: **2/2 examples with prompt**.
- **API key was ignored on some calls**: `_api_get` only used a key when one was passed
  explicitly, so `get_latest_version` / `refresh_update_flag` (called by the batch with
  `api_key=None`) went out **anonymous** and missed gated/NSFW content. `_api_get` now
  falls back to the global key (UI → `preferences.json` → config).
- **HTTP errors are visible**: 401/403 (missing/invalid key) and 429 (rate limit) are now
  logged instead of being buried in debug — with a hint when no key is set.
- Missing prompts are now **honest**: examples carry a `has_prompt` flag and the viewer
  says *"the uploader did not publish the generation parameters for this image"* instead
  of implying a bug. The fetch message reports coverage (`3 example(s) (2 with prompt)`).
- **Backfilling existing sidecars**: previously fetched models have empty prompts. Re-run
  with `--all` to re-query metadata **without** re-downloading previews:
  `civitai_index.bat --kind all --all` (or `./civitai_index.sh --kind all --all`).
- Files: `cz_civitai.py` (`_api_get` key fallback + HTTP logging, `get_version_by_hash`
  images, new `_examples_from`), `cz_assetbrowser.py` / `cz_assets.py` (`has_prompt`),
  `tests/test_civitai.py` (+4 tests).

## 1.10.0 — 2026-07-15 — Negative LoRA weights + configurable weight range

The LoRA **Weight** sliders were hard-capped at `0..2`, so **negative weights were
impossible** — even though they are meaningful: a LoRA at a negative weight pushes *away*
from what it was trained on (a "skinny slider" at `-1` gives the opposite effect, an "age
slider" at `-0.5` swings the other way).

- Slider range is now **`-2..2` by default** and **configurable**:
  `"lora_weight_min": -2.0` / `"lora_weight_max": 2.0` in `config.txt`.
  Set `lora_weight_min` to `0` to forbid negatives.
- `default_lora_weight` is **clamped into the range**, so the slider can never start
  outside its own bounds.
- Defensive: non-numeric values, or `min >= max`, fall back to `-2..2` **and log why**
  (no silent surprise).
- The model layer never clamped weights (`set_loras`, X/Y/Z `LoRA weight` axis and the
  CLI `--lora NAME:WEIGHT` all pass floats straight through), so negatives work
  end-to-end — the UI slider was the only thing in the way.
- The LoRA panel now states the active range and that negatives invert the effect; both
  keys are documented in `config-sample.txt` and `config_modification_tutorial.txt`.
- Files: `cz_pipeline.py` (`_lora_weight_range`, `LORA_WEIGHT_MIN/MAX`, clamped
  `LORA_WEIGHT`), `cz_ui.py` (slider bounds + hint), `config-sample.txt`,
  `config_modification_tutorial.txt`, `tests/test_lora_weight_range.py`.

## 1.9.0 — 2026-07-15 — Switching Z-Image checkpoint reloads only the transformer

Same idea as the LoRA hot-swap (1.8.1), applied to the model itself. Switching from one
Z-Image checkpoint to another (**Z-Image checkpoint** dropdown, or the transformer
override) used to `free_vram()` and reload the **whole** pipeline — including the
**Qwen3-4B text encoder** and the VAE, which had not changed.

- When the **base repo and offload mode are unchanged** and only the **transformer**
  differs, `_ensure_base` now calls the new **`_swap_transformer`**: it loads *only* the
  new transformer and swaps it into the cached pipeline (`register_modules`), keeping the
  **VAE + Qwen3 text encoder + tokenizer + scheduler in VRAM**. The old transformer is
  freed (`empty_cache`).
- Covers all the "Z-Image → Z-Image" moves: single-file ↔ single-file, single-file →
  base repo's own transformer (clearing the override), and repo-subfolder overrides.
- Consistency taken care of: derived img2img/inpaint pipes (`from_pipe`) pointed at the
  **old** transformer → `_DERIVED` is cleared (rebuilding is free, weights are shared);
  LoRA adapters lived on the old transformer → they are **re-applied** to the new one.
  Under CPU offload the accelerate hooks are removed and re-attached around the swap.
- Safe fallback: any failure logs and falls back to the previous full reload.
  **Changing the base repo still reloads everything** (VAE/encoder genuinely change).
- New shared `_load_transformer()` used by both the full load and the swap.
- Files: `cz_pipeline.py` (`_load_transformer`, `_swap_transformer`, `_ensure_base`,
  `set_zimage_transformer`, `set_zimage_model`), `cz_ui.py` (status wording),
  `tests/test_model_swap.py` (7 tests incl. regression guards: a single-file switch must
  not free the pipe; a base-repo change must still free it).

## 1.8.1 — 2026-07-15 — Fix: switching a LoRA no longer reloads the whole model

Enabling / changing / removing a LoRA used to **reload the entire Z-Image pipeline**
(transformer + VAE + **Qwen3-4B text encoder**) — tens of seconds for what should be
instant, even though the model was already in VRAM.

- Cause: `set_loras()` called `free_vram()` (wiping `_BASE_PIPE`), and the base cache key
  included `tuple(LORAS)`, so any LoRA change invalidated the loaded pipeline.
- Fix: LoRAs are now **hot-swapped on the cached pipe** via the PEFT backend
  (new `_apply_loras`), and the cache key is back to `(repo, transformer, offload)`:
  - **weight-only change → `set_adapters`**, instant, nothing re-read from disk;
  - **different LoRA set → `unload_lora_weights` + reload of the LoRA files only** (~1 s);
  - derived pipes (img2img / inpaint, built with `from_pipe`) share the transformer, so
    they follow automatically.
- Safe fallback: if the hot-swap raises (e.g. missing PEFT backend), `_ensure_base` falls
  back to the previous full-reload path, so behaviour is never worse than before.
- Model/transformer/offload changes still reload, as they must.
- Files: `cz_pipeline.py` (`_apply_loras`, `_APPLIED_LORAS`, `set_loras`, `_ensure_base`,
  `free_vram`), `tests/test_lora_hotswap.py` (8 tests incl. regression guards: `set_loras`
  must not free the pipe, the cache key must not contain the LoRAs).

## 1.8.0 — 2026-07-14 — Batch CivitAI enrichment (.bat/.sh script + "Fetch all" button + new-version warnings)

Enrich a whole folder at once instead of one model at a time, from the UI **or** from a
standalone script you can run in parallel.

- **Standalone `cz_civitai_batch.py`** (imports no torch → starts instantly). Scans the
  LoRA / checkpoint folders and fetches the **missing** CivitAI info for each model
  (preview + trigger words + **example prompts**), skipping ones already done but still
  **refreshing the "newer version" flag**.
  ```
  python cz_civitai_batch.py --kind {loras,models,all} [--force] [--all]
         [--shard i/m] [--sleep 0.5] [--api-key KEY]
  ```
  `--shard i/m` splits the file list into disjoint subsets so **several processes can run
  in parallel**. Prints a per-model progress line + a final `enriched/skipped/updated/
  failed` summary; non-zero exit only if everything failed.
- **Wrappers**: `civitai_index.bat` / `.sh` (pass-through args, finds the venv Python,
  forces UTF-8) and `civitai_index_parallel.bat` / `.sh` (`[N]`, default 4) that launch
  **N parallel shards** — this is the intended "batch in parallel" workflow.
- **"🔄 Fetch all missing" button** in the Asset Browser (LoRAs / Models tabs): runs the
  same core in a background thread with a live toast (`Batch 12/48 — name…`), then a
  summary and catalog reload. New `civitai_fetch_all` Gradio endpoint (polled via the
  existing `civitai_progress`).
- **New-version warnings**: `fetch` and the batch now compare the local version to the
  latest on CivitAI (`get_latest_version`) and store `update_available` +
  `latest_versionName` in `<name>.civitai.json`. The Asset Browser shows a **⚠ update**
  badge on the card and a "Newer version on CivitAI: …" line in the lightbox.
- **Example prompts**: already captured since 1.7.2; the batch path reuses the same fetch,
  so they are filled in bulk too.
- **Config** `"civitai_batch": {"enabled": true, "sleep": 0.5, "check_updates": true}` —
  `enabled:false` hides the "Fetch all" button (the per-model 🔎 still works); `sleep` is
  rate-limit friendly; `check_updates:false` skips the extra version request.
- Files: `cz_civitai_batch.py` (new), `cz_civitai.py` (`get_latest_version`,
  `refresh_update_flag`, `update_available` in the sidecar), `cz_ui.py`
  (`civitai_fetch_all` endpoint), `cz_assetbrowser.py` (catalog `update`/`latest`, SPA
  render flag), `cz_assets.py` (button + toast + badge + version line),
  `civitai_index.bat/.sh`, `civitai_index_parallel.bat/.sh`, `config-sample.txt`,
  `tests/test_civitai_batch.py`.
- **Rate limits**: CivitAI throttles; keep parallel shards modest and set a CivitAI API key
  (Advanced) for heavy runs.

## 1.7.3 — 2026-07-14 — Jump to a LoRA / checkpoint in the Asset Browser (🖼️ icon)

Fooocus2026-style shortcut: a small **🖼️ icon** sits next to each **LoRA** dropdown
(**Advanced ▸ LoRA**) and next to the **Z-Image checkpoint** dropdown (**Advanced ▸
Models**). Clicking it opens the **Asset Browser in a new tab, already on the right source
tab and focused on that item** — its lightbox (preview + trigger words + example images
from 1.7.1/1.7.2) opens immediately.

- The browser is opened at `index.html?src=loras|models&focus=<file>`; the SPA reads the
  query on load, switches source, clears the folder filter and opens the matching card.
- The catalog is (re)built synchronously before the tab opens so the target is present.
- Base HF repos (Turbo/Base — no local file) just open the **Models** tab (nothing to
  focus). `None` LoRA slots open the **LoRAs** tab.
- Files: `cz_ui.py` (`_asset_focus_url` + 🖼️ buttons wired to each LoRA / the checkpoint),
  `cz_assets.py` (query parsing + `_tryFocus`).

## 1.7.2 — 2026-07-14 — CivitAI fetch: live progress + example viewer with prompts

Two UX fixes on the Asset Browser's **🔎 Fetch from CivitAI** button (1.7.1).

- **Live progress instead of a silent freeze.** The fetch now runs in a background
  thread and the model lightbox shows a status line with a spinner + progress bar that
  advances through the real phases: **`Hashing model file… 42%`** (a *real* byte-percentage
  — the only slow step, and only when there is no `<name>.metadata.json` sidecar) →
  `Querying CivitAI…` → `Fetching example images…` → `Downloading preview…`, then an inline
  ✅/⚠️ result (no more blocking `alert()`). The button is disabled while it runs.
  New Gradio endpoint `civitai_progress`; the client polls it every ~400 ms.
- **Example images are now clickable.** Each CivitAI example opens a full-screen viewer
  showing the image **large** with its **generation prompt** underneath (+ **Copy prompt**
  and *Open image*), and **← / →** (mouse or keyboard) to browse between examples. The
  example prompts were already downloaded into `<name>.civitai.json` — the catalog now
  carries them through (`{url, prompt, width, height}`) instead of the URL alone.
- No new dependency, no new config; purely additive to the existing button. Robust:
  any error is shown inline and never blocks the browser.
- Files: `cz_civitai.py` (`fetch_civitai_for_model(progress=…)` + real hash %),
  `cz_ui.py` (threaded job registry + `civitai_progress` endpoint),
  `cz_assetbrowser.py` (keep example prompts in the catalog),
  `cz_assets.py` (status bar, polling, example viewer + CSS).

## 1.7.1 — 2026-07-12 — Asset Browser: CivitAI enrichment (previews / trigger words / examples)

- New **`cz_civitai.py`** (technique from Fooocus2026): looks a model/LoRA up on **CivitAI
  by its SHA256** — read from the sibling `<name>.metadata.json` when present, so multi-GB
  checkpoints are **not** re-hashed — then fetches **trigger words** + top **example images**
  and saves `<name>.preview.png` (the sidecar convention the Asset Browser already scans) +
  `<name>.civitai.json`.
- **Asset Browser** (LoRAs / Models tabs): a **🔎 Fetch from CivitAI** button in the model
  lightbox (a `civitai_fetch` Gradio API endpoint) downloads the preview + trigger words,
  rebuilds the catalog and reloads — the placeholder becomes a real preview. The lightbox
  now shows **example images** + a **CivitAI page** link; the catalog reads trigger words
  from `<name>.civitai.json` (falling back to the safetensors header).
- Optional **CivitAI API key** — paste it in **Advanced > CivitAI access** (saved to
  `preferences.json`) or set `civitai_api_key` in config; for gated/NSFW previews and to
  avoid rate limits. Most public models work without one.
- Files: `cz_civitai.py`, `cz_assetbrowser.py`, `cz_ui.py`, `cz_assets.py`, `cz_core.py`
  (`APP_VERSION` 1.7.1), `config-sample.txt`, `config_modification_tutorial.txt`.

## 1.7.0 — 2026-07-12 — Presets, seed reuse, Advanced tab, PNG Info, a1111 metadata, Asset Browser overhaul

A large UI/UX pass (all in the `cz_*` modules).

- **Presets (Fooocus-style)** — new *⭐ Presets* accordion (Settings). A preset bundles
  prompt/negative, styles, size, steps/CFG, sampler/schedule, image number, checkpoint,
  transformer override and LoRAs into `presets/<name>.json`. **Load** applies the widgets
  AND the model/LoRAs (a chained silent checkpoint apply keeps the preset's steps/CFG);
  **Save as new / Update selected / Delete / refresh**. `presets/` gitignored except
  `example.json`.
- **Seed management** — *♻️ Reuse last seed* button (refills the field with the previous
  render's real seed) + *Fix seed (no +1 per image)* toggle. A `-1` random seed is now
  resolved to a concrete value before generation, so the metadata stores the real seed
  (previously it saved `-1`).
- **Advanced tab** — new *Advanced* tab (after Save) for advanced settings; the *Hugging
  Face access (gated models)* block moved here from Models.
- **Input Image → PNG Info** — a "Read prompt / metadata from an image" reader (a filepath
  uploader that preserves PNG chunks) parses crispz, **A1111/Civitai** (`parameters`) and
  ComfyUI metadata, with *Send prompt* / *Send seed* to the fields.
- **Metadata scheme** (`metadata_scheme`, Advanced > Metadata) — `crispz` (default) or
  `a1111`, which also writes an A1111/Civitai `parameters` PNG chunk so **Civitai reads the
  prompt/seed/params** on upload (crispz chunk + sidecar kept in both).
- **Read wildcards in order** (`wildcards_in_order`, Advanced > Generation) — a batch sweeps
  each wildcard file line by line (deterministic) instead of picking random lines.
- **Also save pre-upscale image** (`save_pre_upscale`) — in txt2img + auto-upscale, also
  save the base txt2img image (before ESRGAN/refine), tagged `txt2img`.
- **Configurable LoRA slots** (`lora_slots`, default 3) — 1–10 slots; a live slider in
  Advanced > Generation shows/hides them (persisted in `preferences.json`).
- **Asset Browser overhaul** — the output gallery now opens as a **standalone page in a new
  tab** via a button; **instant open** (manifest written immediately, thumbnails generated
  in the background behind a shimmer placeholder that swaps to the real thumbnail); images
  save into **`out/YYYY-MM-DD/`** date subfolders (`date_subfolders`, recursive scan);
  **per-image delete**; a **subfolder sidebar** with counts, per-folder **hide** and a
  **Hidden** toggle (persisted in localStorage), defaulting to the current day; **keyword
  search** over the embedded metadata; and **Outputs / LoRAs / Models** source tabs
  (LoRAs/Models show a Civitai preview if one sits next to the `.safetensors`, else a
  placeholder + trigger words).
- Files: `cz_ui.py`, `cz_assets.py`, `cz_assetbrowser.py`, `cz_imageio.py`, `cz_prompt.py`,
  `cz_pipeline.py`, `cz_cli.py`, `cz_core.py` (`APP_VERSION` 1.7.0), `config-sample.txt`,
  `config_modification_tutorial.txt`, `presets/example.json`.

## 1.6.0 — 2026-07-07 — Model-loading progress in the terminal and UI

The first model load downloads from Hugging Face and then reads several GB into VRAM —
previously a long silent gap (the report was `317.3s` with no sign of progress). The
blocking `from_pretrained` now runs in a daemon thread while a heartbeat (every ~2 s)
reports where the load is:

- **Terminal**: a single rewritten line `[crispz][load] Z-Image base... 45s | 3.2 GB in
  VRAM` (during the first-run download, before anything is allocated, it reads
  `... 12s (downloading / reading, first run only)`).
- **UI**: the Gradio progress bar advances — honest %, based on **VRAM allocated /
  `target_vram_gb`** once loading into memory starts (capped 95 %), a small time-based
  bar during the download phase.
- Applied to the three heavy loads: **Z-Image base**, the **single-file transformer**
  (Civitai checkpoint), and **Z-Image Omni**.
- **Zero-cost off**: `"load_progress": {"enabled": false}` loads directly with no monitor
  thread. `target_vram_gb` (default 14) and `heartbeat_s` (default 2) are tunable.
- The monitor never swallows errors — a failed load re-raises exactly as before.
- Files: `cz_pipeline.py` (`_load_monitor` + pure `_fmt_load`/`_load_pct`), `cz_core.py`
  (`APP_VERSION` 1.6.0), `config-sample.txt`, `tests/test_load.py`.

## 1.5.2 — 2026-07-05 — Fix: empty "Apply override" no longer clears the checkpoint

- Selecting a checkpoint in **Z-Image checkpoint** applies it automatically. Clicking the
  transformer-override **Apply** button with an **empty** field used to call
  `set_zimage_transformer("")`, silently wiping that selection (the terminal then showed
  `transformer -> (repo de base)` and Generate loaded the plain base repo).
- The button is now a no-op on an empty field (returns a clear hint instead of clearing),
  and was relabeled **"Apply override"** (secondary) to distinguish it from the main
  checkpoint dropdown. To go back to the plain base repo, pick an official repo in the
  dropdown.

## 1.5.1 — 2026-07-05 — Fix: tensor-size mismatch on non-/32 image dimensions

- Fixes `Upscale/img2img failed: The size of tensor a (150) must match the size of
  tensor b (148)` — hit e.g. with **Force aspect ratio** crops whose height/width is a
  multiple of 16 but not 32 (1200, 848…). The Z-Image transformer patchifies the VAE
  latent by 2, so **every pixel dimension must be a multiple of 32**.
- `round_to_multiple` default is now **32** (txt2img sizes, refine tiles, ESRGAN targets
  all align), and `_refine_whole` snaps its input to /32 (resize) before diffusion then
  restores the original size — callers and tiled overlap-add contracts unchanged.

## 1.5.0 — 2026-07-05 — X/Y/Z grid in the CLI

The comparison grid is no longer UI-only: `--xyz "AXIS=v1,v2,…"` (repeat up to 3 times
for X, Y, Z) with `--txt2img` runs every combo and ends with the same annotated contact
sheet(s) in `<output>/xyz_<timestamp>/` (paths printed on stdout).

```bash
python app.py --cli --txt2img --prompt "a red cat" \
    --xyz "Steps=4,8,12" --xyz "Guidance=0, 3.5" --save-mode local
```

- Same axes and validation as the UI grid (shared helpers): case-insensitive axis and
  closed-list resolution (`step` → `Steps`, `uni` → `unipc`), quotes protect commas,
  Prompt S/R checked against `--prompt`, duplicate axes rejected, `max_jobs` cap.
  Upscale-only axes (ESRGAN model, Factor, Denoise, Tile, Refine tile) require
  `--upscale` (clear error otherwise).
- Each combo is saved as a normal output (tag `xyz`, metadata includes the combo);
  **Ctrl+C assembles a partial sheet** with the cells rendered so far.
- Respects `xyz_grid.enabled` (config) — disabled = clear error, nothing runs.
- Ready-to-run example scripts: `xyz_example.bat` / `xyz_example.sh`
  (`xyz_example.bat "your prompt"` → 2×2 Steps × Guidance grid; edit the `--xyz` lines
  to change the axes). Fails loudly with a non-zero exit code on error.
- Files: `cz_cli.py` (`--xyz`, runner), `cz_ui.py` (axes table gains abstract `param`
  names shared with the CLI), `xyz_example.bat`/`.sh`, `tests/test_xyz.py`
  (CLI apply + axis resolution).

## 1.4.0 — 2026-07-05 — Tag autocomplete in prompt fields

Type-ahead suggestions in the **prompt** and **negative prompt** fields.

- **Sources**: CSVs listed in `tag_autocomplete.sources` are downloaded **once at first
  launch** into `tags/` (atomic tmp+rename, one-line console progress); any `.csv` you
  drop into `tags/` becomes a source too (rich `name,category,count,"aliases"` format or
  one word per line). Local assets are merged in: your **wildcards** appear as
  `__name__` entries at top priority.
- **Client**: vanilla JS injected only when enabled (`gr.Blocks(head=…)`). Index built
  once — global popularity sort, cross-source dedup, **2-char prefix buckets, early
  exit** — then a dropdown under the caret: ↑/↓ navigate, **Tab/Enter** insert (current
  comma-delimited token replaced, underscores → spaces, `__wildcards__` kept verbatim),
  **Escape** closes. Aliases match too (shown in gray with the matched alias). Startup
  and per-keystroke timings logged in the browser console (`[tagac] ready in N ms`,
  rolling average per 50 keystrokes).
- **Zero-cost off**: `"tag_autocomplete": {"enabled": false}` → `cz_tags` never imported,
  nothing downloaded, no script injected.
- New generic helper `cz_core.download_with_progress` (atomic, 64 KB blocks, one-line
  progress) — also used by the inswapper/GFPGAN downloads from this version on.
- Files: `cz_tags.py` (new), `cz_assets.py` (`TAG_AC_JS`), `cz_ui.py`, `cz_core.py`,
  `cz_cli.py` (`tags/` served), `config-sample.txt`, `.gitignore` (`tags/`),
  `tests/test_tagac.py`.

## 1.3.0 — 2026-07-05 — Contextual suggestions for X/Y/Z value fields

- Each value field adapts to the axis picked in the neighboring dropdown: the
  **placeholder** shows contextual examples, and a **`⤵ suggest`** button inserts a
  ready-to-prune list — app lists for closed choices (Sampler, Schedule, Performance,
  Checkpoint incl. both folders, ESRGAN models), classic calibration values for numeric
  axes (Steps `4, 8, 12, 20, 28`, Guidance `0, 2, 3.5, 5`, Denoise `0.2, 0.3, 0.4`…),
  syntax hint for Prompt S/R.
- The fill button never overwrites a non-empty field; values containing commas/quotes are
  CSV-quoted so the inserted text re-parses exactly (round-trip tested).
- Case-insensitive partial matching at build time (from 1.2.0) completes the loop:
  suggestions can be shortened by hand (`uni` → `unipc`).
- Config: sub-key `"suggest": true` of the `xyz_grid` block; `false` = no buttons, no
  handlers, static placeholders.
- Files: `cz_ui.py`, `config-sample.txt`, `tests/test_xyz.py`.

## 1.2.0 — 2026-07-05 — X/Y/Z comparison grid

Compare parameter variations on an annotated contact sheet, powered by the job queue.

- **X/Y/Z grid panel** (accordion under the Job queue): pick 1–3 axes and their values
  (comma-separated; quotes protect commas). **Build grid → queue** turns every combo
  into a queued job; run/pause/reorder like any other jobs.
- **Axes**: Checkpoint, Sampler, Schedule, Steps, Guidance, Seed, ESRGAN model, Factor,
  Denoise, Tile, Refine tile, LoRA weight (applies to all active LoRAs), **Performance**
  (applies the whole preset), **Prompt S/R** (a1111-style search & replace: first value =
  search term, next values = replacements; validated against the prompt at build time).
- **Validation at build**: numeric casts, closed lists resolved case-insensitively (unique
  substring accepted, e.g. `uni` → `unipc`), duplicate axes rejected, combo count capped
  (`max_jobs`, default 100).
- **Contact sheets** (Pillow, no new dependency): one annotated sheet per Z value — X in
  columns, Y in rows, letterboxed cells (`thumb`, default 512 px), missing cells drawn as
  placeholders — saved under `<output>/xyz_<timestamp>/` and appended to the result
  gallery. Cells are accumulated across pause/resume, so a paused grid still ends with a
  complete sheet.
- Config block: `"xyz_grid": {"enabled": true, "max_jobs": 100, "thumb": 512}` (requires
  `job_queue`); `enabled=false` creates nothing (zero cost).
- Files: `cz_ui.py` (axes table, validation, plan builder, assembler, panel),
  `config-sample.txt`, `tests/test_xyz.py`.

## 1.1.0 — 2026-07-04 — Job queue

Queue up generations with different settings and run them unattended (e.g. overnight).

- **`+ Queue`** snapshots ALL current settings: the full Generate parameter set **plus the
  global model state** (checkpoint/transformer, active LoRAs + weights, sampler, schedule),
  so each job is self-contained and reproducible regardless of what is loaded later.
  The button label shows the pending count (`+ Queue (3)`).
- **Job queue panel** (accordion under the prompt area): readable labels
  (`txt2img · model · 1024x768 · 8 steps · seed 42 · x2 · "prompt…"`), select a job and
  **Up / Down / Remove / Clear**.
- **`Run queue`** executes jobs in order in the normal progress window; the session
  history and saved outputs accumulate as usual. Before each job the model state is
  restored through the existing setters, so **VRAM is purged automatically only when the
  model actually changes** between jobs (zero cost otherwise).
- **Stop pauses the queue**: the current job is interrupted (existing Stop behavior) and
  the remaining jobs stay queued — press `Run queue` again to resume. A failing job is
  logged (`[crispz][queue] …`) and the queue continues with the next one.
- Config block (`config.txt`): `"job_queue": {"enabled": true}` — set `false` to remove
  the panel entirely (no components, no handlers, zero cost).
- Files: `cz_ui.py` (panel + handlers + pure helpers), `cz_core.py` (`APP_VERSION`,
  module-prefixed logs), `config-sample.txt`, `tests/test_queue.py`.
- Limits (v1): the queue lives in memory (cleared on page reload); jobs are not editable
  in place (remove + re-queue); execution is sequential.

## 1.0.0 — 2026-07-04 — Baseline

Everything up to and including: unified Inpaint/Outpaint editor (brush / expand sides /
reframe, ~1 MP bound, harmonize), auto-upscale after generate, local BLIP captioner +
auto-describe, unified Z-Image checkpoint dropdown (+ extra folder, Performance
auto-sync), multi-LoRA, face swap + GFPGAN, remove background, Asset Browser (instant
open, day filter, placeholders), Ollama integration with offline fallbacks, CLI and
server mode.
