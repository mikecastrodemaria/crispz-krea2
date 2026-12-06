# crispz-krea2

> Krea 2 txt2img studio (a Fooocus-style fork of
> [crispz](https://github.com/mikecastrodemaria/crispz) via
> [crispz-studio](https://github.com/mikecastrodemaria/crispz-studio)).
> Current version: **1.17.1** — see [CHANGELOG.md](CHANGELOG.md).

![crispz-krea2 — Krea 2 creation studio](assets/screenshot.png)

A standalone Krea 2 **creation** tool, **100% local**, no ComfyUI /
SwarmUI. On top of crispz's upscaler it adds:

- **Text → Image** (`Krea2Pipeline`): generate from a prompt, with an optional
  **Upscale after generate** toggle (under the Generate button) that auto-chains each
  image through the ESRGAN upscale, no manual step. CLI equivalent:
  `--txt2img --upscale` (see README_CLI.md).
- **Image → Upscale** (the crispz pipeline): Real-ESRGAN, 4K tiling. **No diffusion
  refine here, and no 🎲 Vary**: diffusers has no `Krea2Img2ImgPipeline`, so the refine
  controls are hidden and the denoise is forced to 0 — the upscale is a pure ESRGAN
  enlargement. The family's img2img features live in the other forks.
- **Job queue**: `+ Queue` snapshots ALL current settings (incl. model, LoRAs, sampler)
  into a labeled job list; `Run queue` chains them unattended (overnight batches with
  different models/settings). **⏸ Pause finishes the current job then halts**;
  **Stop interrupts it mid-render and the interrupted job stays queued** (re-run
  entirely on resume) — either way no job is ever lost, the queue is saved to
  `cache/queue.json` after every change/job and **restored at startup**. VRAM
  is purged automatically only when the model changes between jobs.
- **X/Y/Z grid**: vary 1–3 parameters (checkpoint, sampler, steps, guidance, denoise,
  ESRGAN model, LoRA file, LoRA weight, Performance preset, **full Prompt (A/B test)**,
  Prompt S/R…) — every combo becomes a queued job and the run ends with an **annotated
  contact sheet** per Z value (X columns × Y rows) saved in the output folder and shown
  in the gallery. The values fields **autosuggest after 3 typed characters** (checkpoints
  and LoRAs validated at startup for those axes; `__wildcards__` on the Prompt axes),
  ↑/↓ + Tab/Enter, comma-separated segments respected.
- **Tag autocomplete** in the prompt/negative fields: suggestions as you type from tag
  CSVs (downloaded once into `tags/`; drop any `.csv` there to add a source) merged with
  your local `__wildcards__`. Dropdown under the caret, ↑/↓ + Tab/Enter, Escape;
  popularity-ranked, indexed (~sub-ms per keystroke).
- **Inpaint / Outpaint / Reframe** through the
  [AnyPaint LoRA](https://huggingface.co/yijunwang2/krea2-anypaint): diffusers has no
  `Krea2InpaintPipeline`, so the tab (Brush, Expand sides, Reframe-Contain) builds the
  LoRA's conditioning on the stock pipeline. The LoRA (229 MB) is fetched on first use.
  See [Inpaint / Outpaint](#inpaint--outpaint--the-anypaint-lora).
- **Remove Background** (rembg) and **Face Swap** with optional **GFPGAN restore**.
- **🔧 Auto face detailer: absent from Krea 2.** The detailer re-refines every face in
  img2img, which needs the pipeline Krea 2 does not have, so the box is hidden.
  `face_detailer*` stays in `config.txt` for the forks that share this code.
- **Models**: one **Krea 2 model** dropdown merging the official base repos
  (Turbo / Raw) with single-file `.safetensors` from a main **and** an optional
  extra folder, a **Transformer override** (a diffusers repo/folder),
  and **multi-LoRA** (configurable **1–10 slots** + trigger words). A Krea 2 LoRA
  carrying `.alpha` keys has them **folded into its up weights before the load**:
  diffusers' Krea 2 converter never consumes those keys (the load died on `state_dict
  should be empty at this point`) and never applied that scaling either. Files it already
  handles keep the untouched path, LoKr files are left to their own merge path, and a
  console line says what was repaired. Picking a model also
  auto-syncs the Performance preset. NB Krea 2: diffusers has no `from_single_file`
  for `Krea2Transformer2DModel`, so Civitai `.safetensors` load through **our own
  conversion** — the checkpoint (bf16 **or** ComfyUI FP8/INT8 "scaled", ConvRot
  included, dequantized to bf16) is converted ONCE to a diffusers folder in
  `cache/krea2_convert/` (config `convert_cache*`, ~26 GB per entry, LRU-pruned),
  then loads through the normal quantized path. First selection converts
  (minutes); next loads are normal. SVDQuant/NVFP4 remain unsupported.
- **Force aspect ratio on Upscale/img2img** (Settings > Aspect ratio): radio
  **Off** / **Crop to fit** (centre-crop, Fooocus-style) / **Extend (outpaint)** (the
  missing bands are painted by the AnyPaint LoRA).
- **Presets (Fooocus-style)** (Settings > ⭐ Presets): **save / load / update / delete**
  presets — a preset bundles prompt, styles, size, steps/CFG, sampler, checkpoint,
  transformer + LoRAs, and **Load** switches the model/LoRAs too. Stored in `presets/*.json`.
  A **basic preset is auto-created for every loadable model** (on startup and when you
  Refresh the checkpoint list) if it doesn't already exist yet — named after the model,
  with steps/CFG from its profile. Existing presets are never overwritten; skipped
  models get none.
- **Seed**: **♻️ Reuse last seed** (refills the real seed of the previous render) + **Fix
  seed** (no +1 per image). A random `-1` seed is resolved to a concrete value so it is
  actually saved in the metadata.
- **Advanced tab** — **metadata scheme** (`crispz` / **a1111** for **Civitai** upload
  compatibility), **read wildcards in order**, **also save pre-upscale image**, live
  **LoRA-slot count**, and the **Hugging Face token** (gated models).
- **PNG Info**: drop an image into *Input Image* to read its embedded **prompt + params**
  (crispz, **A1111/Civitai**, or ComfyUI) — **✨ Apply all** loads everything in one click
  (prompt, negative, seed, steps, CFG, size, sampler/schedule with A1111-name mapping),
  or send just the prompt / seed.
- **AI provenance (EU AI Act art. 50)**: PNG Info also shows a **Provenance** section —
  **C2PA / Content Credentials** manifests are read automatically (Firefly, ChatGPT,
  Gemini outputs carry them; signature state shown), and **🔍 Check invisible watermark**
  decodes a **TrustMark** watermark on demand (CPU, ~4 s first call then ~0.1 s). Set
  `provenance_watermark: "on"` to embed your own invisible TrustMark id (max 9 ASCII
  chars, `provenance_wm_id`) in every saved image — survives JPEG/WebP re-encoding.
  CLI: `--provenance -i img.png`. Both need `trustmark` / `c2pa-python`
  (`requirements-extra.txt`); absence of marks never means "not AI".
- **Ollama (optional)**: **Describe** (image→prompt, in a **style** you pick), **Improve
  prompt**, and **Vision Mix** (blend several reference images into one prompt). Models unload from VRAM after
  use. Without Ollama, **Describe** uses a local BLIP captioner (fully offline); **Improve** (prompt and negative, optional directives) needs Ollama.
- **Fooocus-style UI**: big contained preview + batch gallery (arrows + fullscreen),
  prompt + Generate + **Stop**, dark theme, Settings (aspect/performance/batch **1–30**),
  **277 styles** (search + hover previews), and a **crop editor** on every image input.
- **Asset Browser** (standalone gallery, new tab): opens **instantly** (indexing +
  thumbnails in the background, shimmer placeholder → real thumbnail); the thumbnail
  cache can live on a **fast disk** (`asset_browser.cache_dir`, e.g. `"D:/cache"`) when
  the output folder is on a slow HDD/NAS — cold-grid loads go from ~1 s to ~3 ms per
  thumbnail; images save into
  **`out/YYYY-MM-DD/`** date subfolders; a **subfolder sidebar** with counts + per-folder
  **hide** + a **Hidden** toggle (persisted), **defaults to today**; **metadata keyword
  search**, per-image copy/delete, NSFW blur; and **Outputs / LoRAs / Models** source tabs
  (models show a Civitai preview if one sits next to the `.safetensors`, else a placeholder
  + trigger words). A **🔎 Fetch from CivitAI** button (per model, in its lightbox) looks the
  model up by **SHA256** and pulls its **preview + trigger words + example images** (saved as
  `<name>.preview.png` + `<name>.civitai.json`), plus the **community consensus settings**
  (median steps/CFG, majority sampler — shown on the model card, and appliable in one click
  via **📊 Apply CivitAI recommended settings** in Models > Checkpoints). The fetch shows **live progress** (spinner +
  bar: real `Hashing… %` when the file must be hashed, then Querying / Downloading) with an
  inline ✅/⚠️ result. **Video examples are accepted too**: the video LoRAs (Wan, LTX…)
  illustrate themselves with `.mp4` "images" on Civitai — the preview and the search cards
  take the **first frame** (rendered as a JPEG by the Civitai CDN), and the example viewer
  **plays the video** (a ▶ badge marks them). **Example images are clickable** → a full-screen viewer shows each
  example **large with its generation prompt** (Copy prompt) and **← / →** to browse. A small
  **🖼️ icon** next to each **LoRA** dropdown and the **Krea 2 model** dropdown
  (Advanced) opens the Asset Browser **straight to that model's card** (its preview /
  trigger words / examples). A **🔄 Fetch all missing** button (LoRAs / Models tabs)
  enriches the whole folder in one go (same as the standalone `civitai_index.bat` /
  `.sh` — see below); models with a **newer version on CivitAI** get a **⚠ update** badge.
  The badge only counts versions published for the **same base model**:
  a LoRA whose page gains a Z-Image or FLUX release is not an update for your Krea 2
  Krea 2 copy.
  A **🖼 Rebuild ALL thumbnails (force)** button re-generates every thumbnail of the
  current tab from scratch (parallel, live progress) — for when a thumbnail is corrupt or
  you changed `thumbnail_size`.
  Plus a per-session history in the app. The **Output folder** can point
  anywhere (even another drive); a folder typed into the UI at runtime is auto-authorised,
  so the browser opens without a Gradio *"File not allowed"* error. (In `config.txt`, write
  Windows paths with `/` or `\\` — a single `\` is an illegal JSON escape.)
- **Metadata saved** with every image: PNG text chunk + EXIF (jpg/webp) + `.json`
  sidecar — prompt, negative, seed, steps, guidance, size, model, LoRAs, **applied
  style names**, and the **sampler/schedule**. **Dated, unique filenames** (date +
  tag + seed + size).
- **`config.txt`** for all defaults + the Ollama instruction strings.
- **Edit (references)**: instruction editing from a source image + a prompt, through
  the community Krea 2 edit LoRAs (fetched on first use). Same tab as in crispz-moss.
  Krea 2 has no native Omni pipeline; multi-reference composition stays klein's home
  ground.

Tabbed Gradio UI + scriptable CLI + persistent server (`--serve`).

> **CLI cheat sheet:** see **[README_CLI.md](README_CLI.md)** for one-block examples of
> every mode (txt2img, upscale, LoRA, Vision Mix, Remove BG, Reframe, Face Swap, server).

### Launchers (Windows)

| Script | What it does |
|---|---|
| `run.bat` | Standard local launch (127.0.0.1:7860). |
| `xyz_example.bat` | Ready-to-run **X/Y/Z grid** CLI example (`xyz_example.bat "your prompt"`) — 2×2 Steps × Guidance, prints the sheet path. Unix: `xyz_example.sh`. |
| `boot_check.bat` | **Smart boot diagnostic**, any GPU (RTX 50xx/40xx/30xx/20xx…): driver, and — the decisive check — whether the installed torch build actually has kernels for your card's `sm_XX`. That is what catches *"RTX 50xx + non-cu128 torch"* (`WinError 127 torch_cuda.dll`) **before** the app crashes, with the exact fix to run. Then reports VRAM and recommends CPU offload / tiling / resolution for *your* card, checks the diffusers pipelines and lists your real model folders (read from `config.txt`, not hardcoded). `--no-run` diagnoses without launching. **Offers GitHub updates first**: an `[UPDATE]` step lists the new commits and asks `Y/N` — no answer in 20 s means N, so the app never updates on its own. It is offered only when the update touches none of your local changes (see below). `--no-update` (or `CRISPZ_NO_UPDATE_CHECK=1`) skips it. |
| `boot_check_lan.bat` / `boot_check_web.bat` | Same diagnostic, then **LAN** (`0.0.0.0`) or **Cloudflare tunnel**. **Set a login first**: `"auth": "user:password"` in `config.txt` (or `--auth` / `CRISPZ_AUTH`) shows a login page and gates every route — without it, anyone with the URL can generate and browse/delete your images (see `SECURITY.md`). |
| `update.bat` / `update.sh` | **Update after a GitHub pull**: refuses a `git pull` that would touch a file you modified or overwrite a file present outside git (other local changes — `config.txt`, tests, untracked folders — are kept), reinstalls dependencies **only if the requirements file changed**, warns if `torch` was swapped (a transitive resolve can replace a `+cu128` build with a CPU wheel), re-runs the hardware check, verifies the app still imports, and lists **new config keys** added to `config-sample.txt` (your `config.txt` is never overwritten). `--no-pull` / `--force-deps` / `--shared`. |

They set `GRADIO_SERVER_NAME` / `GRADIO_SERVER_PORT` (Gradio reads them) and call `run.bat`.

**Updates at boot.** `boot_check.bat` (and its `_lan` / `_web` wrappers) fetches from
GitHub before the diagnostics (20 s at most: offline, it says so and moves on). With new
commits, it lists up to eight of them and asks `Y/N`; **Y** runs `update.bat` (pull,
dependencies only if the lock changed, torch and pipeline checks), then the boot goes on
with the new version. It offers an update only when it is safe (`_update_check.py`):

- none of the incoming commits touches a file you modified here — git would refuse;
- none adds a file already present here outside git — git would **overwrite** it without
  a word if it is ignored, and `tests/` is;
- your branch has no local commit missing from GitHub.

Otherwise it names the files in the way, starts the app untouched, and you commit or
stash them before running `update.bat`. Changes elsewhere (`config.txt`, your own tests,
a `wildcards/_backup-*` folder) never block: the pull keeps them.

**Cloudflare (private):** the web launcher reads `cloudflare.local.bat` (your tunnel
name/port) — this file is **gitignored**, never committed. Copy
`cloudflare.local.bat.example` to `cloudflare.local.bat` and fill it in. Leave
`CF_TUNNEL` empty for an ephemeral `*.trycloudflare.com` quick tunnel (no personal
config). Needs `cloudflared` (`winget install --id Cloudflare.cloudflared`).

> Roadmap status: **Phase 3** (FaceSwap) is implemented and works. Omni
> multi-reference and img2img are **not** on this fork's roadmap: the
> pipelines do not exist for Krea 2 in diffusers (inpaint runs through the AnyPaint
> LoRA instead). For a reference image, use
> crispz-klein (native multi-reference) or crispz-studio / crispz-krea (img2img).
> See the parent crispz repo for the upscale internals.

## Configuration (`config.txt`)

All defaults and the Ollama prompt strings live in a JSON config. The repo ships a
generic **`config-sample.txt`**; copy it to **`config.txt`** (your local copy,
gitignored) and edit that:

```bash
cp config-sample.txt config.txt    # Windows: copy config-sample.txt config.txt
```

Load order: `config.txt` → `config-sample.txt` → built-in defaults. See
**`config_modification_tutorial.txt`** for every key (filename pattern, Ollama
prompts, the Omni / FaceSwap model paths, etc.).

## Styles, Describe & Improve (Ollama)

- **Styles** tab (Advanced): 277 Fooocus/SDXL styles, a **search** box and a
  **thumbnail preview** gallery. Selected styles wrap your prompt and merge their
  negatives. (Sample thumbnails live in `styles/samples/`, local only.)
- **Third-party style catalogs** (`tools/omniforge_import.py`): imports a ComfyUI style
  pack into crispz's own systems, so the custom node is never needed. Built for
  *OmniForge Krea2 MegaStyles* (CivitAI 2793545): 1500 style recipes become 12
  `styles/omniforge_<family>.json` files in the picker, and its ~17.5k structured records
  (locations, events, creatures, protagonists, villains, costumes, props, cameras,
  palettes, weather...) become 45 `of-*.txt` wildcards. The wildcards reproduce the
  node's own random-style modes, except reproducible per seed and replayable from the
  sidecar:

  ```
  ... both facing one another, __of-style__, __of-palettes__, shallow depth of field
  ```

  It writes to the wildcard folder the app actually reads (`wildcards_dir`, which may
  point at another crispz fork), not blindly to `./wildcards`. The **converted data is
  not versioned** — that pack is `allowDerivatives=False, allowNoCredit=False`, so
  `styles/omniforge_*.json` is gitignored (the wildcards already were) and only the
  importer is committed. Credit the pack's author for anything you publish from it.

  ```powershell
  .venv\Scripts\python tools\omniforge_import.py --src "<unpacked pack>" --dry-run
  ```

  A **`OmniForge balanced random` preset** (`presets/`) reproduces the node's *Balanced
  Random Families* mode: `__of-style-balanced__` is a nested wildcard that draws one of
  the 12 families uniformly, then a style inside it, so no family drowns the others the
  way a flat draw over 1500 does. It sets only the prompt and the negative, so model,
  size and steps stay as they are.
- **Style hover previews** (`tools/style_thumbs.py`): the Styles tab already shows a
  thumbnail on hover (`build_ui()` maps each name to `styles/samples/<stem>.jpg`), but
  that folder ships empty and an imported catalog has no upstream thumbnail pack. This
  renders them: one FIXED subject and one FIXED seed through every style, so the preview
  shows the style's effect and nothing else. Small and few-stepped — a preview, not a
  render — and **incremental**, so Ctrl-C and re-run resumes.

  **Set `CZ_OFFLOAD=none`.** Measured on an RTX 5090 (512px, 8 steps): ~50 s/img with the
  default `model` offload against **~4.3 s/img** without, i.e. ~20 h versus ~1 h 50 for
  the 1500. With `model`, the denoise loop is only ~11 s of the 50 — the rest is moving
  the transformer across PCIe on every call. The fp8 transformer is 22.8 GB, so a 32 GB
  card keeps it resident. On a smaller card `none` skips the auto VRAM test and spills
  silently (50-100x slower, no error), so read the printed rate on the 2nd or 3rd image
  before walking away.

  ```powershell
  $env:CZ_OFFLOAD="none"; .venv\Scripts\python tools\style_thumbs.py --filter "OF "
  ```

  `styles/samples/` is gitignored, so the renders stay local. Note that the thumbnail
  stem is now sanitized (`style_sample_filename`): the legacy Fooocus rule left `:` and
  `&` in the file name, and `:` is illegal on Windows — imported styles could never have
  had a preview. The legacy stem is still tried first, so existing sample packs keep
  working.
- **Describe** (Input Image → Describe): turns an image into a prompt with an Ollama
  **vision** model (detected when the page loads, vision-only list, the last one picked
  is remembered), or with the **caption model** when Ollama is off or fails.
  **Prompt AI → Describe style** sets what the model is asked for:

  | Style | For |
  |---|---|
  | **Prompt (prose)** (default) | rebuilding the image: medium and style first, then subject, clothing, pose, setting with positions, camera, lighting, palette, era, mood; a sign or title quoted once |
  | Prompt (tags) | a comma-separated tag list, most important first |
  | Photo (technical) | shot size, lens, depth of field, lighting setup, grading, grain |
  | Art & style | medium, technique, line work, palette, movement |
  | Composition & layout | where everything sits: planes, left/right, horizon, framing |
  | Character sheet | the main character, head to toe, to draw it again |
  | Text & typography | every legible line quoted, with its font, size, color and place |
  | Dataset paragraph | a training caption: subjects, objects, setting, era, medium, style, then the aspect ratio (after Captionz) |
  | Short caption | one sentence |

  **Length** goes from 60 to 300 words, and the accordion under it shows the exact
  instruction sent. A personal `ollama_describe_prompt` in `config.txt` adds a *Custom
  (config.txt)* style. *Prompt (prose)* is the measured one (2026-09-11, Agents-A1-4B and
  muse-glimmer, each description regenerated by crispz-klein at the same seed): naming the medium
  first keeps a drawing a drawing, and a quoted text comes back clean only when it is
  given in one piece; asking for the era (measured 2026-09-12) raised the portrait's
  fidelity from 0.54 to 0.65 on both models. The other styles follow the same rules. A small vision model
  (Agents-A1-4B, 3.3 GB) describes in 1-5 s next to the image model; a 28B one
  (muse-glimmer, ~21 GB) is richer but needs the GPU to itself.
- **Improve prompt**: rewrites the current prompt richer, same subject and intent, no
  generic filler. The input **format** is detected in code and kept: a tag list stays a
  tag list, prose stays prose (`ollama_improve.format`: auto | tags | prose | off). The
  `{a|b|c}` variant groups and `__wildcards__` are protected; the console says so if a
  model drops them anyway.
- **Improve negative**: expands and tidies the negative prompt, keeping every term
  already there. On an **empty** box it starts from a standard negative
  (`ollama_improve.default_negative`); if Ollama is down, that negative is inserted as
  is, with a warning.
- **Directives**: the small **✎** button next to each Improve opens a box for your own
  instructions for ONE rewrite ("more cinematic, under 60 words, in French"); they win
  over the built-in rules and are never saved. The plain Improve button still works in
  one click.
- **Model**: Advanced → **Prompt AI** → *Improve model* lists **every** installed model
  (a text model is enough). Empty = `ollama_improve.model`, else the first installed
  model.
- **Without Ollama** Improve does nothing and says why (Ollama stopped, no model, empty
  answer from a reasoning model) — the text is left untouched.
- **Config** (`config.txt`): the `ollama_improve` block — `enabled`, `endpoint` (empty =
  the Ollama URL), `model`, `timeout`, `temperature`, `keep_alive` (0 = unload right
  after the answer, the GPU is shared with generation), `positive_instruction`,
  `negative_instruction`, `default_negative`, `format`. A custom `ollama_improve_prompt`
  is still honored. The Ollama transport uses `127.0.0.1` (a `localhost` URL is
  rewritten) and ignores system proxy variables.
- **Caption model** (Prompt AI): the Describe fallback (the Auto-describe toggle it also
  serves belongs to the Inpaint / Outpaint tab). `blip-large` (default, richer) · `blip-base` (lighter), local,
  downloaded on first use — or `ollama:<model>`, one of your Ollama vision models (listed
  once Ollama is detected): pick a small one, it runs right before the image model; BLIP
  takes over if Ollama fails. Set by `caption_model` in `config.txt` too.
- Ollama calls send `ollama_num_ctx` (8192) and cap answers at `ollama_num_predict` (700
  tokens); Describe runs at `ollama_describe_temperature` (0.3). A Modelfile default
  context can be 131 072: twice the VRAM for nothing.

## Using a reference image (multi-reference status)

**Not available on Krea 2 — img2img.** There is no `Krea2Img2ImgPipeline` in
diffusers, so a reference image cannot guide the diffusion by denoise strength: the
Upscale tab enlarges with ESRGAN only. For a true img2img, use crispz-studio,
crispz-krea or crispz-qwen-edit; for multi-reference, crispz-klein.

**Available now — Edit (references).** Input Image → **Edit (references)** tab: one
source image + an instruction, through a community edit LoRA. See
[the section below](#edit-references--instruction-editing-through-the-community-edit-loras).

**Available now — Vision Mix.** Input Image → **Vision Mix** tab: drop up to 4
references, then either *"Vision Mix → prompt"* (fills the prompt) or
*"Vision Mix & Generate"* (one click: blend + generate). A vision model captions
each image and the LLM merges them into ONE prompt (e.g. person + outfit +
setting). Needs Ollama with a real vision model (llava, qwen-vl, …) set in
Advanced → Prompt AI. The merge instruction is `ollama_compose_prompt`, and
`ollama_vision_blocklist` hides models that wrongly claim vision — both in
`config.txt`. Vision Mix blends ideas/style, not exact pixels (that's what the
true Omni model, kept for later, will do).

**Multi-reference compose (person + outfit, etc.)** needs a model that can read
several reference images. The state of play for Krea 2:

| Approach | Status for Krea 2 |
|---|---|
| **Omni / instruction editing** | no pipeline in diffusers, but reachable through the community edit LoRAs — see below |
| **img2img** | **no pipeline** (`Krea2Img2ImgPipeline` does not exist) |
| **ControlNet** | **no pipeline, no model** |
| **IP-Adapter** | **none** (an SDXL-family component) |

So Krea 2 has two image-driven paths: **Edit (references)**, which reads the pixels of
one source image (two at most), and **Vision Mix**, which works at the *prompt* level: it
describes your references and merges them into one text prompt. For anything else, the
family's other forks are the place: crispz-klein composes several references natively,
crispz-studio / crispz-krea / crispz-qwen-edit do img2img.

### Edit (references) — instruction editing through the community edit LoRAs

"Krea 2 cannot edit" is true of **diffusers**, not of the model. The community edit LoRAs
([conradlocke/krea2-identity-edit](https://huggingface.co/conradlocke/krea2-identity-edit))
teach it to read a source image, and `cz_krea2_edit` builds the conditioning they expect.

![Edit (references): the source, an aligned edit, a beside edit, and the next txt2img](assets/edit_references.jpg)

*Left to right: the source in Ref 1; "Change her jacket to a bright red leather jacket."
with the reference **aligned** (pose and framing kept); "The same woman sitting on a park
bench, full body shot." with the reference **beside** (identity kept, pose free); and the
txt2img that followed, with the edit LoRA swapped back out. Identity edit v2, Turbo fp8,
8 steps, guidance 0, 832x1216.*

**In the UI.** Tick **Input Image**, open the **Edit (references)** tab (the same tab as
in crispz-moss):

1. Drop the image to edit in **Ref 1**. **Ref 2** is optional: a subject to place into the
   scene of Ref 1.
2. Write the instruction in the main prompt: describe the result, in English
   (*"Change her jacket to a red leather jacket"*, *"The same woman sitting on a park
   bench, full body shot"*).
3. Click **Edit (Ref 1 + prompt -> image)**. The main **Generate** button does the same
   when *Input mode* is on *Edit (references)*.

| Control | What it does |
|---|---|
| **Edit LoRA presets** | *Identity edit v2* (the same person in a new pose, outfit or place) or *General edit v2* (add, remove, recolor, relight, restyle). `✓` = on disk, `⬇` = downloaded from Hugging Face on the first selection (about 1.8 GB each, into `<loras_dir>/_hf-edit`; a copy already in your LoRA library is used where it is). On *None*, the edit LoRA of your own LoRA slots is used when there is one, otherwise *Identity edit v2*: an edit never runs without an edit LoRA. |
| **Edit LoRA weight** | The preset's weight (1.0 advised). |
| **Use example prompt** | Puts the preset's example instruction in the prompt. |
| **Reference placement** | *Aligned*: the source sits on the output's own grid, so the pose and the framing are kept (change a detail, an outfit, a background). *Beside*: the identity is kept, the pose and the framing are free. With two references the layout is fixed (Ref 1 aligned, Ref 2 beside). Remembered. |
| **Output size from Settings** | Off: the result takes Ref 1's ratio, at Ref 1's size capped to `edit_max_edge` (1280 px) on its longest side. On: the Width / Height of Settings. Remembered. |
| **Check edit LoRA availability** | Says which presets are on disk, without downloading anything. |

The edit LoRA is applied **for the edit only**, on top of your LoRA slots: the next
txt2img swaps it back out (PEFT hot-swap, no model reload). Steps and guidance come from
Settings: 8 steps and guidance 0 on a Turbo checkpoint; a guidance above 0 makes the
negative prompt count and costs about 3x the time. **Image number**, **Upscale after
generate** (ESRGAN), the job queue and the metadata work as in txt2img (`mode: edit`, the
references and the placement are recorded). The whole picture is redrawn: small texts and
fine detail of the source can change. Measured on a 32 GB card with the Turbo fp8
checkpoint at 832x1216: 17 to 21 GB of VRAM at peak with one reference, 25 GB with two,
about 28 s per edit (the first one of a session takes longer: it loads the LoRA and the
vision tower).

The presets can be extended or trimmed in `config.txt` (`edit_loras`, `edit_loras_dir`).
The same path serves the family CLI protocol: `czp edit` (see below) and
`caps.supports.edit`.

**From Python or the command line.** `cz_pipeline.generate_edit()` is the low-level entry
point (the tab goes through `cz_pipeline.generate_omni()`, which adds the LoRA handling
and the output-size rule), and `tools/edit_smoke.py` wraps it:

```
python tools/edit_smoke.py --image source.jpg --prompt "the same woman, in a Paris cafe"
```

Loading the LoRA on the stock pipeline is **not** enough: `Krea2Pipeline.__call__` has no
image parameter at all. The edit lives in the conditioning, which has two halves and needs
both:

- **Appearance** — the source is VAE-encoded and *prepended* to the token sequence as
  `[ text | ref(s) | target ]`. Nothing marks those tokens: no mask, no flag, no separate
  timestep. The only difference is the `frame` axis of the RoPE coordinates (refs at frame
  1..N, target at frame 0). The LoRA is what learned to read frame 1 as "the reference".
- **Semantics** — the instruction is encoded *with* the image through Qwen3-VL. The VAE
  tokens carry appearance; this carries scene semantics ("the man on the left"). Skipping
  it costs a lot of quality, silently.

Two things made this cheap here: the RoPE frame axis already exists and was unused, and
Krea 2's own `text_encoder` **is** a full Qwen3-VL *including the vision tower* (315 of its
713 tensors), which the text-only path never touches. So no fork of diffusers and no extra
weights — only the LoRA.

One small dependency: Krea 2's repo ships a tokenizer but no image preprocessor, so the
processor **config** (a few kB, no weights) is read from `Qwen/Qwen3-VL-4B-Instruct` and
paired with Krea 2's own tokenizer. Override the source with the `KREA2_EDIT_PROCESSOR`
environment variable (an HF repo id or a local folder) if you run offline without it cached.

```python
import cz_pipeline as P
from PIL import Image
P.set_loras([("krea2_identity_edit_v2.safetensors", 1.0)])   # REQUIRED
img = P.generate_edit(Image.open("source.jpg"),
                      "the same woman, sitting in a Paris cafe, morning light",
                      1024, 1024, 8, seed=1234)
```

Settings worth knowing (`edit_grounding_px` / `edit_fit_mode` in `config.txt`):

| Knob | What it does |
|---|---|
| `grounding_px` (768) | Longest side of the source fed to Qwen3-VL. Lower = the instruction lands harder, higher = the likeness holds better. Trained with 384–768px jitter. |
| `fit_mode` (`fit`) | Source geometry. `fit` is the v1.2+/v2 training-matched path, `crop` the v1/v1.1 legacy one. |
| `ref_positions` (`aligned`) | `aligned` pins the reference onto the output layout (how it was trained). `beside` unpins it, so a person restages more freely. `bag` is experimental. |

Limits, honestly: **`ref_boost` is not supported** (the fidelity dial is an `(L, L)`
additive attention bias, and diffusers only takes a `(B, 1, 1, L)` key-padding mask — a
value other than `1.0` is refused rather than silently ignored). Identity Edit is **not** a
general editor: use the general-edit LoRA for removals and recolors. Generate at **2 MP or
less**. Loading both LoRAs at 1.0 produces noise (~0.6 each). And the V2 weights are
**non-commercial** — check the model card before shipping anything.

How far this is verified: `tests/test_krea2_edit.py` pins the source geometry, the RoPE
coordinates and the whole denoise sequence against a miniature `Krea2Pipeline` (which frame
each token sits on, references kept clean, only the target stepped, the negative grounded
on the same image), and `tests/test_edit_tab.py` pins the tab's side (the presets, the
LoRA applied for the edit only, the output size, the queue snapshot). Likeness on real
weights is judged by eye — it was not compared against the reference ComfyUI nodes.

### Reference (Omni) — replaced by Edit (references) on Krea 2

The family's **Reference (Omni)** tab points a native Omni/Edit model at up to four
references. Krea 2 has no such model, so on this fork the same tab shows as
**Edit (references)** and runs the edit LoRAs described above. The `zimage_omni_model`
config key is still there because the apps share this code — set on Krea 2, it changes
nothing. Multi-reference composition is crispz-klein's ground.

It runs like txt2img: **Image number** makes a batch (each image with
seed + i, variants and wildcards drawn per image), **Upscale after generate** chains
each image through ESRGAN + refine, and the face / hand **detailer** runs on the final
image.

## Job queue

Queue several generations with different settings and run them unattended.

- **`+ Queue`** (under the prompt area) freezes a complete snapshot: every Generate
  setting **plus the current model state** (checkpoint/transformer, LoRAs + weights,
  sampler/schedule). Jobs are self-contained — you can change the model afterwards, each
  job restores its own. The button shows the pending count.
- **Job queue panel** (accordion): labeled list, select a job, **Up / Down / Remove /
  Clear**, then **`Run queue`** to execute in order (normal progress bar, history and
  file saving as usual).
- **Stop = pause**: the current job is interrupted, remaining jobs stay queued; press
  `Run queue` to resume. A failed job logs `[crispz][queue] …` and the queue continues.
- VRAM purge between jobs happens **only** when the model actually changes (the existing
  model-cache invalidation does the work — zero cost for same-model series).
- Config (`config.txt`): `"job_queue": {"enabled": true}`. Set `false` to remove the
  panel entirely (no components created, zero cost).
- v1 limits: in-memory queue (cleared on page reload), sequential execution.

## X/Y/Z grid

Compare parameter variations side by side on an annotated contact sheet.

1. Open **X/Y/Z grid** (accordion under the Job queue), pick the **X axis** (and
   optionally Y and Z) and type the values, comma-separated — quotes protect commas
   (`"red, bright", blue`). The field's placeholder adapts to the chosen axis, and the
   **`⤵ suggest`** button pre-fills it (app lists for closed choices, calibration values
   for numeric axes) — it never overwrites what you already typed.
2. **Build grid → queue**: every combo becomes a job in the Job queue (validated first:
   numbers cast, closed lists matched case-insensitively — `uni` resolves to `unipc` —
   combo count capped by `max_jobs`).
3. **Run queue**. When the grid has run, one **annotated sheet per Z value** (X in
   columns, Y in rows, 512 px cells, missing cells drawn as placeholders) is saved under
   `<output>/xyz_<timestamp>/` and appended to the result gallery. Pause/resume keeps the
   collected cells, so the final sheet is complete.

Axes: `Checkpoint`, `Sampler`, `Schedule`, `Steps`, `Guidance`, `Seed`, `ESRGAN model`,
`Factor`, `Denoise`, `Tile`, `Refine tile`, `LoRA` (swap the file in LoRA slot 1),
`LoRA + weight` (swap file *and* weight), `LoRA weight` (all active LoRAs),
`Performance` (applies the preset), `Prompt S/R` (first value = search term, then its
replacements; the term must exist in the prompt).

**Comparing LoRA epochs.** The `LoRA` axis swaps the *file* in slot 1 while keeping the
weight you set in the Models panel — what you want when the same LoRA was trained over
several epochs, or re-uploaded as several CivitAI versions. Hit **`⤵ suggest`** to drop
the full list of available LoRAs into the field, then delete the ones you don't want to
compare. Names match like every other closed list: any unambiguous fragment works, so
`e000020` is enough — an ambiguous or unknown one is rejected at **Build** time, not
mid-series. `None` is a valid value for a LoRA-free control cell, and other active slots
are left untouched. `LoRA + weight` varies both at once, written `name:weight`
(`ollie_e10:0.6, ollie_e20:0.9`) — the suggest button pre-fills each entry with the
current weight, so you only edit the numbers. Cell labels show the base name without
extension, trimmed from the *left* so the `_e000020` suffix that tells your epochs apart
stays visible.

Config (`config.txt`): `"xyz_grid": {"enabled": true, "max_jobs": 100, "thumb": 512}` —
requires `job_queue`; `enabled=false` removes the panel entirely.

Also available from the CLI: `--txt2img --xyz "Steps=4,8,12" --xyz "Guidance=0, 3.5"`
(see README_CLI.md) — same axes and validation, Ctrl+C assembles a partial sheet.

## Variants `{a|b|c}` (prompt and negative)

A prompt can carry *dynamic prompts* variant groups: one option is picked per image.

```
{a|b|c}            one option, picked at random (seed-bound) or in order
{a|}               an empty option: one chance in two of nothing
{2$$a|b|c}         two distinct options, joined with ", "
{1-3$$a|b|c}       between one and three options
{2$$ and $$a|b|c}  custom separator between the picked options
{a|{b|c}}          groups nest, innermost first
```

- **Seed-bound**: same seed, same prompt, same picks. Each image of a batch has its own seed (base + i), so a batch explores the options. A prompt **without** any group makes no random draw: existing prompts and seeds give the same image as before.
- **In order**: the *Read wildcards in order* checkbox (config `wildcards_in_order`) applies to groups too. Image *i* of the batch takes option *i % n* (with CLI `--xyz`, *i* is the cell number).
- **Before `__wildcards__`**: groups resolve first, so a placeholder written in an option that is not picked is never read. A wildcard line may itself contain groups.
- **Negative prompt**: expanded too, with its own draw (editing the positive does not change the negative picks).
- **Where**: UI **Generate** (txt2img, img2img, Reference (Omni)), the **Inpaint / Outpaint** tab, the **job queue** and the **X/Y/Z grid** (the *Prompt S/R* axis works on the raw text, groups included), the **CLI** (`--prompt`, `--negative`, `--xyz` per cell, `--serve`) and the **`czp` protocol** (img2img, Omni and Inpaint stay hidden on Krea 2; their handlers are wired the same way). A style `{prompt}` placeholder is never taken for a group (a group needs a `|` or a `N$$` prefix).
- **`<lora:...>` tags** (read by the `czp` protocol) are taken from the expanded text: a tag inside an option only applies when that option is picked.
- A seed `-1` is resolved to a concrete value **before** expanding (Omni, the Inpaint tab, the CLI and `czp upscale` included), so the picks are replayable and the seed is written to the metadata. The metadata stores the **expanded** prompt.
- The console logs every expansion: `[crispz][Variants] a {red|blue} car -> a red car`.

## Tag autocomplete (prompt fields)

Suggestions appear under the caret while typing in the **prompt** and **negative**
fields (from 2 typed characters in the current comma-delimited token).

- **Keys**: ↑/↓ navigate · **Tab / Enter** insert · **Escape** close · click works too.
  Inserted tags get underscores replaced by spaces; `__wildcard__` entries are kept
  verbatim.
- **Sources**: the CSVs in `tag_autocomplete.sources` are downloaded **once** into
  `tags/` (atomic, with console progress). Drop any extra `.csv` in `tags/` to add a
  source — rich format `name,category,count,"alias1,alias2"` or one word per line.
  Your **wildcards** are merged in as `__name__` entries with top priority. Aliases
  match too (shown alongside the tag).
- **Performance**: the index is built once in the browser (popularity sort, dedup,
  2-char prefix buckets, early exit at `max_results`). Timings are logged in the
  browser console: `[tagac] ready in N ms` and a rolling per-keystroke average.
- Config (`config.txt`):
  `"tag_autocomplete": {"enabled": true, "max_results": 8, "sources": [<urls>]}` —
  `enabled=false` downloads nothing and injects no script (zero cost).

## Inpaint / Outpaint — the AnyPaint LoRA

diffusers has no `Krea2InpaintPipeline`. The **Inpaint / Outpaint** tab runs on
[yijunwang2/krea2-anypaint](https://huggingface.co/yijunwang2/krea2-anypaint), a rank-32
LoRA that teaches Krea 2 to repaint a masked area. It is downloaded into `loras_dir` on
first use (229 MB), applied hot for the call on top of your LoRA slots and swapped back
out by the next render — no model reload. The weights are under the Krea 2 Community
License; the repo's own `pipeline.py` is **not** executed (no `trust_remote_code`), its
conditioning is rebuilt in `cz_krea2_anypaint.py` on the stock `Krea2Pipeline`.

- **Brush (inpaint)**: paint the area, describe what goes there. Only a crop around the
  painted area goes through the diffusion (the mask plus half its size of context, worked
  between ~0.6 and ~1 MP), then it is put back into the untouched original with a
  feathered join — the rest of the picture keeps its pixels, whatever its resolution.
- **Expand sides (outpaint)** and **Reframe → Contain**: the source is placed in a larger
  canvas and the new bands are painted. **Reframe → Cover** is still a plain centre crop.
- **Force aspect ratio → Extend (outpaint)** (Settings) uses the same engine.
- **Strength**: 1.0 paints from noise; lower values start from the existing pixels noised
  to that level (they keep the shape of what was there). Steps and guidance follow the
  model (Turbo: 8 steps, guidance 0).
- The mask is **binary** (the LoRA was trained on hard masks): a soft brush edge is
  thresholded. A 32 px band around the painted area is left free for the model to draw
  the join.
- An **edit LoRA** left in a slot sits out for the call (its conditioning uses the same
  reference frame); style LoRAs stay active. Needs the **Euler** sampler.
- **Harmonize** is an img2img pass, which Krea 2 does not have: the box is hidden.

CLI: `--inpaint-mask`, `--expand`, `--reframe W:H --reframe-fit contain`,
`--force-ratio-mode extend`. Protocol: op `inpaint`.

How it works, for the curious: the canvas with the painted area flattened to its median
colour is the *reference* (≤ 384 px). Its tokens go through the transformer alone, once,
at flow time 0; the keys/values each block computes for them are then appended to every
attention of every step (AI-Toolkit's `kv_cache`), and the same image grounds the prompt
in Qwen3-VL. After each step the tokens outside the mask are put back from the source at
the noise level the sampler has reached.

## Face Swap — post-process  *(Phase 3, optional)*

Input Image → **Face Swap** tab: a source face + “Apply face swap to result”.
Works on the txt2img renders (the only mode here). The installer sets up the deps by
default (`insightface` + `onnxruntime-gpu`); skip with `install.bat --no-faceswap`,
or install manually:

```bash
.venv/Scripts/python -m pip install -r requirements-faceswap.txt
```

and an **inswapper model**: drop `inswapper_128.onnx` in the `faceswap/` folder
(auto-detected), or set `faceswap_model_path` / `faceswap_model_url` in `config.txt`.
The face-detection model (buffalo_l) downloads automatically on first use. If the
dep/model is missing, the run still succeeds and the report says `faceswap skipped`.

> The inswapper weights are not redistributed here (license). Get them from a
> Hugging Face mirror, e.g. `ezioruan/inswapper_128.onnx`. Local model files
> (`faceswap/`, `*.onnx`) are gitignored.

### Blending quality

inswapper produces a **128 px** face and insightface pastes it back through a plain
**rectangle**. That rectangle is blind to what is in front of the face: a hand, food,
a microphone or a strand of hair falling over the mouth gets painted over by the
generated pixels. crispz-krea2 therefore does its own compositing, with four passes
you can toggle under *Face Swap → Blending quality* (all on by default):

| Setting | What it fixes | Model (auto-downloaded) |
|---|---|---|
| **Occlusion mask** | objects *in front of* the face are preserved | `dfl_xseg.onnx` |
| **Face-region mask** | no bleed onto hair, neck, clothes, background | `bisenet_resnet_34.onnx` |
| **Colour match** | skin tone / exposure differences between source and target | — |
| **Restore** | the soft 128 px swap, re-synthesised at 512 | `codeformer.onnx` or `gfpgan_1.4.onnx` |

The occlusion mask is the important one: without it, any shot where something touches
the face comes out broken around the mouth. Each model is fetched once into `faceswap/`
and can be pointed elsewhere via `faceswap_occluder_path` / `faceswap_parser_path` /
`faceswap_codeformer_path`. If one is unavailable the pass is skipped with a log line —
the swap still runs. Total cost is about **90 ms per face** on GPU.

The enhancer is `codeformer` by default (`faceswap_restore_model`); its
`faceswap_restore_fidelity` goes from 0 (maximum detail, more generative) to 1 (maximum
fidelity to the swapped pixels) — 0.5–0.7 suits a 128 px swap. GFPGAN ignores it.

> **Not the same thing as Fooocus's “FaceSwap”.** Fooocus conditions the *diffusion*
> on a face embedding (IP-Adapter face), so the whole image is generated coherently and
> occlusion can never break — but the identity is only approximate, and it cannot be
> applied to an existing image. The swap here transfers the *exact* face as a
> post-process. Different trade-offs, not a better/worse pair.

### Where the swap runs, and what it replaces

The swap is the **last** step of a render. The order is: generation (txt2img) →
**Upscale after generate** → face / hand **detailer** (absent on Krea 2, it needs
img2img) → **face swap**. It runs on every image of a batch, and each swapped image is saved as its own
file, tagged `faceswap`. Two consequences:

- **Turn the face detailer off when the swap is on.** The detailer re-renders faces at
  a larger size, then the swap replaces them anyway: the time is spent for nothing, and
  an identity the detailer drifted is not the one you asked for.
- **Every face found in the result is replaced** by the source face (the largest face
  of the source image). On a group shot, everyone gets the same face.

### One set of models for every crispz app

The five files are the same in every app of the family (about 1.43 GB in total):
`inswapper_128.onnx` (the swap), `codeformer.onnx` and `gfpgan_1.4.onnx` (restore),
`dfl_xseg.onnx` (occlusion mask), `bisenet_resnet_34.onnx` (face-region mask). If
another crispz app already has them, either copy its `faceswap/` folder into this one,
or point `faceswap_model_path`, `faceswap_codeformer_path`, `faceswap_restore_path`,
`faceswap_occluder_path` and `faceswap_parser_path` in `config.txt` to that folder, so a
single copy serves every app. A missing auxiliary model is fetched once from the
facefusion repository on Hugging Face; `inswapper_128.onnx` is never downloaded unless
you set `faceswap_model_url`.

## Try-on and casting: Reference (Omni) + face swap

Krea 2 has no multi-reference pipeline: the **Edit (references)** tab reads one source
image (two at most), so dressing a person with a garment from a product shot, or
changing a head, is done in
crispz-klein ([Try-on and casting](https://github.com/mikecastrodemaria/crispz-klein#try-on-and-casting-reference-omni--face-swap)). The face swap works here on its own,
on txt2img renders: turn the face **detailer off**, turn **Apply face swap to result**
on, and the face of the source image replaces every face of the render.

## Text -> Image

```bash
# Generate only
python app.py --txt2img --prompt "a serene mountain lake, cinematic" \
    --gen-width 1024 --gen-height 1024 --gen-steps 8 --seed 42 \
    --save-mode local --output-dir out

# Generate then upscale (ESRGAN only: Krea 2 has no diffusion refine)
python app.py --txt2img --prompt "portrait of an old fisherman" --upscale \
    --factor 2 -m 4x-ClearRealityV1_Soft.safetensors \
    --save-mode local --output-dir out
```

In the UI, use the **Text -> Image** tab. Krea 2 Turbo runs at `guidance 0` with few
steps (8 is a good default); `--denoise` is accepted but ignored, there being no refine.

## Civitai / single-file Krea 2 model

```bash
# Pass a .safetensors directly as the model (treated as the transformer)
python app.py --txt2img --prompt "..." \
    --zimage-model "D:/models/zimage_civitai.safetensors"

# Or keep an HF/diffusers base and override only the transformer
python app.py --zimage-transformer "D:/models/zimage_civitai.safetensors" ...
```

NB Krea 2: a Civitai `.safetensors` given to the flags above is **converted on
first load** to a diffusers folder (`cache/krea2_convert/`, see `convert_cache*`
in config) — bf16 and ComfyUI FP8/INT8 "scaled" (ConvRot included) both work;
`.gguf` ComfyUI-GGUF files (arch 'krea2') convert the same way
(dequantized to bf16); SVDQuant files are refused with a clear message.

### Turbo vs Base (`--guidance`)

Krea 2 comes in two variants that need opposite inference settings:

| Model | Guidance | Steps |
|---|---|---|
| **Krea-2-Turbo** (distilled) | `--guidance 0` (default) | ~8 |
| **Krea-2-Raw** (undistilled mid-training) | `--guidance 4.5` | ~28 |

Careful with the convention: Krea 2 counts its guidance as `cfg - 1`, so `0` means no
guidance at all (one forward per step) and `4.5` is a real CFG (two forwards, ~7x the
cost of the Turbo). A CivitAI recipe that says "cfg 1" therefore becomes `0` here — the
**Apply CivitAI recommended settings** button does that conversion for you.

```bash
# Turbo (the default choice)
python app.py --txt2img --prompt "..." --zimage-model "krea/Krea-2-Turbo" \
    --gen-steps 8 --guidance 0 --save-mode local --output-dir out

# Raw (needs a real CFG + more steps; mostly for LoRA training)
python app.py --txt2img --prompt "..." --zimage-model "krea/Krea-2-Raw" \
    --gen-steps 28 --guidance 4.5 --save-mode local --output-dir out
```

Next to the **CFG guidance** slider there are two dropdowns, ComfyUI-style:

- **Sampler**: `euler` (native flow-matching, default), `unipc` (UniPC multistep) or
  `lcm` (LCM flow-matching — few steps, guidance ~0-1: suited to distilled/Turbo models).
  ComfyUI's `dpmpp_sde` is **not** available: it cannot take the custom sigmas the
  Krea 2 pipeline imposes (and needs `torchsde`). ComfyUI's `simple` scheduler is the
  same thing as our default `sgm_uniform`.
  Both accept the pipeline's custom sigmas + dynamic shift. The diffusers DPM++ 2M /
  DPM2a schedulers reject custom sigmas, so they are **not available** here
  (this is a diffusers limitation, unlike ComfyUI). An incompatible choice falls
  back to Euler.
- **Schedule** (the sigma schedule, = ComfyUI's "scheduler"): `sgm_uniform` (the
  native linear schedule, default), `beta`, `karras`, `exponential`. These
  remap the sigmas on top of the model's dynamic shift. **`simple` is accepted as an
  alias of `sgm_uniform`** wherever a schedule is written (config, `--schedule`, XYZ
  axis) — it is the same curve under ComfyUI's name, so a CivitAI recipe copies over
  without translation. It is normalised back to `sgm_uniform` in metadata and presets.

Both apply to the txt2img generation — the only diffusion path on Krea 2. CLI:
`--sampler`, `--schedule`. For a **Raw** checkpoint the typical recipe is guidance 4.5,
~28 steps (Performance "Raw"), sampler `euler`, schedule `sgm_uniform` or `beta`.

## Krea 2 Turbo in 3 steps (step-distill LoRA)

[lvladikov/Krea2-Turbo-Distill-3step-LoRA](https://huggingface.co/lvladikov/Krea2-Turbo-Distill-3step-LoRA)
is a rank-64 LoRA distilled from Krea 2 Turbo's 8-step trajectories: with it the Turbo
renders in **3 steps** (about 2.6x faster denoising, the author measures slightly more
fine texture than the 8-step teacher and some ghosting at 768×1024 / 1024×768). It is a
LoRA, not a model: the base stays `krea/Krea-2-Turbo` (or any Turbo checkpoint; a FP8 /
GGUF Turbo loses a little detail, as the author notes). **Not trained for Raw.**

- **Performance → "Turbo 3 steps (distill LoRA)"** sets 3 steps, guidance 0.0 and puts
  the LoRA in slot 1 at weight 1.0. The file (~440 MB) is **downloaded from the Hub into
  `loras_dir` the first time** the preset is picked (an HF token is only needed if the repo
  becomes gated). Slots 2+ are kept: a style LoRA on top (e.g. a character LoRA at 0.6)
  and 4–6 steps is a normal use. The preset `Krea-2-Turbo-3step` (⭐ Presets) bundles
  the same recipe with the Turbo base.
- **Recipe**: 3 steps, guidance **0.0** (guidance on breaks the distilled trajectory),
  `euler` / `sgm_uniform` (ComfyUI's `simple`), LoRA strength 1.0 (up to 1.5 tolerated).
  Trained sizes go from 512×768 to 1440×1440 and 1824×1024.
- **Guard**: when that LoRA is active with more than 6 steps, any guidance, or a Raw
  base, the log says so (`WARNING: Krea 2 Turbo 3-step distill LoRA active with 8 steps
  ...`) and the render still runs. The ComfyUI twin of the file (`..._comfyui...`) is
  recognised too.
- **`owner/repo:file`** is now accepted wherever a LoRA name is — `default_loras`,
  `performance_presets`, `presets/*.json`, `--lora` — and fetched from the Hugging Face
  Hub into `loras_dir` when absent. A failed download empties that slot with the reason
  in the log; the steps/guidance of the preset still apply.
- The file carries `.alpha` keys: they are folded into the up weights before the load (the
  same effect as the author's `drop .alpha` snippet when alpha = rank, and the correct
  scaling otherwise).

## Switching models in the UI (Advanced → Models)

The **Krea 2 model** dropdown is the single place to switch model. It merges,
in one list:

- the official base repos **`krea/Krea-2-Turbo`** and **`krea/Krea-2-Raw`** (both
  **gated** on Hugging Face: accept the licence with the account your token belongs to),
  then
- every single-file `.safetensors` (and ComfyUI-GGUF `.gguf`) found in your **Checkpoints
  folder** **and** the optional **Extra checkpoints folder** (both merged into the same
  list), **subfolders included** — file your models as you like (`Krea/`, `Turbo/`, …): a
  model in a subfolder is listed as `Krea/model.safetensors`, a root file keeps its bare
  name, a local diffusers folder (with its `model_index.json`) is listed wherever it sits.
  Caches (`.cache`, hidden folders) are skipped. They go through the conversion described
  above on their first load. The same holds for the **LoRA** folders:
  `Style/noir.safetensors` in the slots, `<lora:noir>` in the prompt.

What each choice does:

| You pick… | Effect | Performance preset (auto) |
|---|---|---|
| **krea/Krea-2-Turbo** | full base repo (distilled) | **Turbo (8 steps, guidance 0)** |
| **krea/Krea-2-Raw** | full base repo (needs a real CFG) | **Raw (28 steps, guidance 4.5)** |
| a local `.safetensors` / `.gguf` | converted once, then used as the **transformer** (VAE + text encoder kept from the current base repo) | from the model profile |

Switching the dropdown automatically syncs **steps, guidance and the Performance
radio**. The change is applied on the next **Generate**.

**Switching between two `.safetensors` (or clearing an override) reloads only the
transformer** — the VAE, the Qwen3-VL text encoder and the tokenizer stay in VRAM, so it
takes seconds instead of a full reload. Only picking a **different base repo** reloads
everything (its VAE/encoder genuinely differ). Same for LoRAs: they are hot-swapped, and
changing just a weight is instant.

Steps:

1. **Models → Checkpoints folder** (and, if you keep models elsewhere, **Extra
   checkpoints folder**) → **Refresh**. Both folders feed the single dropdown.
2. Pick an entry in **Krea 2 model** — a base repo or a local file.
3. **Generate** → it loads with your selection.

### Community full-repo models

Some community models ship as a **full diffusers repo** but with an **incomplete
tokenizer** (only `tokenizer.json`), so loading them as the **base** fails. Load
just their **transformer** instead and keep the base components from Turbo:

1. **Models → "Transformer override (HF repo / diffusers folder)"** = the repo →
   **Apply**. Diffusers folders only here (a `model_index.json`); a single file goes
   in the **Krea 2 model** dropdown instead, which converts it.
2. Keep the **Krea 2 model** dropdown on `krea/Krea-2-Turbo` (it provides the
   VAE + the Qwen3-VL encoder + the tokenizer).
3. **Generate** (downloads the transformer once).

CLI equivalent: `--zimage-transformer <repo_or_folder>` (the flag keeps its inherited
name, see the mapping table).

If the fine-tune is built on **Raw** rather than Turbo, set **Performance = "Raw"**
(guidance 4.5, ~28 steps), otherwise the result comes out flat. The Z-Image fine-tunes
documented in crispz-studio (Juggernaut-Z and the like) do **not** load here: another
architecture.

**Gotchas**

- **Transformer loads are cached quantized**: the ~12 GB torchao form is
  serialized once per checkpoint (`cache/krea2_quant`, `quant_cache*` config) -
  after that, app startup and checkpoint swaps reload it in **~4 s** instead of
  reading 26 GB bf16 and re-quantizing (~60-90 s). Verified pixel-identical.
- **Single-file checkpoints convert on first load** (diffusers has no
  `from_single_file` for Krea 2 — the key mapping is ours): expect minutes and
  ~26 GB written to `cache/krea2_convert/` the FIRST time a Civitai checkpoint
  is selected, instant loads after. `.gguf` (arch 'krea2') converts too — dequantized to bf16, it only
  saves download size. SVDQuant files stay refused. The official base model
  must have been loaded once (its config seeds conversion).
- If the checkpoint is built on **Raw** (not Turbo), set **Performance → "Raw"**
  (guidance 4.5, ~28 steps), otherwise the result is flat.
- Verify what loaded with `run.bat --debug`:
  `[crispz] loading Krea 2 transformer (…): …`.

**Persist the folders** (so you don't re-type them) in `config.txt`:

```json
"checkpoints_dir": "C:\\path\\to\\models\\Stable-diffusion\\Krea2",
"checkpoints_extra_dir": "",
"loras_dir": "C:\\path\\to\\models\\Lora"
```

### Text encoder (swap)

**Models → Checkpoints → Text encoder** replaces the base repo's own text encoder, for
instance with an *abliterated* model of the same shape. Only the encoder changes: the
tokenizer, the VAE and the transformer stay the base repo's.

**Which encoder fits.** It must have the shape of the base repo's own encoder:

| Base (and its checkpoints) | Encoder it takes |
|---|---|
| Krea 2 Turbo / Raw | a Qwen3-VL-4B: `qwen3_vl`, text hidden size 2560, 36 layers |

A text-only Qwen3 is refused (another model type), so the Qwen3-4B abliterations made for
FLUX.2 Klein / Z-Image do **not** fit Krea 2. The layer count matters too: Krea 2 reads
fixed hidden layers (2, 5, …, 35), and a shallower or deeper encoder would feed it the
wrong ones. Env `KREA2_TEXT_ENCODER`.

Anything else is refused **before it loads**, with the reason. GGUF files (made for
ComfyUI / llama.cpp) and single `.safetensors` files are refused too: the app needs the
transformers **folder** (`config.json` + weights).

**Downloading one.** An encoder from Hugging Face goes into the HF cache
(`%USERPROFILE%\.cache\huggingface\hub`), where the picker finds it. From the app folder,
with its venv (`import cz_core` makes the download use the app's own Hugging Face token):

```bat
.venv\Scripts\python -c "import cz_core; from huggingface_hub import snapshot_download; print(snapshot_download('owner/repo'))"
```

When the encoder sits in a **sub-folder** of its repo (next to GGUF files you do not
need), fetch that folder only by adding `allow_patterns=['the-folder/*']`.

A **gated** repo answers `403 … not in the authorized list` until you accept its terms on
its Hugging Face page, **with the account of the token the app uses** (`hf_token` in
`config.txt` / `preferences.json`, or `HF_TOKEN`): accepting with another account changes
nothing. A local folder works too: put it under `text_encoders\<name>\` next to your
checkpoints folder or its parent, or point `text_encoders_dir` at your own folder.

**Picking it.** The list offers *Default*, the folders found, and the encoders of the HF
cache that fit, marked *(HF cache)*. Pick one, or paste a folder path or a Hugging Face id
(`owner/repo`, or `owner/repo/subfolder`) and press Enter. The status line confirms, and
the model reloads on the next run. Encoders of the cache that do **not** fit the current base are named under the
list with the reason, and the list follows a model change. **Refresh encoders** rescans after a download.

**What is recorded.** An image made with a replacement encoder carries its name in the
metadata (folder name or Hugging Face id, never a local path) and in the A1111
parameters; an encoder asked for but set aside at load time is recorded as not applied.
The queue keeps each job's encoder, and *Default* survives a restart. Config:
`text_encoders_dir` and the encoder key(s) above.

### LoRA (up to 3, combinable)

**Models → LoRA**: set the folder → **Refresh** → pick **up to 3 LoRAs**, each with
its own **weight** (range **`-2..2`**, configurable via `lora_weight_min` /
`lora_weight_max`). A **negative weight inverts the LoRA's effect** — a "skinny slider"
LoRA at `-1` pushes the other way; `0` disables it. They are combined (`set_adapters`) on
the transformer and applied on the next run **without reloading the model** —
changing a weight is instant, swapping LoRA files takes ~1 s. Selecting LoRAs auto-fills their
merged **keywords / trigger words** (read from the file metadata); **Add to prompt**
appends them.

## Disabling the upscale (pure txt2img)

- **txt2img only** (no upscale): the default. Don't pass `--upscale` (CLI), or leave
  the "Upscale after generation" checkbox off (UI).
- **ESRGAN only**: that is what the Upscale tab does on Krea 2, whatever the refine
  controls say. There being no `Krea2Img2ImgPipeline`, the denoise is forced to 0 and the
  refine box is hidden; `--no-refine` and `--denoise 0` are already the behaviour.
- **img2img only** (a refine with no ESRGAN enlargement) is **not available here**:
  without the enlargement there is nothing left to do. Use crispz-studio, crispz-krea or
  crispz-qwen-edit for that.

```bash
# ESRGAN upscale, the only mode on Krea 2
python app.py --cli -i in.png -m 4x-ClearRealityV1_Soft.safetensors \
    --factor 2 --save-mode local --output-dir out
```

---

## Installation

### Requirements

- Python 3.10+
- PyTorch **already installed** with your CUDA build (the project targets
  PyTorch 2.7+ / CUDA 12.8). **NEVER reinstall torch** from this project; it
  aligns with your existing environment.
- An NVIDIA GPU with >= 8 GB VRAM is recommended. RTX 5090 tested in native BF16,
  whole-image up to 2048px without trouble.

### Provided install scripts

```bash
# Linux / macOS / WSL
./install.sh
./run.sh           # Gradio UI + hardware detection
./cli.sh           # interactive CLI with preferences

# Windows
install.bat
run.bat
cli.bat
```

The install scripts:
- find a base Python that already has PyTorch (never touch torch),
- by default create a **`.venv` virtual environment with
  `--system-site-packages`**: it **inherits your system torch/CUDA** (no torch
  reinstall) while **isolating crispz's own deps** (diffusers, gradio, spandrel)
  from your global Python,
- automatically uninstall a broken `xformers` (built for the wrong torch
  version -> DLL load error when diffusers loads),
- install the other deps from `requirements.txt`,
- verify that `Krea2Pipeline` loads,
- create the `upscale_models/` folder.

`run.sh` / `cli.sh` (and the `.bat`) automatically use `.venv` if it exists.

### venv or not: the `--no-venv` flag

The venv is the default (keeps your global Python clean). To install/run directly
on the current interpreter instead (the old behavior), pass `--no-venv` (or
`--system`) to any script:

```bash
./install.sh --no-venv      # install on the current Python
./run.sh --no-venv          # run on the current Python
```

```bat
install.bat --no-venv
run.bat --no-venv
```

If venv creation fails, the scripts fall back to the current Python automatically.

Equivalent manual install (no venv):

```bash
pip install -r requirements.txt
```

### Known environment pitfalls

- **Incompatible `xformers`.** If an `xformers` version is installed but built
  for a different torch (e.g. `xformers` for torch 2.9 while you have torch 2.8),
  diffusers crashes with `DLL load failed while importing _C` when loading the
  VAE. Fix: `pip uninstall xformers`. The native SDPA in torch 2.7+ is enough.
- **`transformers` too old.** The Krea 2 pipeline loads a Qwen3-VL encoder that needs a
  recent transformers; the requirements pin that lower bound.
- **diffusers from git.** Krea 2 is only in diffusers from source (not in the
  releases at the time of writing), hence the `git+...` in requirements.
- **Gradio pinned `<6`.** Gradio 6's Brotli middleware has an h11 bug that spams
  `Too little data for declared Content-Length` in the console when a response is
  interrupted (non-fatal, but noisy). Requirements pin `gradio<6` to avoid it.

---

## Configurable paths (ESRGAN_DIR + the Krea 2 model)

Two paths are configurable, persisted in `preferences.json`. Resolution order on
each launch:

1. Environment variable (`ESRGAN_DIR`, `ZIMAGE_MODEL`)
2. `preferences.json` at the project root
3. Default: `./upscale_models` for ESRGAN, `krea/Krea-2-Turbo` for the model

Three ways to change them:

- **Gradio UI**: **Advanced → Models** tab. Pick the model in the **Krea 2 model**
  dropdown (it reloads on next Generate), set the **Checkpoints /
  Extra checkpoints / ESRGAN** folders, then **Refresh ESRGAN** or **Save paths**
  (writes `preferences.json`).
- **CLI**: `--esrgan-dir <path>`, `--zimage-model <repo_or_path>`, `--save-paths`
  to persist (with or without `-i`).
- **Interactive CLI** (`cli.sh` / `cli.bat`): first prompt = ESRGAN folder +
  the model. Saved to `preferences.json` if you choose to keep them.

`zimage_model` (the key keeps its inherited name) accepts either an HF repo (e.g.
`krea/Krea-2-Turbo`) or a local path to an already-downloaded `diffusers` folder.

## ESRGAN models

Drop at least one `.pth` or `.safetensors` into `./upscale_models`, or point
`ESRGAN_DIR` (env or prefs) at an existing folder.

A few useful picks:
- `RealESRGAN_x4plus.pth` (general)
- `4x-UltraSharp.pth` (sharp, versatile)
- `4x-ClearRealityV1_Soft.safetensors` (soft, good on portraits/scenes)
- `4xFaceUpDAT.pth` (portraits/faces)

`spandrel` detects the architecture and the scale (x2 / x4) automatically.

---

## Krea 2 (first run)

No file to provide, but the repo is **gated**: accept the licence on Hugging Face with
the account your token belongs to (see "gated access" below), then on first launch
`diffusers` fetches the Krea 2 transformer, the VAE and the Qwen3-VL text encoder, and
everything is cached locally. Subsequent runs are offline.

**Loading progress** — because the first load downloads several GB and then reads them
into VRAM, it can take minutes. The terminal shows a live one-line status
(`[crispz][load] Krea 2 base... 45s | 3.2 GB in VRAM`, or `... (downloading / reading,
first run only)` before allocation starts) and the UI progress bar advances with it.
Turn it off or tune it in `config.txt`:
`"load_progress": {"enabled": true, "target_vram_gb": 14.0, "heartbeat_s": 2.0}`
(`enabled: false` loads directly with no monitor thread).

---

## Krea 2 — gated access & licensing

> **Fork status.** The model layer is ported: `Krea2Pipeline` +
> `Krea2Transformer2DModel`, quantized on the fly with torchao. Measured on an
> RTX 5090: **1024×1024, 8 steps, 19.5 s, 22.8 GB VRAM**.
>
> Krea 2 is **text-to-image only** in diffusers: no `Krea2Img2ImgPipeline`, so
> refine, upscale-refine and harmonize have no engine. Those controls are
> **hidden** in the UI (driven by `cz_pipeline.CAPABILITIES`), and the matching
> functions raise `UnsupportedFeature` rather than failing obscurely. ESRGAN
> upscaling still works — it never touches the diffusion model. There is no
> `Krea2InpaintPipeline` either, but inpaint / outpaint / reframe(contain) run
> through the AnyPaint LoRA (see *Inpaint / Outpaint*).
>
> To refine a Krea 2 image, pass it through **crispz-studio**
> (Z-Image) or **crispz-krea** (FLUX), which do have an img2img pipeline.

### Which files actually work

| Source | Loadable |
|---|---|
| `krea/Krea-2-Turbo`, `krea/Krea-2-Raw` (HF, diffusers layout) | **yes**, via `from_pretrained` |
| Civitai `krea2TurboOfficialComfy_krea2TurboFp8.safetensors` | no |
| Civitai `krea2Raw_v10.safetensors` (fp8 **and** bf16) | no |
| Community GGUF quants | no |

Download size is **~35.7 GB per variant** (transformer 26.3 GB + Qwen3-VL text
encoder 8.9 GB + VAE/tokenizer/scheduler 0.5 GB). The `images/` folder and the
single-file `turbo.safetensors` / `raw.safetensors` in those repos are not
needed and are not fetched by `from_pretrained`.

### Getting access (both repos are gated)

1. **Create or pick a Hugging Face account.** Licence acceptance is tied to the
   *account*, not to the browser — accepting while logged in as another account
   will not grant access to your token.
2. **Accept the licence on each variant you want**, while logged in as that
   account:
   - <https://huggingface.co/krea/Krea-2-Turbo>
   - <https://huggingface.co/krea/Krea-2-Raw>

   You must supply name, email and company, then agree to the Krea 2 Community
   License Agreement and the Acceptable Use Policy. Approval is automatic
   (`gated: auto`) and effective immediately.
3. **Create a READ token** for that same account at
   <https://huggingface.co/settings/tokens>. A classic read token is enough; a
   fine-grained token needs explicit permission on gated repos.
4. **Make the token available**, either way:
   - `huggingface-cli login` (stores it once, machine-wide), or
   - `"hf_token": "hf_..."` in `config.txt` (**gitignored — never commit it**).
5. **Verify** before downloading 35 GB:

   ```bash
   python -c "from huggingface_hub import HfApi, get_token, hf_hub_download; print(HfApi().whoami(token=get_token())['name']); hf_hub_download('krea/Krea-2-Turbo','model_index.json'); print('access OK')"
   ```

   A `GatedRepoError` here means the licence was accepted on a different
   account than the token's. Check the account name printed above.

### Licensing obligations — read before deploying

Krea 2 is **not** permissively licensed. See [`NOTICE`](NOTICE) for the summary
shipped with this repo; the authoritative text is the
[Krea 2 Community License Agreement](https://krea.ai/krea-2-licensing).

The points that change what you may do with this app:

- **Commercial use is capped by revenue.** Permitted only below **1,000,000 USD**
  total company-wide annual revenue (trailing 12 months, all sources, all
  affiliated entities). At or above it you need an Enterprise Licence from Krea
  *before* any commercial use (`opensource@krea.ai`). Cross the threshold while
  using it and you must stop commercial use immediately.
- **Content filtering is mandatory for deployments** (§4.2). If you serve this
  UI to anyone but yourself — the `run_*_lan.bat` / `run_*_web.bat` launchers,
  a tunnel, a hosted instance — you must implement reasonable input/output
  filtering (e.g. `Falconsai/nsfw_image_detection`, NudeNet, CompVis safety
  checker, Hive, Azure AI Content Safety, or human review). Failure to do so is
  named explicitly as a breach and an indemnification trigger (§8(c)).
  **crispz ships no such filter today** — running Krea 2 on a LAN/web launcher
  is your responsibility, not the app's.
- **You own your images** (§5.3). Krea claims no ownership of Outputs, and you
  are solely responsible for them.
- **Do not defeat watermarking or provenance mechanisms** (§4.1(c)).
- **The licence is revocable**, and Krea may terminate for convenience on 30
  days' notice (§9.2); on termination you must destroy all copies of the model
  and any derivatives (§9.4). Any breach terminates it automatically and
  immediately (§9.1).
- **Redistributing weights or a derivative model** requires shipping the
  licence, prefixing the model name with `Krea`, stating that you modified it,
  and keeping the attribution notice (§3.1, §3.2). This app does not
  redistribute weights — it downloads them from Hugging Face — so these apply
  to you only if you publish your own fine-tune or LoRA merge.

Compare with the other forks: Z-Image and FLUX carry no revenue cap and no
content-filtering duty. This is the one model family in the crispz line where
the licence constrains how you may ship it.

---

## Running

### 1) Gradio UI (default)

```bash
python app.py
```

UI at http://127.0.0.1:7860. It includes:

- **Before/after slider** (`gradio_imageslider`) that overlays source and result
  with a mouse cursor. Falls back to two side-by-side images if the component is
  not installed.
- **Timing report** under the image: ESRGAN, refine (always 0s on Krea 2), total,
  source path, save path.
- **"Save" section** with the same modes as the CLI.
- **Batch mode**: if you fill in "OR source folder", the uploaded image is ignored
  and the app processes the whole folder.

### 2) Scriptable CLI

```bash
# Single image, explicit settings
python app.py --cli -i my_image.jpg \
    --save-mode local --output-dir out --output-format png \
    -m 4x-ClearRealityV1_Soft.safetensors \
    --factor 2 --denoise 0.30 --steps 12 --tile 760 --overlap 32

# Batch over a whole folder
python app.py --cli -i ./my_images --save-mode local --output-dir out --output-format webp

# Save next to each source ("alongside" mode)
python app.py --cli -i ./my_images --save-mode alongside --output-format jpg

# Display only (no file written), just the timing on stdout
python app.py --cli -i my_image.jpg --save-mode display --denoise 0

# With a TSV log to track timings
python app.py --cli -i ./my_images --save-mode local --time-log runs.tsv
```

### 3) Interactive CLI with preferences

```bash
./cli.sh   # or cli.bat on Windows
```

Prompts for each setting (paths, models, source, pipeline, save, time-log) with a
default value from `preferences.json`. Offers to save the choices at the end of the
session.

## Presets (use cases)

A "Use case" dropdown in the UI (and `--preset` on the CLI) fills the settings for a
given scenario. On the CLI, any explicit flag overrides the preset.

| Preset | What it sets |
|---|---|
| `Custom` | Nothing (default). |
| `Photo (balanced)` | factor 2, denoise 0.30, 12 steps. |
| `Subtle (clean-up)` | factor 2, denoise 0.12, 16 steps. Stays very close to the input. |
| `Detailed (creative)` | factor 2, denoise 0.40, 16 steps. More invented detail. |
| `Portrait (faces)` | factor 2, denoise 0.22, 14 steps. |
| `4K (tiled)` | factor 4, tile 1024, overlap 64, `--cpu-offload model`. |
| `Low VRAM (8-12GB)` | ESRGAN tile 512, diffusion tile 1024, `--cpu-offload sequential`. |

```bash
python app.py --cli -i in.png --preset "4K (tiled)" --save-mode local --output-dir out
python app.py --cli -i in.png --preset "Detailed (creative)" --denoise 0.32   # flag wins
```

## Mapping UI <-> CLI <-> preferences.json

Every UI setting has a CLI flag and a prefs key:

| UI / interactive CLI | CLI flag | preferences.json | Default |
|---|---|---|---|
| ESRGAN_DIR | `--esrgan-dir` | `esrgan_dir` | `./upscale_models` |
| Krea 2 model | `--zimage-model` | `zimage_model` | `krea/Krea-2-Turbo` |
| Source image | `-i` (file or glob) | - | - |
| Batch source folder | `-i` (folder) or `--input-folder` | - | - |
| ESRGAN model | `-m` / `--model` | `model` | `4x-ClearRealityV1_Soft.safetensors` |
| Use-case preset | `--preset` | - | `Custom` |
| Upscale factor | `--factor` | `factor` | `2.0` |
| Denoise (strength) | `--denoise` | `denoise` | `0.30` |
| Skip refine (ESRGAN only) | `--no-refine` | "Refine (img2img)" checkbox (off) | refine on |
| Diffusion steps | `--steps` | `steps` | `12` |
| Prompt | `--prompt` | `prompt` | `""` |
| Seed | `--seed` | `seed` | `-1` |
| ESRGAN tile | `--tile` | `tile` | `760` |
| Overlap | `--overlap` | `overlap` | `32` |
| Sampler | `--sampler {euler,unipc,lcm}` | "Sampler" dropdown (next to CFG) | `default_sampler` (`euler`) |
| Sigma schedule | `--schedule {sgm_uniform,beta,karras,exponential}` (`simple` = `sgm_uniform`) | "Schedule" dropdown | `default_schedule` (`sgm_uniform`) |
| CPU offload (diffusion) | `--cpu-offload` | - | `none` |
| Diffusion tile (4K+) | `--refine-tile` | "Diffusion tile" dropdown | `0` = **Auto** |
| Diffusion tile overlap | `--refine-overlap` | - | `64` |
| Save mode | `--save-mode` | `save_mode` | `display` |
| Output folder | `--output-dir` | `output_dir` | `out` |
| Output format | `--output-format` | `output_format` | `png` |
| Time log (CLI) | `--time-log <file.tsv>` | `time_log` | (empty) |
| Save paths (CLI) | `--save-paths` | - | - |
| List models (CLI) | `--list-models` | - | - |
| VRAM peak on stderr (CLI) | `--report-vram` | - | - |
| Output path only (CLI) | `--print-output` | - | - |

Save modes:

| save_mode | Behavior |
|---|---|
| `display` | Writes nothing. UI renders the image + timing. CLI prints the report. |
| `local` | Writes to `output_dir`, resolved **relative to the project** if not absolute. |
| `alongside` | Writes to the **same folder as the source**. Requires a source path (CLI or batch folder). |
| `custom` | Writes to `output_dir` as-is (typically an absolute path). |

Default naming: `{source_name}_upscaled.{png|webp|jpg}`. On the CLI, `-o` accepts
a file (overrides auto naming), a folder (equivalent to
`--save-mode local --output-dir <folder>`), or is omitted (uses
`--save-mode` / `--output-dir`).

Full `preferences.json` example:

```json
{
  "esrgan_dir": "C:/path/to/models/ESRGAN",
  "zimage_model": "krea/Krea-2-Turbo",
  "model": "4x-ClearRealityV1_Soft.safetensors",
  "factor": 2.0,
  "denoise": 0.30,
  "steps": 12,
  "prompt": "",
  "seed": -1,
  "tile": 760,
  "overlap": 32,
  "save_mode": "local",
  "output_dir": "out",
  "output_format": "png",
  "time_log": ""
}
```

## Timing report

`run()` returns (and prints / logs) the time of each stage:

- `esrgan` : stage 1 (Real-ESRGAN + Lanczos resize)
- `refine` : stage 2 (img2img). **Always 0s on Krea 2**: the pipeline does not exist,
  so the denoise is forced to 0.
- `total`  : sum

crispz also prints `[crispz] ...` stage logs to **stderr** (loading ESRGAN, loading
or reusing the Krea 2 pipeline, stage timings, per-tile progress). This fills the
otherwise-silent model-load gaps and tells you whether a run reloaded the pipeline or
reused the cached one. Silenced with `--quiet`; on stderr, so it never pollutes
`--print-output`.

The UI shows a Markdown block under the image. The CLI prints the report on
stdout (unless `--quiet`). With `--time-log <file>`, each run appends a TSV line:

```
<iso-timestamp>\t<src>\t<dst>\tesrgan=2.24s\trefine=1.87s\tmode=local\tfmt=png
```

---

## External integration (Fooocus, scripts)

Two flags make it easy to call crispz from another tool (separate process):

- `--print-output` : stdout contains ONLY the absolute path of each saved image
  (one per line), nothing else. The human-readable report is suppressed. This is
  the machine-parsable contract for retrieving the result.
- `--report-vram` : run VRAM peak on **stderr** (line `[VRAM] peak allocated:
  X.XX GB | peak reserved: Y.YY GB`). On stderr, so it does not pollute the stdout
  of `--print-output`. Used to size VRAM coexistence (e.g. with Fooocus).

```bash
# The caller reads the output path on stdout, VRAM on stderr
dst=$(python app.py --cli -i in.png --save-mode local --output-dir out \
    --print-output --report-vram 2>vram.log)
echo "upscaled image: $dst"
```

`--print-output` requires a save mode that writes a file
(`local` / `alongside` / `custom`). In `display` nothing is written, so nothing
is printed.

**Fooocus2026 Extra plugin** (`fooocus_extra.json`): the install steps mirror
`install.bat`, including Pillow 12.3.0 set with `--no-deps` after
`requirements.txt` (gradio's `pillow<12` bound pulls it back down during the
deps step; only 12.x fixes the image-decoding CVEs). That step carries
`"rerun_with_deps": true`, so the plugin manager replays it after every update
that reinstalls the dependencies.

---

## VRAM offload (`--cpu-offload`)

The diffusion pass is the heavy VRAM consumer — on Krea 2 that means the txt2img
generation, the refine having no pipeline. By default it runs fully on the GPU. To shrink the peak (so crispz can coexist with another GPU app, e.g. a
loaded Fooocus), `--cpu-offload` streams the diffusion weights between RAM and GPU.
This is NOT quantization: weights stay BF16, they just move RAM <-> GPU. Requires
`accelerate` (already in `requirements.txt`). Available in the UI too (Tiling/VRAM
accordion) and on the CLI.

| Mode | What it does |
|---|---|
| `none` (default) | Everything in VRAM. Fastest, highest peak. |
| `model` | Offload per submodule. Good tradeoff: ~half the peak, similar speed. |
| `sequential` | Most aggressive, lowest peak, a bit slower. |

Measured (RTX 5090, source 832x1216 -> x2 = 1664x2432, denoise 0.30, 12 steps):

| Mode | Peak allocated | Peak reserved | Time |
|---|---|---|---|
| `none` | 28.48 GB | 32.35 GB (spills to shared RAM) | ~59s |
| `model` | 13.54 GB | 24.02 GB | ~52s |
| `sequential` | 9.20 GB | 9.22 GB | ~61s |

```bash
python app.py --cli -i in.png --save-mode local --output-dir out \
    --cpu-offload sequential --report-vram
```

**Recommended (32 GB card):**

- **2K output (<= ~2048 px):** `--cpu-offload model`. Fits in ~24 GB and is the
  fastest. `none` needs 32.35 GB and spills into Windows shared memory on a 32 GB
  card, which is slower.
- **4K+:** add `--refine-tile 1024` (diffusion tiling) on top of `--cpu-offload
  model` (or `sequential`). Whole-image at 4K OOMs.
- **Sharing the GPU with another app:** `--cpu-offload sequential` (~9 GB).

In the Fooocus Extra plugin the host SDXL model is unloaded before each call, so
crispz gets almost the whole card. `model` is still the best 2K pick because `none`
sits right at the 32 GB limit and spills.

---

## Speed (making img2img / upscale faster)

The img2img **refine** is the slow part of the upscale path because the diffusion
runs at the **post-ESRGAN** resolution (x2 = 4x the pixels, x4 = 16x). Levers,
fastest first:

- **Skip the refine** when you only need a clean enlarge: uncheck **"Refine
  (img2img)"** (UI) or `--no-refine` (CLI). ESRGAN alone is near-instant.
- **Refine before upscale**: check **"Refine before upscale (faster)"** (UI) or
  `--refine-first` (CLI). The diffusion runs at the *native* resolution, then ESRGAN
  enlarges -> the refine is ~4-16x faster (a touch less high-res detail). Default
  via `default_refine_first` in `config.txt`.
- **`--cpu-offload model`**: on a 32 GB card the x2 refine at ~2K *spills* into
  Windows shared memory in `none` mode (slow); `model` fits in ~24 GB with no spill
  and is actually **faster**. This is the single biggest fix if the refine crawls.
- **Fewer refine steps / lower denoise** (effective steps = `steps x denoise`).
- **Attention slicing is now per-pass, by resolution** (`attention_slice_above`, default
  1664 px): OFF for tiles / 1024-1536 (native SDPA attention = fast, like ComfyUI), ON
  only for whole-image 2K+ (caps the VRAM peak, avoids the shared-RAM spill). This is the
  big one for **tiled upscale** (`--refine-tile 1024`): slicing no longer slows the tiles.
- **`--cpu-offload none`** on a big card (5090): `model`/`sequential` stream weights
  RAM<->GPU every step (much slower); only use them when you actually lack VRAM. With
  `--refine-tile`, VRAM is already capped, so keep offload `none`.
- TF32 matmul is enabled on CUDA.

```bash
# Fast img2img + upscale: refine small, then ESRGAN to x2
python app.py --cli -i in.png -m 4x-ClearRealityV1_Soft.safetensors --refine-first \
    --factor 2 --denoise 0.30 --save-mode local --output-dir out
```

---

## Server mode (`--serve`)

For repeated upscales, the per-call model load (Krea 2 + Qwen3-VL encoder) dominates
and makes timings very uneven. `--serve` runs a small HTTP server that loads the model
**lazily on the first request** and keeps it **warm**, then **frees the VRAM after
`--idle-timeout` seconds** of inactivity (so it can coexist with another GPU app).
Requires `fastapi` + `uvicorn`.

```bash
python app.py --serve --host 127.0.0.1 --port 7861 --idle-timeout 300
```

Endpoints:

| Method | Path | Body / result |
|---|---|---|
| GET | `/health` | `{status, device, pipe_loaded, offload, idle_timeout}` |
| GET | `/models` | `{esrgan_dir, models:[...]}` |
| POST | `/upscale` | JSON (`input` path + any setting, incl. `preset`) -> `{output, size, esrgan_s, refine_s, total_s}` |
| POST | `/unload` | Frees the VRAM now -> `{status:"unloaded"}` |

```bash
curl -s http://127.0.0.1:7861/upscale -H "Content-Type: application/json" -d '{
  "input": "in.png", "preset": "4K (tiled)",
  "save_mode": "local", "output_dir": "out"
}'
```

Measured benefit (RTX 5090, 2K): first call ~66s (cold, model load), next call ~46s
(warm). The model stays resident between calls until the idle timeout fires.

---

## Useful settings

> On Krea 2 the rows about **denoise** and the **diffusion refine** describe a pass this
> fork does not have (no `Krea2Img2ImgPipeline`): the flags are accepted and ignored, the
> denoise is forced to 0. They are kept here because the five apps share this
> documentation, and they apply as written in the other forks. Everything about ESRGAN,
> the factor and the tiling applies here.

| Setting | Advice |
|---|---|
| **Denoise (strength)** | *No effect on Krea 2 (no img2img pipeline).* In the other forks: 0.05-0.25 = subtle, stays very close to the input. 0.25-0.40 = creative, more detail injected. Beyond ~0.40 the model starts to reinvent. At high denoise, a **detailed caption prompt** greatly improves coherence. |
| **Denoise + tiled refine (4K+)** | When the refine is **tiled** (4K, or auto-tiled above `auto_refine_tile_above`), each tile is re-diffused independently. The **global prompt describes the whole scene, not the tile** -> passing it to every tile makes the model redraw the subject (you get the teacup / butterfly repeated in several tiles). Two guards: (1) `refine_tile_prompt` -> per-tile prompt, **empty by default** so each tile only refines local detail (set to `"global"` for the old behavior, or a generic string like `"high detail, sharp focus"`); (2) `refine_tile_denoise_cap` (default **0.40**) caps the per-tile denoise as a safety net. Whole-image refine keeps your prompt and denoise (no duplication possible). |
| **Diffusion tile size (4K+)** | The dropdown defaults to **Auto**: below `auto_refine_tile_above` the refine runs on the whole image, and above it the tile size is **computed from the output size** to minimise the *tiled surface* (`tiles x tile^2`) - which is what the pass actually costs. Measured on an RTX 5090 at 4096x4096: the cost per pixel is flat from 768 to 1024 (1.78 / 1.83 / 1.79 us/px) and only climbs beyond (2.41 at 1536, 3.00 at 2048), so time follows the covered surface, not the tile size. The old fixed 1024 overflowed the grid (step 960 on 4096 -> the last tile is clamped and re-covers 832px instead of 64 = **1.56x** the image area); Auto picks 896 there (1.20x) -> **36.7s instead of 46.9s**, same 25 tiles and same 8 seams. Search is bounded to `[768, 1024]` (`auto_refine_tile_min` / `auto_refine_tile_max`): smaller tiles multiply seams and give the model less context, which visibly changes the render. Pick a fixed size in the dropdown, or set `auto_refine_tile` to an integer, to force it. |
| **Steps** | Effective steps ~= `steps * strength`. At strength 0.30, 12-16 steps give enough denoising steps. |
| **Guidance** | 0.0 on a Turbo (distilled), 4.5 on a Raw. Krea 2 counts `cfg - 1`, so 0 = no guidance. |
| **Prompt** | Optional. Empty works very well if denoise <= 0.30. |
| **Factor** | ESRGAN runs at native x4, then Lanczos resizes to the requested factor. For a clean x2, the image goes through a raw x4. |
| **ESRGAN tiling** | 0 (whole image) on 24+ GB VRAM. 512-768 otherwise. Overlap 32 by default, increase if you see seams. |

The `_hw_check.py` script (called by `run.sh` / `run.bat`) detects your GPU and
gives recommendations based on VRAM, compute capability (BF16 available from
Ampere = CC 8.0), and the max image size for the diffusion pass.

---

## Reference settings

A reliable starting point (source ~832x1216 -> x2), model
`4x-ClearRealityV1_Soft.safetensors`, factor 2, denoise 0.30, steps 12,
tile 760, overlap 32:

```bash
python app.py --cli -i my_image.jpg -o out/my_image_upscaled.png \
    -m 4x-ClearRealityV1_Soft.safetensors \
    --factor 2 --denoise 0.30 --steps 12 --tile 760 --overlap 32
```

---

## High resolution (4K+): diffusion tiling

*Krea 2 has no diffusion refine, so this section describes the other forks; the tiling
options are accepted here and do nothing.* By default the diffusion pass runs on the whole
image. That is ideal up to ~2048px on
the long side; beyond that you exceed the training resolution (artifacts) and the
VRAM peak explodes.

`--refine-tile <px>` (0 = off) tiles the diffusion pass, Ultimate SD Upscale style:
each tile is refined separately and recomposed with linear feathering over
`--refine-overlap` (so seams are invisible). This both **caps the VRAM peak** (one
tile at a time, independent of the final size) and **enables 4K+**. Try a tile of
1024-1280 (rounded to a multiple of 16) with overlap 64.

```bash
# 4K refine, tiled, seam-free
python app.py --cli -i in.png --factor 4 --denoise 0.30 --steps 12 \
    --refine-tile 1024 --refine-overlap 64 \
    --save-mode local --output-dir out
```

Measured (RTX 5090, base 832x1216 -> x4 = 3328x4864, tile 1024, denoise 0.30):
EXIT in ~86s, VRAM peak ~21.7 / 23.0 GB (vs OOM for whole-image 4K). Combine with
`--cpu-offload` for an even lower peak. Whole-image mode (`--refine-tile 0`) stays
the default and the best choice under ~2048px (no regression).

---

## License

CC BY-NC 4.0 (Creative Commons Attribution-NonCommercial). See `LICENSE.txt`.

## Family CLI protocol (v1)

This tool speaks the crispz-family CLI protocol: `czp.bat gen --spec spec.json`
(JSON spec in, one-line JSON out) **routes to the running app** when there is
one (hidden `cli_caps`/`cli_gen` endpoints - the app's queue serializes the
GPU and the model stays warm) and only loads the pipeline itself when no
instance answers (night batch; `--local`/`--remote URL` force a route).
Ops: `gen`, `upscale` (`input` + `factor`/`denoise`; **`factor` 1 = pure img2img
variation, no ESRGAN stage**), `edit` (image + instruction, through the Krea 2 edit LoRAs
of the Edit (references) tab - see below), `inpaint` (image + mask + local
prompt: only the white area is redrawn, through the AnyPaint LoRA). Krea 2 has no
img2img pipeline: `upscale` with `factor` 1 is
refused with exit 3 (`caps.supports.img2img`), never faked.
A broken `config.txt` (invalid JSON, e.g.
single backslashes in a Windows path) is reported loudly at startup instead
of silently falling back to the sample.
`czp caps` prints capabilities and whether an instance is running. Exit codes:
0 ok / 1 run error / 2 bad spec / 3 unsupported op or protocol / 4 no route.
Every op of the v1 vocabulary (`caps`, `gen`, `upscale`, `edit`, `inpaint`) always
answers in JSON: one a family tool does not implement comes back as code 3 with the
reason, never as a usage dump on stderr - `caps.ops` lists the ops this build
implements, `caps.supports` what its engine can actually do.
Config `cli_protocol.instance_url`. Contract + client reference:
the comics2crispz repo (`docs/CLI_PROTOCOL.md`).

**`czp edit`** runs the Edit (references) tab's path:

```json
{"protocol": 1, "op": "edit", "input": "panel.png",
 "prompt": "Change the background to a snowy mountain landscape.",
 "loras": ["General edit v2"], "seed": 1234, "steps": 8}
```

- `input` is the image to edit, `prompt` the instruction. An optional `refs[0]` is a
  subject to place into it (Identity preset); at most 2 images in all
  (`caps.supports.max_refs`), extras are cut with a warning.
- `loras` may name an edit preset listed by `caps.edit_loras` (`"Identity edit v2"`,
  `"General edit v2:0.9"`); a bare name takes the preset's advised weight, and without
  one the default preset is applied. Other entries are ordinary LoRAs stacked under it.
  The edit LoRA lives for that call only: the Edit tab's own preset is put back.
- Without `width` **and** `height` the output takes the input's size (capped by
  `edit_max_edge`, never upscaled); with both, the edit renders at that size.
- Editing is **available once an edit LoRA is on disk** (`caps.supports.edit`,
  `caps.edit_loras[].downloaded`): pick a preset once in the Edit (references) tab, or
  drop the file in `loras/`. Without one, `edit` is refused with exit 3 and `refs` on a
  `gen` are dropped with a warning - a protocol call never starts a download on its own,
  and never returns a brand new image in place of an edit.
- A `gen` spec with `refs` takes the same route (the prompt is then the instruction).

Measured: one edit at 1024x1024, 8 steps, cold `--local` start on an RTX 5090 = 143 s
(66 s of model load, 69 s for the first edit); against a running instance the edit alone
is about 28 s.
