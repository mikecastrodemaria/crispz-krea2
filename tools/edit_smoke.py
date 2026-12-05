"""Smoke test of the Krea 2 instruction-edit prototype (cz_krea2_edit) on REAL weights.

    python tools/edit_smoke.py --image source.jpg --prompt "the same woman in a Paris cafe"

Needs an edit LoRA from conradlocke/krea2-identity-edit in the LoRA folder (--lora takes a
name relative to it, subfolders included, or an absolute path). Loads the full model: run
it with the GPU free. Turbo defaults: 8 steps, guidance 0 (= a standard CFG of 1).
For removals with the general-edit LoRA on Krea-2-Raw: --steps 20 --guidance 2.
"""
import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--image", nargs="+", required=True,
                    help="source image; two = [scene, subject]")
    ap.add_argument("--prompt", required=True, help="the edit instruction, plain language")
    ap.add_argument("--lora", default="edit/krea2_identity_edit_v2.safetensors")
    ap.add_argument("--weight", type=float, default=1.0)
    ap.add_argument("--width", type=int, default=1024)
    ap.add_argument("--height", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--guidance", type=float, default=0.0,
                    help="Krea 2 convention: 0 = no CFG (a standard CFG of 1)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--ref-position", nargs="+", default=None,
                    choices=["aligned", "beside", "bag"], help="one per image")
    ap.add_argument("--grounding-px", type=int, default=None)
    ap.add_argument("--fit-mode", default=None, choices=["fit", "crop"])
    ap.add_argument("--out", default=os.path.join(ROOT, "out", "edit_smoke.png"))
    a = ap.parse_args()          # parsed BEFORE the heavy imports: --help stays instant

    sys.path.insert(0, ROOT)
    os.chdir(ROOT)
    from PIL import Image
    import cz_pipeline as P

    lora = P.resolve_lora_path(a.lora)
    if not os.path.isfile(lora):
        sys.exit(f"edit LoRA not found: {lora}")
    images = [Image.open(p).convert("RGB") for p in a.image]
    P.set_loras([(a.lora, a.weight)])
    P.set_guidance(a.guidance)
    out = P.generate_edit(images if len(images) > 1 else images[0], a.prompt,
                          a.width, a.height, a.steps, a.seed,
                          ref_positions=a.ref_position, grounding_px=a.grounding_px,
                          fit_mode=a.fit_mode)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    out.save(a.out)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
