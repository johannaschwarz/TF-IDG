# Variant of tfidg_five.py for the estimator / precision ablation (TFIDG_OUT, TFIDG_ESTIMATOR, TFIDG_FP32_*).
# Fixed-pair TF-IDG run for the 5 presentation defects: similar target mask, scale 4.5, eta 0.02, real background.
import os, sys, json, glob, random
os.environ.setdefault("TFIDG_SETTINGS", "paper")
sys.path.insert(0, os.getcwd())
import numpy as np, cv2, torch
from PIL import Image
torch_seed_init = int(os.environ.get("TFIDG_INIT_SEED", "0"))
import torch; torch.manual_seed(torch_seed_init)   # fixes the random estimator init (original code: unseeded)
import run_inference as ri

ri.guidance_scale = 4.5
ri.ddim_sampler.guidance_eta = 0.02
D = os.path.expanduser("~/annosynth/data/mvtec_ad/hazelnut")
OUT = os.path.expanduser(os.environ["TFIDG_OUT"]); os.makedirs(OUT, exist_ok=True)
REFS = [("crack", "014", "166"), ("crack", "004", "250"), ("crack", "005", "352"), ("hole", "015", "120"), ("print", "011", "200")]

def mpath(p): return p.replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
def load_mask(p): return (np.array(Image.open(mpath(p)).convert("L")) > 128).astype(np.uint8)

records = []
for defect, idx, good in REFS:
    ref = f"{D}/test/{defect}/{idx}.png"
    pool = sorted(glob.glob(f"{D}/test/{defect}/*.png"))
    a0, e0 = ri.mask_shape_stats(load_mask(ref))
    cands = [p for p in ri.similar_mask_candidates(ref, pool, 2.0) if p != ref]
    if cands:   # most similar other mask (area + elongation in log space)
        def dist(p):
            a, e = ri.mask_shape_stats(load_mask(p)); return abs(np.log(a / a0)) + abs(np.log(e / e0))
        tar_name = min(cands, key=dist)
    else:
        tar_name = ref
    ref_image = cv2.cvtColor(cv2.imread(ref), cv2.COLOR_BGR2RGB)
    ref_mask = load_mask(ref)
    good_path = f"{D}/train/good/{good}.png"
    gt_image = cv2.cvtColor(cv2.imread(good_path), cv2.COLOR_BGR2RGB)
    for seed in (1, 2):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        object_mask = ri.extract_foreground_mask(gt_image)
        tar_mask = ri.seg_mask_random_placement_region(load_mask(tar_name), object_mask)
        gen, item = ri.inference_single_image(ref_image, ref_mask, gt_image.copy(), tar_mask)
        nonfinite = int((~np.isfinite(gen)).sum())
        g = np.nan_to_num(gen, nan=0.0); v = g[tar_mask.astype(bool)]
        near_black = round(float((v.max(1) < 5).mean()), 4)
        name = f"{defect}_{idx}_s{seed}"
        cv2.imwrite(f"{OUT}/{name}.png", cv2.cvtColor(np.clip(g, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{OUT}/{name}_target_mask.png", (tar_mask * 255).astype(np.uint8))
        rec = {"name": name, "ref": ref, "target_mask_from": tar_name, "good": good_path, "seed": seed,
               "n_similar_candidates": len(cands),
               "nonfinite_px": nonfinite, "near_black_in_mask": near_black,
               "estimator": ri.estimator_weights, "fp32_attention": os.environ.get("TFIDG_FP32_ATTENTION", "1"),
               "fp32_guidance": os.environ.get("TFIDG_FP32_GUIDANCE", "1")}
        records.append(rec); print("[five]", json.dumps(rec), flush=True)
        torch.cuda.empty_cache()
json.dump(records, open(f"{OUT}/runs.json", "w"), indent=1)
print("[five] done")
