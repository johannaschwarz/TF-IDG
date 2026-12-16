# Fixed-pair TF-IDG run for the 5 presentation defects: similar target mask, scale 4.5, eta 0.02, real background.
import os, sys, json, glob, random
os.environ.setdefault("TFIDG_SETTINGS", "paper")
sys.path.insert(0, os.getcwd())
import numpy as np, cv2, torch
from PIL import Image
import run_inference as ri

ri.guidance_scale = 4.5
ri.ddim_sampler.guidance_eta = 0.02
D = os.path.expanduser("~/annosynth/data/mvtec_ad/hazelnut")
OUT = os.path.expanduser("~/annosynth/results/tfidg/five_defects_ownaug")
SET5 = os.path.expanduser("~/annosynth/inputs/api-llm/LLM_input_hazelnut_set5")
RUN = {"crack_014":"run_01","crack_004":"run_02","crack_005":"run_03","hole_015":"run_04","print_011":"run_05"}; os.makedirs(OUT, exist_ok=True)
REFS = [("crack", "014", "166"), ("crack", "004", "250"), ("crack", "005", "352"), ("hole", "015", "120"), ("print", "011", "200")]

def mpath(p): return p.replace("/test/", "/ground_truth/").replace(".png", "_mask.png")
def load_mask(p): return (np.array(Image.open(mpath(p)).convert("L")) > 128).astype(np.uint8)

records = []
for defect, idx, good in REFS:
    ref = f"{D}/test/{defect}/{idx}.png"
    pool = sorted(glob.glob(f"{D}/test/{defect}/*.png"))
    # target mask = the defect's own augmented mask, same file the OpenAI run uses
    src = json.load(open(f"{SET5}/{RUN[defect+'_'+idx]}/source.json"))
    tm = (np.array(Image.open(f"{SET5}/{RUN[defect+'_'+idx]}/mask_target_fullres.png").convert("L")) > 128).astype(np.uint8)
    full = np.zeros_like(load_mask(ref)); y0, x0 = src["bbox_yx"][0][0], src["bbox_yx"][1][0]
    h, w = min(tm.shape[0], full.shape[0]-y0), min(tm.shape[1], full.shape[1]-x0)
    full[y0:y0+h, x0:x0+w] = tm[:h, :w]
    tar_name = f"{SET5}/{RUN[defect+'_'+idx]}/mask_target_fullres.png"; cands = []
    ref_image = cv2.cvtColor(cv2.imread(ref), cv2.COLOR_BGR2RGB)
    ref_mask = load_mask(ref)
    good_path = f"{D}/train/good/{good}.png"
    gt_image = cv2.cvtColor(cv2.imread(good_path), cv2.COLOR_BGR2RGB)
    for seed in (1, 2):
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
        object_mask = ri.extract_foreground_mask(gt_image)
        tar_mask = ri.seg_mask_random_placement_region(full.copy(), object_mask)
        gen, item = ri.inference_single_image(ref_image, ref_mask, gt_image.copy(), tar_mask)
        name = f"{defect}_{idx}_s{seed}"
        cv2.imwrite(f"{OUT}/{name}.png", cv2.cvtColor(gen.astype(np.uint8), cv2.COLOR_RGB2BGR))
        cv2.imwrite(f"{OUT}/{name}_target_mask.png", (tar_mask * 255).astype(np.uint8))
        rec = {"name": name, "ref": ref, "target_mask_from": tar_name, "good": good_path, "seed": seed,
               "n_similar_candidates": len(cands)}
        records.append(rec); print("[five]", json.dumps(rec), flush=True)
        torch.cuda.empty_cache()
json.dump(records, open(f"{OUT}/runs.json", "w"), indent=1)
print("[five] done")
