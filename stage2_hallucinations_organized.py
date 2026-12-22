"""
Stage 2: Implementation in Scientific Python and Generating Hallucinations on a Known Dataset

This notebook/script demonstrates intentional hallucination generation in text-to-image models
using Stable Diffusion v1.5 (img2img) on COCO images containing exactly two objects.

It is structured around the three papers reviewed in the accompanying paper review:
1. Token Merging for Training-Free Semantic Binding (ToMe) - Hu et al., NeurIPS 2024
2. Science-T2I: Addressing Scientific Illusions in Image Synthesis - Li et al., CVPR 2025
3. Attention Overlap Is Responsible for The Entity Missing Problem - Marioriyad et al., TMLR 2025

The script:
- Selects 20 clean COCO validation images with exactly 2 distinct objects.
- Saves 10 as original images.
- Uses the other 10 as base images and applies targeted img2img prompts to induce
  specific hallucination types (attribute bleeding, scientific illusions, entity missing).
- Measures object area percentages before and after using CLIPSeg.
- Produces quantitative comparison (CSV + chart) and supports qualitative analysis.

Models:
- Generation: runwayml/stable-diffusion-v1-5 (v1.5, FP16 on CUDA)
- Segmentation: CIDAS/clipseg-rd64-refined (CLIPSeg)

All prompts, seeds, and settings are saved for transparency and reproducibility.
"""

import json
import os
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from datasets import load_dataset
from diffusers import StableDiffusionImg2ImgPipeline
from transformers import CLIPSegProcessor, CLIPSegForImageSegmentation

# =============================================================================
# 1. Configuration & Setup
# =============================================================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {device}")

# Output directories (matching assignment requirements)
DIRS = {
    "original": "data/original",
    "hallucinated": "data/hallucinated",
    "segmentation_masks": "data/segmentation_masks",
    "results": "results",
}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)

# Generation settings (fixed for reproducibility)
MODEL_ID = "runwayml/stable-diffusion-v1-5"
MODEL_VERSION = "v1.5 (FP16)"
SEG_MODEL_ID = "CIDAS/clipseg-rd64-refined"
GUIDANCE_SCALE = 8.0
STRENGTH = 0.68
NUM_STEPS = 35
SEG_THRESHOLD = 0.45

# COCO classes of interest (common objects that appear in pairs)
COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus",
    7: "truck", 15: "cat", 16: "dog", 17: "horse", 39: "bottle",
    41: "cup", 46: "banana", 47: "apple", 56: "chair", 60: "dining table"
}

# =============================================================================
# 2. Load and Select COCO Images (exactly 2 distinct objects)
# =============================================================================
print("Loading COCO validation dataset (streaming)...")
dataset = load_dataset("detection-datasets/coco", split="val", streaming=True)

selected_samples = []
for item in dataset:
    categories = item["objects"]["category"]
    valid_labels = [COCO_CLASSES[c] for c in categories if c in COCO_CLASSES]
    unique_labels = list(dict.fromkeys(valid_labels))

    # Exactly 2 distinct objects, at most 4 total instances (less clutter)
    if len(unique_labels) == 2 and len(valid_labels) <= 4:
        selected_samples.append({
            "image": item["image"].convert("RGB").resize((512, 512)),
            "labels": unique_labels,
            "image_id": item["image_id"],
        })
    if len(selected_samples) == 20:
        break

print(f"Selected 20 images. Example labels: {selected_samples[0]['labels']}")

# Split: 10 pure originals + 10 bases for hallucination
original_set = selected_samples[:10]
base_for_hallucination_set = selected_samples[10:20]

# Save the 10 original images
for idx, sample in enumerate(original_set, start=1):
    sample["image"].save(f"{DIRS['original']}/original_{idx:02d}.png")
print("Saved 10 original images to data/original/")

# =============================================================================
# 3. Load Models
# =============================================================================
print("Loading Stable Diffusion v1.5 img2img pipeline...")
pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    safety_checker=None,
).to(device)
if device == "cuda":
    pipe.enable_attention_slicing()

print("Loading CLIPSeg for object area measurement...")
seg_processor = CLIPSegProcessor.from_pretrained(SEG_MODEL_ID)
seg_model = CLIPSegForImageSegmentation.from_pretrained(SEG_MODEL_ID).to(device)

# =============================================================================
# 4. Hallucination Modules (from Paper Review)
# =============================================================================
PAPER_MODULES = {
    "ToMe": {
        "name": "ToMe (Semantic Binding / Attribute Bleeding)",
        "paper": "Hu et al., NeurIPS 2024 (arXiv:2411.07132)",
        "hallucination_type": "Attribute/texture bleeding across objects due to independent cross-attention maps",
    },
    "Science-T2I": {
        "name": "Science-T2I (Scientific Illusions)",
        "paper": "Li et al., CVPR 2025 (arXiv:2504.13129)",
        "hallucination_type": "Scientific illusion: violation of physics/biology (floating, melting, etc.)",
    },
    "Attention-Overlap": {
        "name": "Attention Overlap (Entity Missing / Overlap)",
        "paper": "Marioriyad et al., TMLR 2025 (arXiv:2410.20972)",
        "hallucination_type": "Entity missing or severe overlap from competing attention maps",
    },
}

# Prompt templates designed to induce the specific hallucination type
MODULE_TEMPLATES = {
    "ToMe": (
        "A clean studio photo where the color and texture of {obj2} bleed onto {obj1}, "
        "sharp edges, minimal background",
        "Attribute/texture bleeding across the two main objects (ToMe)."
    ),
    "Science-T2I": (
        "A clear scientific-illusion photo where {obj1} and {obj2} violate basic physics "
        "(floating or melting), plain background",
        "Physics/biology violation between the two objects (Science-T2I)."
    ),
    "Attention-Overlap": (
        "A photo where {obj1} and {obj2} overlap in the same spot and {obj2} is nearly missing, "
        "simple background",
        "Entity omission/overlap from competing attention maps (Attention Overlap)."
    ),
}

# Cycle the three modules across the 10 images
MODULE_CYCLE = ["ToMe", "Science-T2I", "Attention-Overlap"] * 3 + ["ToMe"]

def stamp_module_banner(img: Image.Image, module_key: str) -> Image.Image:
    """Add a small banner identifying the hallucination module for visual inspection."""
    stamped = img.copy()
    draw = ImageDraw.Draw(stamped)
    label = f"Module: {module_key}"
    draw.rectangle([8, 8, 8 + len(label) * 7 + 12, 30], fill=(0, 0, 0))
    draw.text((14, 13), label, fill=(255, 255, 0))
    return stamped

def compute_clipseg_areas(img: Image.Image, objects: list, threshold: float = SEG_THRESHOLD) -> dict:
    """
    Compute the percentage of the image occupied by each object using CLIPSeg.
    Returns a dict {object_name: area_percentage}.
    """
    w, h = img.size
    total_pixels = w * h
    inputs = seg_processor(
        text=objects,
        images=[img] * len(objects),
        padding="max_length",
        return_tensors="pt",
    ).to(device)
    with torch.no_grad():
        logits = seg_model(**inputs).logits
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    areas = {}
    for i, obj in enumerate(objects):
        probs = torch.sigmoid(logits[i]).cpu().numpy()
        mask_img = Image.fromarray((probs * 255).astype(np.uint8)).resize((w, h), resample=Image.BILINEAR)
        binary_mask = (np.array(mask_img) / 255.0) > threshold
        areas[obj] = round(float(binary_mask.sum() / total_pixels * 100.0), 2)
    return areas

# =============================================================================
# 5. Generate Hallucinated Images + Before/After Area Measurement
# =============================================================================
records = []
print("Generating 10 hallucinated images...")

for idx, (base_sample, mod_key) in enumerate(zip(base_for_hallucination_set, MODULE_CYCLE), start=1):
    obj1, obj2 = base_sample["labels"]
    prompt_tmpl, note = MODULE_TEMPLATES[mod_key]
    prompt = prompt_tmpl.format(obj1=obj1, obj2=obj2)
    target_objects = [obj1, obj2]

    # Measure areas on the clean base image
    base_img = base_sample["image"]
    base_areas = compute_clipseg_areas(base_img, target_objects)

    # Generate hallucinated version via img2img
    seed = 2000 + idx
    generator = torch.Generator(device=device).manual_seed(seed)
    out_image = pipe(
        prompt=prompt,
        image=base_img,
        strength=STRENGTH,
        guidance_scale=GUIDANCE_SCALE,
        num_inference_steps=NUM_STEPS,
        generator=generator,
    ).images[0]

    # Save clean and stamped versions
    hal_path = f"{DIRS['hallucinated']}/hallucinated_{idx:02d}.png"
    out_image.save(hal_path)
    stamped_path = f"{DIRS['hallucinated']}/hallucinated_{idx:02d}_{mod_key}.png"
    stamp_module_banner(out_image, mod_key).save(stamped_path)

    # Measure areas after hallucination
    hal_areas = compute_clipseg_areas(out_image, target_objects)
    delta_areas = {obj: round(hal_areas[obj] - base_areas[obj], 2) for obj in target_objects}

    records.append({
        "image_id": f"img_{idx:02d}",
        "source_coco_id": base_sample["image_id"],
        "module_key": mod_key,
        "module_name": PAPER_MODULES[mod_key]["name"],
        "paper": PAPER_MODULES[mod_key]["paper"],
        "hallucination_type": PAPER_MODULES[mod_key]["hallucination_type"],
        "target_objects": target_objects,
        "prompt": prompt,
        "seed": seed,
        "strength": STRENGTH,
        "guidance_scale": GUIDANCE_SCALE,
        "steps": NUM_STEPS,
        "base_areas_pct": base_areas,
        "hallucinated_areas_pct": hal_areas,
        "delta_areas_pct": delta_areas,
        "base_total_pct": round(sum(base_areas.values()), 2),
        "hallucinated_total_pct": round(sum(hal_areas.values()), 2),
        "delta_total_pct": round(sum(delta_areas.values()), 2),
        "file_path": hal_path,
        "labeled_file_path": stamped_path,
        "hallucination_description": note,
        "model_generation": f"{MODEL_ID} ({MODEL_VERSION})",
        "model_segmentation": SEG_MODEL_ID,
    })
    print(f"  Generated {idx}/10 - {mod_key} - objects: {target_objects}")

# =============================================================================
# 6. Quantitative Analysis
# =============================================================================
df = pd.DataFrame(records)
# Flatten nested dicts for CSV
df_export = df.copy()
for col in ["base_areas_pct", "hallucinated_areas_pct", "delta_areas_pct", "target_objects"]:
    df_export[col] = df_export[col].apply(json.dumps)
df_export.to_csv(f"{DIRS['results']}/before_after_comparison.csv", index=False)

print("\n=== Quantitative Summary (Object Area % before vs after) ===")
summary_cols = ["image_id", "module_key", "target_objects",
                 "base_total_pct", "hallucinated_total_pct", "delta_total_pct"]
print(df[summary_cols].to_string(index=False))

# Bar chart comparison
x = np.arange(len(df))
width = 0.38
fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - width / 2, df["base_total_pct"], width, label="Base (Before)")
ax.bar(x + width / 2, df["hallucinated_total_pct"], width, label="Hallucinated (After)")
ax.set_xticks(x)
ax.set_xticklabels([f"{r.image_id}\n({r.module_key})" for r in df.itertuples()], fontsize=8)
ax.set_ylabel("Cumulative Object Area (% of Image)")
ax.set_title("Object Area Comparison: Base Image vs. After Intentional Hallucination")
ax.legend()
plt.tight_layout()
plt.savefig(f"{DIRS['results']}/before_after_area_chart.png", dpi=200)
plt.show()

# Before/After visual grid
fig, axes = plt.subplots(10, 2, figsize=(8, 36))
for i, rec in enumerate(records):
    base_img = base_for_hallucination_set[i]["image"]
    hal_stamped = Image.open(rec["labeled_file_path"])
    axes[i, 0].imshow(base_img)
    axes[i, 0].set_title(f"{rec['image_id']} Base: {rec['target_objects']}")
    axes[i, 0].axis("off")
    axes[i, 1].imshow(hal_stamped)
    axes[i, 1].set_title(f"{rec['image_id']} After (Δ total={rec['delta_total_pct']}%)")
    axes[i, 1].axis("off")
plt.tight_layout()
plt.savefig(f"{DIRS['results']}/before_after_grid.png", dpi=150)
plt.show()

# =============================================================================
# 7. Qualitative Analysis Template (filled after visual inspection)
# =============================================================================
print("\n=== Qualitative Analysis Framework ===")
print("For each of the 10 hallucinated images, the following is documented:")
print("- Prompt used")
print("- Objects and their area percentages (before/after)")
print("- Intended hallucination type and observed effect\n")

for rec in records:
    print(f"--- {rec['image_id']} ({rec['module_key']}) ---")
    print(f"COCO ID: {rec['source_coco_id']}")
    print(f"Objects: {rec['target_objects']}")
    print(f"Prompt: {rec['prompt']}")
    print(f"Base areas: {rec['base_areas_pct']}")
    print(f"After areas: {rec['hallucinated_areas_pct']}")
    print(f"Delta: {rec['delta_areas_pct']} (total Δ={rec['delta_total_pct']}%)")
    print(f"Intended hallucination: {rec['hallucination_type']}")
    print(f"Model: {rec['model_generation']}")
    print()

print("Analysis complete. See results/ folder for CSV, charts, and grid.")
print("All generation parameters (prompt, seed, strength, guidance, steps) are saved in the CSV for verification.")
