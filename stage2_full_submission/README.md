# Stage 2: Hallucinations in Text-to-Image Models on COCO Dataset

**Students**: Boris Gino (ID: 311907042), Ofir Hadad (ID: 316550250)

## Overview
This repository implements Stage 2 of the assignment: generating intentional hallucinations with Stable Diffusion v1.5 (img2img) on MS-COCO images that contain exactly two objects, measuring object area percentages with CLIPSeg, and providing quantitative + qualitative analysis linked to the three papers reviewed in the companion document.

## Models
- **Generation**: `runwayml/stable-diffusion-v1-5` (v1.5)
- **Segmentation**: `CIDAS/clipseg-rd64-refined`

## Structure
```
data/
  original/          # 10 pure original COCO images (exactly 2 objects)
  hallucinated/      # 10 intentionally hallucinated images + banner-stamped versions
results/
  before_after_comparison.csv
  before_after_area_chart.png
  before_after_grid.png
stage2_hallucinations_organized.py   # Clean, well-commented scientific Python code
stage2_qualitative_analysis.md       # Full quantitative + qualitative analysis
```

## How to Run
1. Install dependencies:
   ```bash
   pip install torch torchvision diffusers transformers datasets pandas matplotlib pillow
   ```
2. Run the script (requires GPU recommended):
   ```bash
   python stage2_hallucinations_organized.py
   ```
3. All prompts, seeds, and settings are saved in the CSV for full transparency and reproducibility.

## Hallucination Types (from Paper Review)
- **ToMe**: Attribute / texture bleeding across objects
- **Science-T2I**: Scientific illusions (physics/biology violations)
- **Attention-Overlap**: Entity missing or severe spatial overlap

See `stage2_qualitative_analysis.md` for the per-image description of prompts, object percentages, and which parts are hallucinated.
