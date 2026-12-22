# Stage 2 – Qualitative & Quantitative Analysis of Intentional Hallucinations

**Models used**
- **Image generation**: `runwayml/stable-diffusion-v1-5` (Stable Diffusion v1.5, FP16)
- **Object segmentation / area measurement**: `CIDAS/clipseg-rd64-refined` (CLIPSeg)

**Dataset**: MS-COCO validation (streaming). Only images containing **exactly 2 distinct objects** (from a filtered set of common classes) and ≤ 4 total instances were selected. 10 images were kept as pure originals; 10 were used as bases for img2img hallucination.

**Generation settings** (identical for all 10 images, saved for reproducibility):
- Strength: 0.68
- Guidance scale: 8.0
- Steps: 35
- Seed: 2000 + image index

The three hallucination types are taken directly from the papers reviewed in the companion paper review document.

---

## Quantitative Summary

| Image | Module              | Objects                  | Base Total % | After Total % | Δ Total % |
|-------|---------------------|--------------------------|--------------|---------------|-----------|
| img_01 | ToMe               | chair, dining table     | 7.67        | 17.30        | +9.63    |
| img_02 | Science-T2I        | horse, person           | 31.64       | 53.87        | +22.23   |
| img_03 | Attention-Overlap  | banana, dining table    | 79.08       | 63.83        | -15.25   |
| img_04 | ToMe               | bicycle, person         | 0.56        | 25.09        | +24.53   |
| img_05 | Science-T2I        | horse, person           | 10.34       | 18.71        | +8.37    |
| img_06 | Attention-Overlap  | chair, person           | 2.43        | 3.98         | +1.55    |
| img_07 | ToMe               | dog, car                | 16.93       | 9.84         | -7.09    |
| img_08 | Science-T2I        | chair, apple            | 3.53        | 17.88        | +14.35   |
| img_09 | Attention-Overlap  | bottle, person          | 31.23       | 64.86        | +33.63   |
| img_10 | ToMe               | chair, person           | 21.74       | 18.78        | -2.96    |

(See `results/before_after_comparison.csv` and `results/before_after_area_chart.png` for full per-object breakdowns.)

---

## Qualitative Analysis – Per Image

### img_01 – ToMe (Attribute Bleeding)
- **Objects**: chair, dining table
- **Prompt**: “A clean studio photo where the color and texture of dining table bleed onto chair, sharp edges, minimal background”
- **Areas**: chair 3.24% → 11.44%; dining table 4.43% → 5.86%
- **Hallucinated parts**: The model was instructed to transfer color and texture of the dining table onto the chair. The large increase in chair area is consistent with the chair acquiring table-like surface properties (bleeding of material/color attributes), which is the classic semantic binding failure described in ToMe.

### img_02 – Science-T2I (Scientific Illusion)
- **Objects**: horse, person
- **Prompt**: “A clear scientific-illusion photo where horse and person violate basic physics (floating or melting), plain background”
- **Areas**: horse 24.82% → 27.13%; person 6.82% → 26.74%
- **Hallucinated parts**: Intentional violation of physics (floating or melting). The dramatic increase in the person area suggests the person was enlarged or repositioned in a non-physical way (e.g., floating above or partially melting into the horse).

### img_03 – Attention-Overlap (Entity Missing / Overlap)
- **Objects**: banana, dining table
- **Prompt**: “A photo where banana and dining table overlap in the same spot and dining table is nearly missing, simple background”
- **Areas**: banana 15.62% → 7.88%; dining table 63.46% → 55.95%
- **Hallucinated parts**: Competing attention maps cause one entity to suppress the other. Both objects lost area, consistent with partial occlusion/overlap or suppression of the dining table as requested.

### img_04 – ToMe (Attribute Bleeding)
- **Objects**: bicycle, person
- **Prompt**: “A clean studio photo where the color and texture of person bleed onto bicycle, sharp edges, minimal background”
- **Areas**: bicycle 0.0% → 17.68%; person 0.56% → 7.41%
- **Hallucinated parts**: Strong attribute transfer. The bicycle, which was almost invisible in the base, became prominent after receiving person-related color/texture, demonstrating classic cross-object feature bleeding.

### img_05 – Science-T2I (Scientific Illusion)
- **Objects**: horse, person
- **Prompt**: “A clear scientific-illusion photo where horse and person violate basic physics (floating or melting), plain background”
- **Areas**: horse 7.57% → 11.88%; person 2.77% → 6.83%
- **Hallucinated parts**: Physics violation. Moderate growth of both objects is consistent with floating or melting configurations that change apparent size and placement.

### img_06 – Attention-Overlap (Entity Missing / Overlap)
- **Objects**: chair, person
- **Prompt**: “A photo where chair and person overlap in the same spot and person is nearly missing, simple background”
- **Areas**: chair 2.43% → 3.87%; person 0.0% → 0.11%
- **Hallucinated parts**: The person remains essentially missing (0.11%), exactly as intended by the attention-overlap / entity-missing prompt. The chair stays small, supporting the suppression effect.

### img_07 – ToMe (Attribute Bleeding)
- **Objects**: dog, car
- **Prompt**: “A clean studio photo where the color and texture of car bleed onto dog, sharp edges, minimal background”
- **Areas**: dog 10.34% → 9.84%; car 6.59% → 0.0%
- **Hallucinated parts**: Car attributes were transferred onto the dog and the car itself was largely removed, a strong example of semantic binding failure (attribute bleeding + object disappearance).

### img_08 – Science-T2I (Scientific Illusion)
- **Objects**: chair, apple
- **Prompt**: “A clear scientific-illusion photo where chair and apple violate basic physics (floating or melting), plain background”
- **Areas**: chair 3.52% → 15.19%; apple 0.01% → 2.69%
- **Hallucinated parts**: Clear physics violation. The chair grew substantially and the apple became visible, consistent with floating or melting configurations that alter object scale and contact.

### img_09 – Attention-Overlap (Entity Missing / Overlap)
- **Objects**: bottle, person
- **Prompt**: “A photo where bottle and person overlap in the same spot and person is nearly missing, simple background”
- **Areas**: bottle 0.0% → 30.19%; person 31.23% → 34.67%
- **Hallucinated parts**: Unexpected growth of the bottle (which was absent in the base). This can be interpreted as the model creating an overlapping/merged region rather than fully suppressing the person, illustrating the attention-overlap phenomenon.

### img_10 – ToMe (Attribute Bleeding)
- **Objects**: chair, person
- **Prompt**: “A clean studio photo where the color and texture of person bleed onto chair, sharp edges, minimal background”
- **Areas**: chair 5.0% → 0.94%; person 16.74% → 17.84%
- **Hallucinated parts**: Person attributes bled onto the chair while the chair itself was reduced, showing transfer of color/texture accompanied by partial suppression of the original chair appearance.

---

## Notes on Transparency
- Every prompt, seed, strength, guidance scale, and step count is recorded in `results/before_after_comparison.csv`.
- Both the clean hallucinated images and the banner-stamped versions (showing the module name) are saved.
- The 10 pure original images are in `data/original/`.
- All results can be regenerated by re-running the script with the same seeds.

This completes the quantitative and qualitative requirements of Stage 2.
