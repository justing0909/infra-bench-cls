# Model inputs vs pretraining inputs (R2#13, R2#14)

Audited 2026-12-13 from `curation/stac_imagery.py` and the evaluation notebooks
(`lp_1.0x`; the 0.3x and ft notebooks use the same band indices, normalisation,
image size and checkpoints). Key lines were spot-checked by hand.

## What every tile stores

- **Sentinel-2:** Planetary Computer `sentinel-2-l2a` (Level-2A surface reflectance),
  bands B04, B03, B02, B08, B8A, B11, B12, resampled to the first band's 10 m grid,
  stored as uint8 via `clip(DN / 10000 * 255)`. The L2A `BOA_ADD_OFFSET` (+1000 DN
  for processing baseline 04.00 and later, i.e. most 2022+ scenes) is **not**
  removed.
- **Sentinel-1:** `sentinel-1-rtc`, VV and VH, `10·log10`, clipped to [-30, 10] dB.
  A missing scene is stored as zeros.
- Tile: ~61 × 61 px (600 m), resized bilinearly to 224 × 224 in every notebook.

## Per model

| Model | Fed | Normalisation | Pretrained on | Mismatch |
|---|---|---|---|---|
| SatlasPretrain S2 | S2 L2A, 7 bands (B04,B03,B02,B08,B8A,B11,B12) | 2–98 percentile, one range over all bands | `Sentinel2_SwinB_SI_MS`, 9 S2 bands; Satlas DatasetSpec.md: ESA TCI 8-bit + `clip(DN/32)`; our Table S2 says L1C | L2A not L1C; 7 of 9 bands (first conv replaced by the mean of the 9 pretrained filters); not Satlas's own scaling |
| SatlasPretrain S1 | S1 RTC [VH, VV] | clip to [-25, 0] dB → [0, 1] | `Sentinel1_SwinB_SI`, [VH, VV] | Missing S1 (stored 0 dB) maps to the maximum, 1.0 |
| Prithvi-EO-2.0 300M | S2 L2A B02,B03,B04,B8A,B11,B12, T=1 | 2–98 percentile | HLS (30 m) | Product, resolution, and HLS mean/std not used |
| CROMA base | 12 S2 slots (B01,B05,B06,B07,B09 zero-filled) + S1 VV,VH | percentile, separately per modality | joint S1 + S2 | 5 of 12 S2 bands are zeros |
| OlmoEarth v1.1 Base | S2 L2A 6 real bands in 12 slots (B08 zeroed) | percentile, then ×10000, then OlmoEarth `SENTINEL2_L2A` normaliser | `sentinel2_l2a` | Stretched values passed as reflectance; zero slots unmasked; month index 6 = July (0-based), comment says June |
| DINOv3 ViT-L | S2 RGB (B04,B03,B02) | percentile, then ImageNet mean/std | web images (`pretrain-lvd1689m`) | None intended: the web checkpoint is the deliberate choice (a general-purpose model that never saw satellite pretraining) |
| ResNet-18 | all 9 bands (S2 + S1 dB) | one percentile range over all 9 | random init | uint8 reflectance and dB share one stretch |
| AlphaEarth | precomputed 64-D 2024 annual embeddings | none | Google Satellite Embedding V1 | Not from our imagery; fetch script not in the repo |

## For the reviewer

- **R2#13** is right: Satlas S2 was pretrained on L1C and evaluated on L2A, with
  7 of its 9 bands and a generic percentile stretch instead of its own scaling.
  "Exact modality" should go.
- **R2#14:** nothing in the repo says Satlas S1 was pretrained on L1C; the
  notebooks feed it S1 RTC VH/VV, matching its Sentinel-1 checkpoint. Check the
  manuscript text itself.

## For the rerun spec (decisions, not yet changed)

The rerun is a chance to fix these, at the cost of not being comparable with the
submitted numbers:

1. Remove the L2A `BOA_ADD_OFFSET` for baseline ≥ 04.00 scenes (needs the scene's
   processing baseline; the date recovery in `imagery_dates/` records item ids).
2. Use each model's own normalisation where it publishes one (Satlas DN/32 and
   TCI scaling, Prithvi HLS mean/std, CROMA, OlmoEarth on real reflectance).
3. OlmoEarth: mask the zero-filled bands and fix the month index.
4. Handle missing S1 explicitly instead of zeros that read as 0 dB.

Suggested split (2026-12-13): 1, 3 and 4 are bugs to fix; the shared percentile
stretch and the band subsets (Satlas 7 of 9, CROMA zero slots) are protocol
choices to keep and state.
