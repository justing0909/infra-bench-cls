# Evaluation protocol: what is shared, what is per model (draft for the rerun spec)

Reviewer context: R2#2 ("rankings combine architecture, input modality, preprocessing
and optimization"; asks for a controlled same-input comparison) and R2#13 (Satlas
input mismatch). The action plan already commits to two experiments: models on
their own modalities, and models on a common input.

## Two kinds of setting, with fixed bounds

**A. Experimental protocol: identical for every model, in every run.** Changing any
of these for one model makes the comparison unfair, so none of them may vary:

- the asset set, labels (whichever label version the spec picks) and the class scheme
- the spatial split and the label-fraction subsamples and seeds
- the tile: same asset-centred 600 m extent, same scenes (the recovered item ids)
- augmentation (same transforms, same probabilities)
- linear probe recipe: frozen backbone, same head, same epochs, same LR search grid,
  same early-stopping rule
- fine-tuning budget: same epochs, same early-stopping rule, same LR search grid;
  the optimizer *schedule* follows each architecture family's convention (LLRD for
  ViTs, uniform LR for Swin), per R1#8, and is stated as such
- metrics, and how confidence intervals are computed

**B. Model interface: set to each model's pretraining, as closely as the data allows.**
These are properties of the model, not choices of ours. Feeding a model something
other than what it was trained on measures the mismatch, not the model:

- which bands, in which order
- the radiometric scaling / normalisation the model was trained with
- input size (pixels), and time/date inputs where the model takes them
- missing-band handling (masks where the model supports them)

The bound between them: **A is everything about the task and the training budget;
B is everything about how pixels are encoded for a given backbone.** Nothing else
is left free.

## What is fixed by our data (applies to both tracks)

- Product: Sentinel-2 **L2A** only (Planetary Computer has no L1C collection), and
  Sentinel-1 RTC. Models pretrained on L1C (Satlas S2, CROMA) get L2A: a stated
  limitation, not fixable in this pipeline.
- Stored S2 bands: B04, B03, B02, B08, B8A, B11, B12 at 10 m, uint8 (`DN/10000·255`).
  Missing: B01, B05, B06, B07, B09 (and B10). These **can** be re-fetched for the
  exact same scenes once the date recovery has the item ids (a pinned refetch).

## Current state vs recommendation, per model

Track N = native interface (B set per model). Track C = controlled input
(the same input for every model that can take it).

| Model | Now: bands | Now: normalisation | Model's own interface (B) | Track N recommendation | In Track C? |
|---|---|---|---|---|---|
| Satlas S2 (Swin-B, MS) | 7 S2 bands; conv1 = mean of 9 filters | shared 2–98 percentile | 9 bands: TCI R,G,B + B05,B06,B07,B08,B11,B12 (L1C); TCI/255, others `clip(DN/32)/255` | refetch B05–B07; feed the 9 in Satlas order with Satlas scaling; no conv1 surgery | yes |
| Satlas S1 (Swin-B) | VH, VV | clip [-25, 0] dB → [0, 1] | VH, VV, Satlas S1 scaling (**confirm** from Satlas Normalization.md) | use Satlas S1 scaling; mask/skip missing S1 | no (S1 only) |
| Prithvi-EO-2.0 300M TL | B02,B03,B04,B8A,B11,B12 | shared percentile | HLS 6 bands, HLS mean/std, 224 px; optional time/location | HLS mean/std on reflectance; keep 224 | yes |
| CROMA base | 12 S2 slots (5 zero) + VV,VH | percentile per modality | 12 S2 bands (L1C) + S1 VV,VH, 120 px, CROMA's own normalisation (**confirm**) | refetch B01,B05–B07,B09 to fill the slots; 120 px; CROMA normalisation | yes |
| OlmoEarth v1.1 Base | 6 real bands in 12 slots | percentile ×10000 → OlmoEarth normaliser | S2 L2A 12 bands, OlmoEarth normaliser on reflectance DN, timestamps, masks | refetch; feed real DN; mask absent bands; real acquisition date (fixes the month bug) | yes |
| DINOv3 ViT-L (web) | RGB | percentile → ImageNet mean/std | RGB, ImageNet mean/std, 224 | keep; state that the RGB stretch is ours (web images have no reflectance scale) | yes |
| ResNet-18 / new baselines | 9 bands | one percentile over 9 | none (from scratch) or ImageNet (RGB, ImageNet stats) | from-scratch: Track C input; ImageNet: RGB + ImageNet stats | yes |
| AlphaEarth | 64-D 2024 embeddings | none | fixed embeddings | unchanged; LP only | no (no pixels) |

**Track C (controlled) input, recommended:** the 6 bands every S2 model can take
(B02, B03, B04, B8A, B11, B12) — or RGB only if the spec wants DINOv3 and the
ImageNet baselines on identical input — with one shared normalisation
(per-band mean/std computed on the training split). Models whose first layer
expects different bands get a documented adapter, applied identically to all.

## Bugs fixed in both tracks (agreed 2026-12-13)

1. Remove the L2A `BOA_ADD_OFFSET` (−1000 DN) for scenes with processing baseline
   ≥ 04.00 (baseline recorded per tile by `imagery_dates/recover_scene_dates.py`).
2. Missing Sentinel-1: mask or skip, never zeros read as 0 dB.
3. OlmoEarth: mask zero-filled bands; correct the month index.

## Open decisions for the spec

1. Run both tracks, or Track N only plus a smaller Track C (e.g. LP only)?
2. Refetch the missing bands (B01, B05–B07, B09) for the pinned scenes? Needed for
   Satlas S2, CROMA and OlmoEarth to get their full interface.
3. Track C input: 6 common S2 bands, or RGB?
