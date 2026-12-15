# Revision rerun: what the compute showed (handoff, 2026-12-15; ViT-L rerun included)

For whoever picks up the Infra-Bench CLS revision (journal: Big Earth Data) from here.
This summarises the model rerun done for the reviewer response: what was run, where
everything is, what the numbers say, and what is still open. Numbers are test
macro-F1 unless stated, mean over 3 seeds.

## 1. What was run

All 296 GPU runs in `evaluation/rerun/matrix.csv` finished on GMU Hopper (A100
3g.40gb slices, bf16 autocast), plus 16 AlphaEarth linear-probe runs done locally
on CPU. The 19 random-init ViT-L fine-tuning runs were then redone under the DeiT
recipe (section 4, item 1); the results folder holds the new ones. Every run was checked: full 25 epochs, complete test sets, 11 classes.

**Data and labels.** 18,738 tiles (the 18,750 v1 tiles minus 12 cable landing
stations that OSM tags as data centres; the exclusion list is private, in
`private/excluded_tiles.csv`). Original OSM labels. 11 classes: the three
substation classes are merged into one. Main split: 13,076 train / 2,850 val /
2,812 test. Sentinel-2 L2A from the Planetary Computer, scenes recovered and
pixel-verified for every tile (`evaluation/analysis/imagery_dates/`).

**Experiments.**

| Experiment | What | Runs |
|---|---|---|
| native | each model on its own bands, scaling and input size; LP and FT; 3 seeds (314, 271, 161) | 48 |
| rgb (controlled, for R2#2) | every model on RGB only (B04, B03, B02); LP and FT; 3 seeds | 48 |
| fractions | label efficiency, native track: 10/30/50/70% of training labels x 3 stratified subsamples; LP and FT | 192 |
| hemisphere (R2#8, R3#6) | train on the West (N/C/S America), test on West test (1,188) and all of the East (10,347); native, FT, seed 314 | 8 |

**Models.** Six foundation models: Satlas S2 (Swin-B), Satlas S1, Prithvi-EO-2.0
300M, CROMA, OlmoEarth v1.1 Base, DINOv3 ViT-L/16 (web checkpoint `lvd1689m`, chosen
deliberately). AlphaEarth (precomputed 64-D 2024 embeddings: LP only, no RGB track,
no FT). Four baselines suggested by a co-author: ViT-L ImageNet, ViT-L random init,
ResNet-50 ImageNet, ResNet-50 random init. ImageNet baselines are RGB-only; the
random-init ones also run on all bands in the native track. **The model set is
final: the user declined adding DINOv3-SAT.**

**Protocol.** Shared across all models: data, split, scenes, augmentation, label
fractions, seeds, LP recipe (frozen backbone, Dropout 0.1 + Linear, AdamW 1e-3, 25
epochs, batch 16), class-weighted cross-entropy capped at 10, best-val-macro-F1
epoch. FT recipes follow each architecture family's published convention:

- ViT foundation models: AdamW 6e-5 with layer-wise decay 0.75, head 1e-3, wd 0.05, 5% warmup + cosine.
- Swin (Satlas) and ImageNet ResNet-50: AdamW 1e-4 uniform, wd 1e-4, 500-step warmup.
- Random-init ResNet-50: AdamW 1e-3, wd 1e-4, 5% warmup.
- Random-init ViT-L: DeiT's from-scratch convention, 5e-4 x batch/512 (1.56e-5), wd 0.05,
  5% warmup, no layer decay. DeiT's heavier augmentation was not adopted, because
  augmentation is shared across all models. This replaced the CNN recipe, under
  which ViT-L did not train. See section 4.

**Preprocessing bugs fixed for the rerun** (found by the input audit,
`evaluation/analysis/model_inputs.md`):

- the L2A +1000 BOA offset, removed per tile using each scene's processing baseline;
- missing Sentinel-1 handled properly instead of being read as zeros (0 dB);
- OlmoEarth: zero-band masking and its 0-based month index;
- Satlas: now gets all 9 of its bands;
- CROMA: no longer gets zero-filled slots.

The missing S2 bands (B01, B05, B06, B07, B09) and ESA's true-colour image were
re-fetched from the same pinned scenes.

## 2. Where things are

| What | Where |
|---|---|
| Rerun code | `evaluation/rerun/` (`train.py`, `models.py`, `inputs.py`, `data.py`, `matrix.py`, `README.md` with the Hopper steps) |
| Per-run metrics | `evaluation/rerun/results/infrabench_rerun_results/<run>/metrics.json` (committed) |
| Per-tile predictions | same folders, `predictions_{test,val,test_ood}.csv`; 330 MB, **local only** (gitignored) |
| Tables | `evaluation/rerun/results/tables/` (`main`, `fractions_{ft,lp}`, `hemisphere`, `per_class_{ft,lp}`, `all_runs.csv`); rebuild with `python -m evaluation.rerun.summarize` |
| Quick-look figures | `evaluation/rerun/results/figures/1_tracks.png` ... `9_gains.png` (gitignored; rebuild with `python -m evaluation.rerun.plot_results`). Not the paper's final figures. |
| AlphaEarth LP | `evaluation/rerun/alphaearth_lp.py` |
| Spec decisions | `evaluation/analysis/protocol_matrix.md`, `model_inputs.md` |

## 3. Results

### 3.1 Main table (full labels)

| Model | Native FT | Native LP | RGB FT | RGB LP |
|---|---|---|---|---|
| OlmoEarth | **0.632** ± 0.025 | 0.326 | 0.435 | 0.210 |
| DINOv3 (web) | 0.624 ± 0.010 | **0.440** | **0.624*** | **0.440*** |
| Satlas S2 | 0.620 ± 0.017 | 0.391 | 0.508 | 0.289 |
| Prithvi-EO-2.0 | 0.552 | 0.332 | 0.492 | 0.232 |
| CROMA | 0.551 | 0.347 | 0.338 | 0.220 |
| Satlas S1 | 0.337 | 0.215 | – | – |
| AlphaEarth | – | 0.231 | – | – |
| ResNet-50 ImageNet | – | – | 0.482 | 0.309 |
| ViT-L ImageNet | – | – | 0.416 | 0.299 |
| ResNet-50 random init | 0.359 | 0.097 | 0.257 | 0.105 |
| ViT-L random init | 0.358 ± 0.019 | 0.246 | 0.223 ± 0.001 | 0.166 |

\* DINOv3's native input is RGB, so its RGB entries are its native runs; the
duplicate RGB runs were dropped. Full table with SDs and accuracy:
`results/tables/main.md`.

- **Fine-tuned on own inputs:** OlmoEarth, DINOv3 and Satlas S2 are tied within one SD.
  Prithvi and CROMA come next, about 0.07 lower.
- **Linear probe:** DINOv3 leads clearly.
- **Fine-tuning beats LP** by 0.18–0.31 for every foundation model.

### 3.2 The extra bands carry the EO models' advantage (R2#2)

Gain from own inputs over RGB-only (native − RGB):

| Model | FT | LP |
|---|---|---|
| CROMA | +0.21 | +0.13 |
| OlmoEarth | +0.20 | +0.12 |
| Satlas S2 | +0.11 | +0.10 |
| Prithvi | +0.06 | +0.10 |
| ViT-L random init | +0.14 | +0.08 |
| ResNet-50 random init | +0.10 | −0.01 |

All models see the same 10 m pixels, so this is bands (plus each model's own
scaling), not resolution. Even the from-scratch baselines gain when fine-tuned
(ViT-L +0.14, ResNet-50 +0.10), so the extra bands carry real signal for any model.

### 3.3 EO pretraining buys little on the same RGB pixels

Gain over ViT-L ImageNet, both on RGB:

| Model | FT | LP |
|---|---|---|
| DINOv3 (web, not EO) | +0.21 | +0.14 |
| Satlas S2 | +0.09 | −0.01 |
| Prithvi | +0.08 | −0.07 |
| ResNet-50 ImageNet | +0.07 | +0.01 |
| OlmoEarth | +0.02 | −0.09 |
| CROMA | −0.08 | −0.08 |
| ResNet-50 random init | −0.16 | −0.19 |
| ViT-L random init | −0.19 | −0.13 |

- **ImageNet pretraining itself is worth +0.19** on the same ViT-L architecture
  (0.416 vs 0.223 from scratch, RGB fine-tuning). So pretraining clearly helps;
  what doesn't help much is EO-specific pretraining over generic pretraining.
- **On RGB fine-tuning,** an ImageNet ResNet-50 (0.482) beats OlmoEarth (0.435) and CROMA (0.338).
- **On RGB linear probing,** both ImageNet baselines beat every EO model; only DINOv3 beats them.

**Headline for the discussion:** EO models earn their advantage through
multispectral input, not through better visual representations. A strong
web-image model (DINOv3) matches or beats them where the input is the same.

**Discussion context the user collected:**

- Colleagues have independently reported that the value of EO pretraining is mixed
  ("why not just a well-trained deep learning model").
- The EO-DINO paper's tables point the same way. On RGB, a DINOv3 row (apparently
  DINOv3-SAT) is at or above every EO model. EO models gain mainly with all 12 bands
  (TerraMind 0.674 → 0.864, OlmoEarth 0.678 → 0.867). On sub-metre RGB (NWPU VHR-10),
  DINOv3 and EO-DINO score about 45–47 AP against 14–19 for S2-trained EO models,
  though resolution confounds that comparison.
- Their ResNet-18 beating "DINOv3 (web)" is likely protocol (end-to-end FT vs frozen
  features) plus a largely spectral task: image statistics alone reach 0.64 there.
- **Our niche:** neither of their tables tests a web model on Sentinel-2 RGB at
  10 m, and our controlled track does exactly that.

### 3.4 Label efficiency (native track)

FT, test macro-F1 at each share of training labels:

| Model | 10% | 30% | 50% | 70% | 100% |
|---|---|---|---|---|---|
| Satlas S2 | **0.437** | 0.500 | 0.538 | 0.579 | 0.620 |
| DINOv3 | 0.384 | 0.480 | 0.575 | 0.580 | 0.624 |
| OlmoEarth | 0.370 | 0.471 | 0.548 | 0.574 | 0.632 |
| CROMA | 0.351 | 0.415 | 0.513 | 0.525 | 0.551 |
| Prithvi | 0.331 | 0.432 | 0.515 | 0.480 | 0.552 |
| ResNet-50 random init | 0.201 | 0.271 | 0.309 | 0.318 | 0.359 |
| Satlas S1 | 0.245 | 0.275 | 0.309 | 0.301 | 0.337 |
| ViT-L random init | 0.210 | 0.261 | 0.327 | 0.323 | 0.358 |

- **Low labels:** Satlas S2 holds up best at 10%.
- **Full labels:** the top three converge by 100%.
- **Linear probe** curves are flatter. DINOv3 leads from 70% up; Satlas S2 is close
  throughout.
- **Noise:** a few points are non-monotonic (Prithvi FT at 70%, some LP points), but
  the SDs overlap, so this is subsample noise.

### 3.5 Train West, test East (seed 314, FT)

| Model | West test | East | Change |
|---|---|---|---|
| Satlas S2 | 0.605 | 0.448 | −0.16 |
| DINOv3 | 0.579 | 0.452 | −0.13 |
| OlmoEarth | 0.540 | 0.353 | −0.19 |
| CROMA | 0.531 | 0.342 | −0.19 |
| Prithvi | 0.458 | 0.387 | −0.07 |
| ResNet-50 random init | 0.420 | 0.255 | −0.17 |
| Satlas S1 | 0.317 | 0.249 | −0.07 |
| ViT-L random init | 0.359 | 0.219 | −0.14 |
| AlphaEarth (LP) | 0.265 | 0.162 | −0.10 |

- **Every model drops.**
- **Best transfer:** DINOv3 and Satlas S2.
- **Biggest losses:** OlmoEarth and CROMA.
- **Prithvi** drops least but starts low.
- **Unreliable classes:** wind farms and ports have too few Western tiles to score.
  `hemisphere.md` also gives East F1 over the other 9 classes.

### 3.6 Per class, confusion, region, sector, footprint

**Per class** (native FT):

- **Easy:** airport (0.81–0.89 across the five strongest FMs), train station, solar
  farm, data centre.
- **Hard:** power plant (0.27–0.40) and water treatment (0.14–0.21).
- **Too few test tiles:** port and wind farm have **3 test tiles each**, so their
  per-class F1 is noise. Report them with that caveat or leave them out.

**Confusion** (6 FMs × 3 seeds pooled):

- **Substation is the catch-all.** It absorbs 34% of power plants, 25% of water
  treatment and 23% of wastewater.
- **Water treatment is the hardest class.** Only 18% are recognised; the rest
  scatter to storage tank (26%), substation (25%) and wastewater (16%).
- **Power plants** go mostly to substation (34%) and storage tank (11%).

**Region** (FT native):

- **Highest:** North America, Oceania and Asia.
- **Lowest:** Central America, Africa and Europe.
- **Model order** barely changes between regions.
- **Class mixes differ by region.** Europe has 61 of the 100 test data centres and no
  airports, so compare models within a region, not regions against each other.

**Sector** (macro-F1 within each sector's own classes):

- **Transport is easy** (about 0.87).
- **Water is hard** (about 0.5).
- **Telecom** is a single class, so its value is the data-centre F1.

**Footprint** (share of the 600 m tile covered by the OSM polygon, from
`evaluation/analysis/asset_footprint_share.py`; point-mapped assets have no area):

- **Across classes:** large footprints help (airports cover a median 88% of the tile),
  but they are not the whole story. Storage tanks and train stations cover under
  0.1% of the tile and still score 0.5–0.65, because their surroundings give them
  away.
- **Within a class:** the larger half of footprints is recognised more often for
  wastewater (+0.30), substation (+0.22) and data centre (+0.21).
- **Reading:** the models use context, and size matters most where context is not
  distinctive.

### 3.7 SatlasPretrain overlap audit (R2#3; done before the rerun)

**Question:** do our assets appear as labelled objects in SatlasPretrain, the data
Satlas was pretrained on?

**Method:**

- **Code and outputs:** `evaluation/analysis/satlas_colocation/`, run on Hopper.
  Results are in `results/SUMMARY.md`, `summary.csv` and `per_asset.csv`.
- **Classes:** only the four with a strict 1:1 Satlas counterpart: airport, power
  plant, solar farm, wastewater plant.
- **Matching rule:** an asset matches if it lies within 500 m of a Satlas label
  polygon of the same class (point-to-polygon distance). A power/solar cross-mapping
  was also checked.

**Findings:**

- **Overall:** 1,906 of 3,346 audited assets (57.0%) match at 500 m; 1,846 of those
  lie inside the polygon.
- **By class:** airports 87.9%, wastewater 64.6%, solar farms 28.1%, power plants 22.8%.
- **In Satlas training tiles:** 1,705 of the matches, which is 51.0% of the audited
  assets and 9.1% of the whole 18,750-tile benchmark.
- **Test split:** 309 of the 521 audited test assets match, 285 of them in Satlas
  training tiles.
- **Threshold sensitivity:** moving the threshold (250 m, 1 km, or the 600 m tile
  box) changes the shares by at most 1.4 points.

**Status:** the reviewer response is written and approved; the manuscript action
was trimmed at the user's request. The follow-up in section 4, item 5(a), would test
whether the overlap actually inflates Satlas's scores. It needs no GPU.

## 4. Caveats and open items

1. **Random-init ViT-L was rerun under the DeiT recipe** (19 runs, done
   2026-12-15). Under the shared CNN recipe (AdamW 1e-3) it did not train:
   FT 0.128 native and 0.099 RGB, below its own LP. Under DeiT's convention it
   reaches 0.358 native and 0.223 RGB, on par with the from-scratch ResNet-50
   (0.359 / 0.257).
   - **Old runs kept as a record:** locally in
     `evaluation/rerun/results/superseded/vitl_scratch_cnn_recipe/`, and on Hopper in
     `~/infrabench_rerun_results_superseded/`.
   - **For the methods:** state the recipe rule (each family's published convention)
     The first run's CNN recipe can go in a footnote or the supplement if wanted.
2. **AlphaEarth's LP is not fully converged** under the shared recipe. Its 64-D
   inputs are small-valued, and a plain logistic regression reaches 0.29 against
   0.23. Keep the shared recipe and mention this as a sensitivity check.
3. **One AlphaEarth tile has no embedding** (`osm_way_1036487691`, a European,
   likely offshore wind farm). It gets a zero vector so all models share the same
   test tiles.
4. **Hemisphere runs use a single seed.** The main and fraction results use 3.
5. **Cheap analyses not yet done.** Neither needs a GPU, since the per-tile
   predictions are saved.
   - (a) Satlas pretraining overlap (R2#3 follow-up): compare Satlas S2 accuracy on
     test tiles inside Satlas training tiles with accuracy elsewhere, against the
     other models. Use `evaluation/analysis/satlas_colocation/results/per_asset.csv`.
   - (b) Re-score every model on the screened labels: 715 labels differ from OSM;
     the `screened_label` column is in `data/label_review/label_status_v1.csv`.
6. **Git state:** commits up to `111741f` are pushed; everything after that is
   local. Check `git status -sb` and ask the user before pushing.
7. **Prose edits come next.** The reviewer comments file is not in the repo; ask the
   user for it. The user wants every comment edited in one pass. The R2#3 (Satlas
   overlap) response has already been written and approved.

## 5. Standing constraints

- Don't push without asking.
- The dataset stays ODbL.
- Maine gold labels and anything Google-informed stay private, in `private/`.
- Esri imagery is for human reviewers only, never for agents or models.
- Leave stopping Hopper jobs or processes to the user.
