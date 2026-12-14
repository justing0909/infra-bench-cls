# Imagery dates (R2#18)

Recovered by `recover_scene_dates.py`: for each of the 18,738 tiles
(cable landing stations excluded), the curation search was re-run on the
Planetary Computer and the candidate whose B04 pixels exactly match the
stored tile was kept. All 18,738 Sentinel-2 scenes were
pixel-verified; 18,159 were the search's first candidate and
579 a later one (reprocessed duplicates of the same
acquisition, or a re-ranked candidate).

Sentinel-2 is L2A from the Planetary Computer. The curation search took the
least cloudy scene, newest first among ties, so most tiles are cloud-free
and recent.

## Sentinel-2 acquisition window and cloud cover

| region | tiles | earliest | 5th pct | median | 95th pct | latest | cloud = 0% | cloud median % | cloud max % | baseline >= 4 |
|---|---|---|---|---|---|---|---|---|---|---|
| africa | 2842 | 2021-01-09 | 2022-05-31 | 2024-03-17 | 2024-12-06 | 2024-12-31 | 47.3% | 0.00 | 12.2 | 98.3% |
| asia | 2765 | 2021-01-08 | 2022-01-31 | 2023-09-15 | 2024-10-29 | 2024-12-31 | 18.2% | 0.00 | 13.9 | 96.1% |
| australia-oceania | 3014 | 2021-01-24 | 2021-12-31 | 2023-09-16 | 2024-12-24 | 2024-12-31 | 23.6% | 0.00 | 11.7 | 98.6% |
| central-america | 2565 | 2021-01-01 | 2021-01-05 | 2023-01-18 | 2024-03-30 | 2024-11-29 | 0.6% | 0.14 | 17.5 | 78.2% |
| europe | 1726 | 2021-04-04 | 2022-03-25 | 2023-09-04 | 2024-10-01 | 2024-12-30 | 8.7% | 0.00 | 0.6 | 99.0% |
| north-america | 2822 | 2021-01-05 | 2022-03-29 | 2023-10-11 | 2024-10-21 | 2024-12-30 | 15.1% | 0.00 | 2.5 | 99.5% |
| south-america | 3004 | 2021-01-05 | 2022-02-16 | 2023-08-04 | 2024-09-04 | 2024-12-30 | 7.9% | 0.00 | 23.4 | 95.9% |
| all | 18738 | 2021-01-01 | 2021-12-30 | 2023-09-07 | 2024-12-03 | 2024-12-31 | 18.1% | 0.00 | 23.4 | 95.1% |

## Sentinel-2 scenes by year

| region | 2021 | 2022 | 2023 | 2024 | all |
|---|---|---|---|---|---|
| africa | 58 | 309 | 957 | 1518 | 2842 |
| asia | 131 | 614 | 1263 | 757 | 2765 |
| australia-oceania | 153 | 341 | 1257 | 1263 | 3014 |
| central-america | 514 | 732 | 853 | 466 | 2565 |
| europe | 25 | 533 | 659 | 509 | 1726 |
| north-america | 50 | 650 | 1347 | 775 | 2822 |
| south-america | 123 | 550 | 1704 | 627 | 3004 |
| all | 1054 | 3729 | 8040 | 5915 | 18738 |

## Sentinel-1 timing relative to Sentinel-2

Sentinel-1 RTC was taken as the newest scene, not matched to the
Sentinel-2 date. Checked on a 1-in-30 sample: 609 tiles,
544 matched to a scene (65 could not be pixel-verified
among the newest 12 candidates and are left out).

| region | sampled tiles | S1 after S2 | median abs. gap (days) | within 30 days | within 1 year | max abs. gap (days) |
|---|---|---|---|---|---|---|
| africa | 92 | 90.2% | 234 | 10.9% | 55.4% | 1377 |
| asia | 72 | 84.7% | 429 | 4.2% | 36.1% | 1405 |
| australia-oceania | 99 | 81.8% | 472 | 16.2% | 32.3% | 1276 |
| central-america | 84 | 100.0% | 696 | 0.0% | 16.7% | 1458 |
| europe | 42 | 100.0% | 504 | 0.0% | 23.8% | 1261 |
| north-america | 71 | 98.6% | 472 | 0.0% | 22.5% | 1454 |
| south-america | 84 | 86.9% | 487 | 4.8% | 26.2% | 1277 |
| all | 544 | 90.8% | 480 | 6.1% | 31.4% | 1458 |
