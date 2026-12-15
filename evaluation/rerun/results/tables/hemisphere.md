Train on the Western hemisphere (North, Central, South America), early-stop on its validation split; test on its test split (1,188 tiles) and on all of the East (Europe, Africa, Asia, Oceania; 10,347 tiles). Native track, full labels, seed 314. '9 classes' leaves out wind farms and ports, which have too few Western training tiles to score reliably.

| model | mode | West test F1 | East F1 | East − West | East F1 (9 classes) | West test acc | East acc |
|---|---|---|---|---|---|---|---|
| Satlas S2 | FT | 0.605 | 0.448 | -0.157 | 0.492 | 0.662 | 0.568 |
| Satlas S1 | FT | 0.317 | 0.249 | -0.069 | 0.304 | 0.458 | 0.419 |
| Prithvi-EO-2.0 | FT | 0.458 | 0.387 | -0.072 | 0.450 | 0.594 | 0.543 |
| CROMA | FT | 0.531 | 0.342 | -0.189 | 0.381 | 0.557 | 0.441 |
| OlmoEarth | FT | 0.540 | 0.353 | -0.187 | 0.417 | 0.589 | 0.439 |
| DINOv3 | FT | 0.579 | 0.452 | -0.127 | 0.502 | 0.614 | 0.565 |
| AlphaEarth | LP | 0.265 | 0.162 | -0.102 | 0.198 | 0.336 | 0.240 |
| ViT-L (random init) | FT | 0.146 | 0.110 | -0.036 | 0.135 | 0.242 | 0.219 |
| ResNet-50 (random init) | FT | 0.420 | 0.255 | -0.165 | 0.285 | 0.392 | 0.296 |
