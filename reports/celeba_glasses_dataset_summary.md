# CelebA Eyeglasses Dataset Summary

## Discovered source

- Archive: `data\raw\CelebA.zip`
- Images: `data\raw\celeba\img_align_celeba\img_align_celeba` (202,599 files)
- Attributes: `data\raw\celeba\list_attr_celeba.csv` (202,599 rows)
- Official partitions: `data\raw\celeba\list_eval_partition.csv` (202,599 rows)
- Attribute used: `Eyeglasses` only; `-1 → No Glasses`, `1 → Glasses`.
- ZIP CRC and safe-path validation: passed.

## Integrity

- Valid unique samples: 202,468
- Invalid/unreadable: 131
- Missing images: 0
- Images without annotations: 0
- Unsupported files in image directory: 0
- Duplicate groups: 130
- Duplicate occurrences excluded: 131
- Cross-partition duplicate groups discovered: 37
- Remaining duplicate leakage after deterministic exclusion: 0

## Official split and class counts

| Split / class | Samples |
|---|---:|
| Test / Glasses | 1,288 |
| Test / No Glasses | 18,654 |
| Train / Glasses | 10,520 |
| Train / No Glasses | 152,167 |
| Validation / Glasses | 1,383 |
| Validation / No Glasses | 18,456 |

The complete official validation and test partitions are preserved unchanged.

## Training subset and imbalance

Full training imbalance ratio: 14.465:1.
Full training on this two-core CPU was estimated to require several hours per
experiment. The persisted seed-42 experiment
therefore uses 10,000 training images:
{'no_glasses': 5000, 'glasses': 5000}. It selects up to
5,000 positive images and an equal reproducible
negative sample. This is explicitly a subset experiment and does not claim
full-data training. Its balanced labels avoid introducing artificial
class-weighting; validation and test retain their natural prevalence.

Augmentation is restricted to training and is deliberately mild: horizontal
flip, small affine rotation/translation/zoom, brightness, and contrast. Random
erasing is not used because it could obscure the eye region.

Low-contrast examples are shown as model-independent difficult cases; no test
prediction was used to define them.
