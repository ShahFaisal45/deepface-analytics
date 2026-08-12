# FER2013 Dataset Summary

## Source

- Archive entries: 1
- Discovered format: `csv`
- Source: `data\raw\fer2013\fer2013.csv`
- Valid samples after leakage prevention: 35,293
- Malformed or corrupted samples: 0
- Valid duplicate occurrences excluded to prevent leakage: 594
- Exact duplicate groups: 1,516
- Duplicate groups originally spanning splits: 557
- Duplicate hashes remaining across splits: 0

## Splits

- **train:** 28,709
- **validation:** 3,309
- **test:** 3,275

## Class distribution

| Emotion | Train | Validation | Test |
|---|---:|---:|---:|
| angry | 3,995 | 438 | 452 |
| disgust | 436 | 41 | 38 |
| fear | 4,097 | 449 | 480 |
| happy | 7,215 | 866 | 846 |
| sad | 4,830 | 626 | 575 |
| surprise | 3,171 | 301 | 288 |
| neutral | 4,965 | 588 | 596 |

## Pixel statistics

Normalized to the range 0-1:

- Minimum: 0.000000
- Maximum: 1.000000
- Mean: 0.506718
- Standard deviation: 0.255102
- Median: 0.525490

## Split policy

The official `Training`, `PublicTest`, and `PrivateTest` partitions are mapped
to train, validation, and test. Exact image duplicates spanning partitions are
retained only in the highest-priority original partition (train, then
validation, then test) to prevent leakage. Augmentation is enabled only for the
training DataLoader.
