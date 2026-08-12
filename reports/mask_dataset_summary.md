# Face Mask Dataset Summary

## Source and structure

- Archive: `data\raw\Face Mask Detection Dataset.zip`
- Archive integrity: CRC validation passed; all paths passed traversal checks.
- Discovered structure: `data/with_mask/` and `data/without_mask/`.
- Official splits: none. A reproducible stratified 70/15/15 split was created with seed 42.
- Semantic mapping: `without_mask → 0`, `with_mask → 1`.
- Ambiguous classes/directories: none.

## Validation

- Files inspected: 7,553
- Valid decodable images before deduplication: 7,553
- Valid unique samples: 7,246
- Invalid/excluded samples: 0
- Exact duplicate groups: 269
- Duplicate occurrences excluded: 307
- Duplicate leakage across splits: 0
- Invalid reasons: none

## Classes

| Class | Unique samples |
|---|---:|
| With Mask | 3,528 |
| Without Mask | 3,718 |

## Splits

| Split | Samples |
|---|---:|
| Test | 1,087 |
| Train | 5,072 |
| Validation | 1,087 |

The split assignment is persisted in `data/processed/mask/samples.csv`. Training
augmentation is never applied to validation or test samples. Exact duplicates
are removed before splitting, which prevents duplicate leakage by construction.
