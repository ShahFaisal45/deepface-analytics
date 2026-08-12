# Dataset preparation

Place aligned face images under `data/processed/images/` and create
`data/processed/faces.csv`.

Required columns:

```text
image_path,split,emotion,age,gender,mask,eyeglasses
```

Example:

```text
utkface/25_0_example.jpg,train,,25,0,,
fer2013/happy_001.jpg,train,happy,,,,
celeba/000001.jpg,val,, ,1,,0
mask/masked_001.jpg,test,,,,1,
```

Rules:

- `split` is `train`, `val`, or `test`.
- Emotion is angry, disgust, fear, happy, sad, surprise, or neutral.
- Age is an integer or decimal from 0 to 100 for the default model.
- Gender follows the source dataset encoding: 0=female and 1=male.
- Mask and eyeglasses are binary: 0=absent and 1=present.
- Leave labels empty when the source dataset does not provide them.
- Split by person identity before augmentation whenever identity is known.
- Never place augmented versions of one image in different splits.

## FER2013

Place the official archive at `data/raw/fer2013.zip`, then run:

```text
python scripts/prepare_fer2013.py --config configs/fer2013.yaml
```

The preparation script supports the original `emotion,pixels,Usage` CSV and the
common `train/` and `test/` image-folder layout. It validates the archive and
samples, prevents exact-duplicate leakage, builds the prepared PyTorch inputs,
and writes EDA artifacts under `data/processed/fer2013/` and
`reports/figures/fer2013/`. It does not train a model.
