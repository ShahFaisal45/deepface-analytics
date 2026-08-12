# DeepFace Analytics — Submission Checklist

Use this list immediately before creating the final submission ZIP.

## Automated validation

- [x] Full pytest suite passes: 33 tests.
- [x] `compileall` passes for `src`, `scripts`, `app`, and `tests`.
- [x] Package imports pass.
- [x] Script imports pass.
- [x] Streamlit module imports in bare mode.
- [x] `pip check` reports no broken requirements.
- [x] Real CLI smoke test completed with all five checkpoints.
- [x] Referenced report figures exist.
- [x] Internal Markdown links have been checked.

## Reports and presentation

- [x] `reports/final_report.md` completed.
- [x] `reports/executive_summary.md` completed.
- [x] `reports/final_model_summary.md` completed.
- [x] `docs/system_architecture.md` completed.
- [x] `docs/presentation_outline.md` completed.
- [x] `docs/demo_script.md` completed.
- [ ] Add student, professor, university, module, and submission-date details.
- [ ] Export the final report to PDF if required by the university.
- [ ] Build the actual slide deck from the presentation outline.
- [ ] Proofread the PDF/slide rendering for clipped tables and figures.

## Application evidence

- [x] Streamlit logic and import validated.
- [x] CLI tested on an existing repository image.
- [x] CLI annotated output and JSON saved.
- [ ] Capture final Streamlit upload screenshot.
- [ ] Capture final multi-face result screenshot.
- [ ] Capture model-metrics/ethics screenshot.
- [ ] Test camera capture on the presentation computer.
- [ ] Rehearse the 3–5 minute demo.

## Environment and dependencies

- [x] `requirements.txt` present.
- [x] `.venv/` excluded by `.gitignore`.
- [x] Raw and extracted datasets excluded by `.gitignore`.
- [x] Processed datasets excluded by `.gitignore`.
- [x] Generated checkpoints excluded by `.gitignore`.
- [x] Python caches, pytest cache, and coverage artifacts excluded.
- [ ] Test installation in a clean virtual environment if time permits.
- [ ] Record the exact Python version used for the submission.

## Datasets and models

- [x] FER2013 acknowledged.
- [x] UTKFace acknowledged.
- [x] Face Mask Dataset documented from the supplied archive.
- [x] CelebA and its subset limitation acknowledged.
- [x] Selected checkpoint paths documented.
- [x] Model files available locally.
- [ ] Confirm whether checkpoints must be submitted separately.
- [ ] If checkpoints are separate, include a checksum/inventory and delivery
      instructions.
- [ ] Confirm the university's rules for redistributing dataset files.

## Repository size and files not to commit

Do not commit:

- `.venv/`
- `data/raw/`
- `data/interim/`
- `data/processed/`
- extracted FER2013, UTKFace, mask, or CelebA files
- downloaded dataset ZIP archives unless redistribution is explicitly allowed
- `models/checkpoints/` unless the submission requires model weights
- `models/exported/*.pt` and `models/exported/*.onnx`
- `.pytest_cache/`, `.mypy_cache/`, `.ruff_cache/`
- `__pycache__/`, `*.pyc`, `.coverage`, `htmlcov/`
- `.env` and `.streamlit/secrets.toml`
- `mlruns/`, transient `outputs/`, or temporary inference images not intended
  as evidence

## Final packaging

- [ ] Run `git status` and inspect every staged file.
- [ ] Check repository size before packaging.
- [ ] Confirm no private image, credential, or local path is included.
- [ ] Decide whether `reports/inference/cli_smoke_*` evidence should remain.
- [ ] Include source, configs, tests, reports, figures, and documentation.
- [ ] Include `requirements.txt`, `pyproject.toml`, `LICENSE`, and README.
- [ ] Exclude caches, datasets, environment, and unnecessary checkpoints.
- [ ] Create the final ZIP.
- [ ] Extract the ZIP into a temporary folder and inspect its contents.
- [ ] Run at least `python -m compileall` from the extracted package.
- [ ] Upload the ZIP and required PDF/slides/checkpoints.
- [ ] Verify the uploaded files can be downloaded and opened.

## Suggested final commands

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m compileall -q src scripts app tests
.\.venv\Scripts\python.exe -m pip check
```

Launch:

```powershell
.\.venv\Scripts\streamlit.exe run app\main.py
```

