# DeepFace Analytics Documentation — Export Notes

## Recommended export

Export `reports/deepface_analytics_complete_documentation.md` to PDF after
completing the manual placeholders. A Pandoc workflow is recommended:

```powershell
pandoc reports/deepface_analytics_complete_documentation.md `
  --from gfm --toc --number-sections `
  -V geometry:margin=25mm `
  -V fontsize=11pt `
  -o reports/deepface_analytics_complete_documentation.pdf
```

Pandoc does not render Mermaid without an additional filter. For the final
PDF, either install a Mermaid-compatible Pandoc filter or export the Mermaid
system diagram to a local PNG/SVG and replace the fenced diagram with a
relative image link. Do not use a remote image dependency.

## Pre-export manual work

1. Replace student, ID, supervisor, and university placeholders.
2. Complete Reference 12 with the canonical face-mask dataset author, URL,
   licence, and access date.
3. Add dataset access dates where university citation rules require them.
4. Capture the two Streamlit screenshots listed as Figures 25 and 26.
5. Confirm whether the university requires a declaration, AI-use statement,
   acknowledgements, or formal word count.
6. Check every dataset licence before distributing images or archives.
7. Decide whether checkpoints are submitted separately because of size.

## Formatting recommendations

- A4 paper, 25 mm margins, 11 pt body font, 1.15–1.3 line spacing.
- Keep tables with their captions and avoid splitting short tables over pages.
- Use numbered section headings and preserve figure/table numbering.
- Add page numbers, document title in the header, and student ID in the footer.
- Keep code/commands in a monospaced font at 8–9 pt.
- Generate a PDF table of contents after pagination.
- Add a list of figures and list of tables if required by the faculty.

## Evidence rules

- Do not edit checkpoint, split, metric JSON, or experiment artifacts for
  presentation.
- Machine-readable JSON is the source of truth when rounded prose differs.
- Do not compare task scores as a single leaderboard because datasets and
  metrics differ.
- Keep the CelebA result labelled as balanced-subset training with full
  natural-prevalence validation/test evaluation.
- Keep the UTKFace gender output described as a binary source label.
- Keep Grad-CAM described as qualitative localization, not causal proof.

## Final PDF inspection

- Verify all images are sharp and captions remain adjacent.
- Search for `placeholder`, `to verify`, and bracketed manual notes.
- Confirm equations render, especially R², Smooth L1, and Grad-CAM.
- Confirm relative figure links were resolved from the `reports/` directory.
- Check that no raw data, personal paths, credentials, or private images appear.
- Open the PDF on a second device before creating the submission ZIP.

