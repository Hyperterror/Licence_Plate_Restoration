# Project page

`site/index.html` is a single self-contained page: inline CSS and JavaScript, no frameworks, no
CDNs, no web fonts. Open it by double-clicking; it works fully offline, and with JavaScript
disabled (the slider, pipeline walkthrough and method tabs then show all their content statically).

## Contents

| Path | What it is |
|---|---|
| `index.html` | the page |
| `img/*.png`, `img/*.jpg` | every image on the page |
| `img/assets.json` | every value quoted in an image caption (plate ids, blur, noise, parameters, PSNR, OCR read, confidence, outcome, kernel similarity) and the counts quoted in the text, as computed by the asset script |

## Regenerate

From the repository root, with the degradation grid present
(`python -m license_plate_restoration.degradation --grid`) and Tesseract installed:

```bash
python -m experiments.make_site_assets      # rewrites site/img/ (deterministic; about a minute)
python -m experiments.check_site_numbers    # checks every number on the page
```

`make_site_assets` uses only our own modules on test-split plates, at the frozen accuracy-best
parameters, and copies the final figures listed in `docs/RESULTS_SUMMARY.md`. Two runs produce
byte-identical files. For the stored grid images it re-runs the OCR and records whether the read,
outcome and PSNR match the frozen benchmark record (`matches_frozen` in `assets.json`). It reads
the CCPD photo of captured plate 5 from `../CCPD2019_data/ccpd_blur/`; without it, that one example
is skipped.

`check_site_numbers` checks two things:
- every row of the result tables on the page has the same numbers as a table row of
  `docs/RESULTS_SUMMARY.md`;
- every other number in the text occurs in that file, in `assets.json`, or in a short list of
  non-result numbers (section labels, the course code, dates).

The page text itself is written by hand. If a frozen number ever changes, update
`RESULTS_SUMMARY.md` first, then the page, then rerun the check.
