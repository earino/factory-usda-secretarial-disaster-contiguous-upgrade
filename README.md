---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-c8653ad597fc31da**

[Dataset website](https://earino.github.io/factory-usda-secretarial-disaster-contiguous-upgrade/versions/v-c8653ad597fc31da/) · [GitHub release](https://github.com/earino/factory-usda-secretarial-disaster-contiguous-upgrade/releases/tag/v-c8653ad597fc31da) · [Hugging Face](https://huggingface.co/datasets/earino/factory-usda-secretarial-disaster-contiguous-upgrade/tree/v-c8653ad597fc31da) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: 33119b21cac675ef91add90ab1142b77502a705b0b9798569405da96fe38868d
<!-- /dataset-factory:links -->

# Contiguous-to-primary escalation in USDA Secretarial disaster designations

Will a county first named as a contiguous county in a Secretarial disaster designation be approved as a primary county later in the same crop year?

Derived from U.S. Department of Agriculture, Farm Service Agency (FSA). This is not its official product.

Prediction time: The Approval date of the county's earliest designation row for the crop year (the first-touch contiguous designation), evaluated at the close of that date. Only rows with Approval date on or before that date are used for features.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.5473300823536553,
    "brier": 0.26730290699588566
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.22758698194775018
  },
  "calendar_identity": {
    "auc": 0.5,
    "brier": 0.22758698194775018
  }
}
```

## Limitations

- Only current-vintage annual workbooks are published; the as-of state at a historical decision date is reconstructed from Approval date, so later corrections or amendments to hazard flags or county lists cannot be undone.
- Field documentation is the workbook header row plus the page's one-line designation-code note; there is no formal codebook defining the 26 hazard columns or the Description field.
- The label is an administrative action by the Secretary of Agriculture following a governor's request and loss assessment, not a pure biophysical outcome.
- County-crop-year rows repeat counties across years; chronological splits plus embargo years reduce but do not eliminate serial and spatial dependence, so evaluation should report county-clustered uncertainty.
- Designation breadth varies sharply across years (CY2015 has 1,295 primary and 680 contiguous counties; CY2024 has 1,127 and 727), so base rates and feature distributions shift across splits.
- No dataset-specific licence text is posted; reuse rests on USDA's site-wide public-domain statement and 17 U.S.C. 105 rather than on a separate licence grant.
- FIPS codes change over time (for example Connecticut's 2022 switch from counties to planning regions) and territory county-equivalents appear in some years, so cross-year FIPS harmonization is required.
- Fast-track drought designations dominate some crop years and share nearly identical hazard flags, which limits variation in the hazard features.
- Some later primary rows may be amendments or extensions of the same Designation Number rather than a wholly separate disaster; this should be checked during construction and documented in the release.
- Current-vintage annual workbooks only; the as-of state at each historical decision date is reconstructed from Approval date, and later revisions cannot be undone.
- No formal codebook defines the 26 hazard columns or Description; header phrases are mapped from the task evidence and checked per workbook at build time.
- The label is an administrative Secretarial action, not a pure biophysical outcome.
- County-crop-year rows repeat counties across years; chronological splits plus embargo years reduce but do not eliminate serial and spatial dependence.
- Designation breadth varies across crop years, so base rates and feature distributions shift across splits.
- No dataset-specific licence text is posted; reuse rests on USDA public-domain statements and U.S. Government work status.
- FIPS codes change over time, including Connecticut planning regions; FIPS values are kept as strings, zero-padded to five characters when shorter.
- Same-day first-touch ties with any Designation Code 1 row are excluded; same-day Designation Code 2 ties select the lowest Designation Number deterministically.
- The state cumulative features are censored: later primary approvals that define a population county's label are excluded from the same-state counts, so state_primary_counties_to_date counts only counties that were primary from their first designation and understates total primary breadth.
- The prior-crop-year persistence baseline is not shipped because its outcome window may not be closed by a current first-touch date and it is not a model feature.
- Embargo crop years 2019 and 2021 are excluded; crop years 2023-2025 are reserved and not used.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
