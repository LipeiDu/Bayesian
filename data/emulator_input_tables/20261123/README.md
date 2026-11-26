# Corrected soft–hard inference tables: 20261123

This is the **centralized corrected input snapshot** for all 40 original
soft–hard design points. It matches the text-table layout used by
`jetscape-docker/STAT-outputs/20260401/tables` and the versioned
[20260401 snapshot](../20260401/README.md). Use this single `tables/`
directory for the corrected ensemble; wave folders are provenance records,
not separate inference inputs.

```text
20261123/
  tables/
    Data/          # 40 experimental tables
    Design/        # Design__exponential.dat: 40 rows × 3 coordinates
    Prediction/    # 40 values + 40 statistical-error tables
  design-index.csv
  manifest.json
  reader-validation.json
  assembly-validation.json
  SHA256SUMS
```

## Compatibility and scope

- Design columns are **AlphaS, nucleon_width, normalization**, in the same
  order, bounds and values as the original reduced study. The Design file
  is byte-identical to the reviewed original, after matching every row to
  the corrected campaign's joint design table.
- Prediction columns and design rows use original IDs **0–39**. Native
  rerun exports used bundle IDs 1–40 because bundle row 0 was the MAP
  holdout. `design-index.csv` makes this conversion explicit. The MAP
  holdout and 23 wider-prior extension designs are not training rows here.
- All 40 designs have 96 accepted hydro backgrounds and 552,000 hard events:
  **3,840 backgrounds / 22.08 million events**. Recovered task outputs are
  included once.
- The corrected simulations cover **0–10% centrality**. This snapshot has
  **121 tables** (40 Data, 1 Design, 80 Prediction), compared with 271 in
  the older snapshot, which also contains peripheral measurements. There
  is no substitution of old peripheral predictions. The original reduced
  hard-likelihood selection still reads **17 measurements / 206 bins**.
- The numerical experimental arrays for all 40 included observables match
  their old counterparts. Every prediction and statistical-error token is
  copied unchanged from a verified native JETSCAPE-analysis export.

## What was consolidated

The production exports came from the pinned JETSCAPE-analysis steering
pipeline (`9992fc338e92fb0c7074de1fd9e20473772fbb95`), via workflow
`2374a6390f90a58be9bb3e9f043ffbc00d8770a3` and STAT-XSEDE
`8011f074571300fc76ceafb5ff1bb71e50dbbd37`.

`assemble.py` joins the six already-exported prediction groups, restores
original IDs and supplies the joint three-coordinate Design table. The
native exporter otherwise writes six hard-sector coordinates, which do
not represent the joint scan of coupling, nucleon width and normalization.
**No spectrum calculation, reweighting, error rescaling, smoothing, row
exclusion or Bayesian inference is performed by this assembly.**

`manifest.json` records the native table paths relative to the private
`jetscape-coefficient-rerun` source project and their SHA256 hashes. That
project retains the run/task/verification history. Its wave folders are
not additional Git repositories and are not dependencies for reading this
self-contained snapshot.

The accepted simulations also use translated Grad fixed-medium settings.
Original designs 0–7 used ±15 fm transverse maxima; 8–39 used ±20 fm,
all at 0.2 fm spacing. The snapshot records this history; it is not a
new uniform-grid simulation campaign or an isolated coefficient-only test.

## Using these inputs

Existing historical YAML recipes remain unchanged. In a **new copied
configuration**, use:

```yaml
observable_table_dir: data/emulator_input_tables/20261123/tables
output_dir: output/reduced_soft_hard_corrected_20261123
```

Keep the parameter order `[AlphaS, nucleon_width, normalization]`, and set
`design_points_to_exclude: []` in the selected analysis; the historical
exclusions `[0, 2, 3]` should not carry over. In its exponential
`fixed_model_parameters`, keep Q0 = 1.65262 and Tau0 = 0.325466, and use
physical coefficients:

```yaml
C1: 0.010992742463249567
C2: 0.26936713924688244
C3: 39.3824387524629
```

Do not exponentiate these physical values again. Use fresh preprocessing,
emulator and posterior outputs; do not reuse caches trained on 20260401.
This change has not switched any active study recipe or started training.

The real `bayesian.data_IO.initialize_observables_dict_from_tables` reader
passed with all 40 IDs, a 40×3 design, and the existing 17-measurement/
206-bin observable selection. [Validation record](reader-validation.json).

## Integrity and reproduction

From this directory:

```bash
shasum -a 256 -c SHA256SUMS
```

To rebuild into a new destination, supply the retained private campaign
records and the original table directory:

```bash
python assemble.py \
  --campaign-root /path/to/jetscape-coefficient-rerun \
  --legacy-tables /path/to/STAT-outputs/20260401/tables \
  --output /path/to/new-snapshot
```

The builder refuses an existing destination and checks the complete source
ensemble before writing tables. Checksums for this published snapshot also
cover this README and the reader-validation record. No particle/hydro/ROOT
files are included; the native per-design PDFs remain in their recorded
analysis workspaces.
