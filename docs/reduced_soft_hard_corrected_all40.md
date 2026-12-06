# Corrected all-40 Matérn sensitivity run

This development-branch recipe reproduces the per-bin Matérn sensitivity
analysis. The corrected manuscript baseline uses the explicit historical
RBF, constant, and predictive white-noise recipe in
`jetscape-bayesian-workflows`.

The [all-40 configuration](../config/reduced_soft_hard_corrected_all40.yaml) builds from the [November 23 corrected table snapshot](../data/emulator_input_tables/20261123/README.md). It uses all 40 original design IDs and the raw native predictions and their Monte Carlo errors. The fit covers 17 measurements and 206 bins.

Run from the repository root in a backend Python environment. The reference fit used Python 3.10, NumPy 1.26.4, SciPy 1.15.3 and scikit-learn 1.7.2. The reference sampler used pocoMC 1.2.6. Use one BLAS thread for numerical comparisons.

```bash
export PYTHONPATH="$PWD/src"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m bayesian.steer_analysis -c config/reduced_soft_hard_corrected_all40.yaml
```

The build initializes the native tables and fits each bin independently using Matérn ν=1.5 plus a fitted white term. The diagonal training variance is the squared native Monte Carlo standard error plus the configured `alpha`. The latent prediction removes the fitted white contribution from the predictive variance. It retains the effect of this noise on the training fit. The no-PCA likelihood adds the experimental variance to the latent GP variance.

The opt-in `GPR.independent_bins` configuration requires `n_pc: null`. `use_mc_variance` and `predict_latent` select the two variance conventions. `random_seed` is the optimizer seed for the first observable in each group's sorted order. Subsequent observables increment it by one, and bins of the same observable share that observable's seed. Cache reads verify the per-bin recipe. Use a fresh output directory when changing tables or fitting settings.

An independent rebuild reproduced all 140 input datasets and 206 fitted kernels from the study reference. Predictive means and latent standard deviations agreed exactly at 19 shared parameter points, and hard log likelihoods agreed within 3.7 × 10⁻¹². The sequential KDE log density agreed exactly at those points.

After building, sample the two targets with the same GP cache and separate output directories. The sequential target uses the tracked projected soft KDE. The two seeds used in the study are 314159 and 271828.

```bash
for seed in 314159 271828; do
    for target in hard sequential; do
        python examples/inference/sample_corrected_all40.py \
            --target "$target" --seed "$seed" \
            --output-dir "output/all40-${target}-${seed}"
    done
done
```

Add `--smoke-test` to check the sampling path with emcee in a separate output directory. The saved `sample.yaml` records the effective sampler settings and the KDE path. The hard-only target uses the configured uniform box. The two targeted V03 follow-up simulations are held-out validation points.
