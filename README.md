# JETSCAPE Bayesian inference of QCD transport properties

This repository contains analysis code to implement Bayesian inference of one of the key emergent quantities of quantum chromodynamics (QCD), the jet transverse diffusion coefficient $\hat{q}$.
JETSCAPE analyses include the [joint hadron and jet analysis](https://inspirehep.net/literature/2818238) and the [earlier inclusive hadron analysis](https://inspirehep.net/literature/1847995).
This codebase is a merge of a variety of Bayesian inference codebase, including the [JETSCAPE STAT](https://github.com/JETSCAPE/STAT) codebase, the [bayesian-inference](https://github.com/raymondEhlers/bayesian-Inference) codebase, etc...

The end-to-end workflow consists of:
- Simulating a physics model $f(\theta)$ at a collection of design points $\theta$ using the [JETSCAPE](https://github.com/JETSCAPE/JETSCAPE) framework – requiring $\mathcal{O}(10M)$ CPU-hours.
- Optionally using PCA to reduce the dimensionality of the feature space.
- Fitting Gaussian Processes to emulate the physics model at any $\theta$.
- Sampling the posterior $P(\theta|D)$ using MCMC, with a Gaussian likelihood constructed by comparing the emulated physics model $f(\theta)$ to published experimental measurements $D$ from the Large Hadron Collider (LHC) and the Relativistic Heavy Ion Collider (RHIC).

This results in a constraint on the transverse diffusion coefficient $\hat{q}$ describing a jet with energy $E$ propagating through deconfined QCD matter with temperature $T$.
![image](https://github.com/jdmulligan/bayesian-inference/assets/16219745/faac0d39-39ad-4acf-a898-91ec51d57a31)

## Running the data pipeline

The data pipeline consists of the following optional steps:
1. Read in the design points, predictions, experimental data, and uncertainties
2. Perform PCA and fit GP emulators
3. Run MCMC
4. Plot results and validation

The driver in `src/bayesian/steer_analysis.py` takes an analysis YAML file.
The quickstart below prepares and runs the bundled
[sequential KDE example](config/examples/sequential_kde.yaml).

The config files will specify which steps to run along with input/output paths for each step, where applicable.

### Quickstart with synthetic inputs

Use Python 3.10 and the [tested example requirements](examples/inference/requirements.txt).
From the checkout root, create a virtual environment and run the sequential
KDE example through the native driver:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r examples/inference/requirements.txt
export PYTHONPATH="$PWD:$PWD/src"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 SLURM_CPUS_PER_TASK=1
run=output/examples/sequential_kde
python -m examples.inference.prepare --config config/examples/sequential_kde.yaml --output-dir "$run"
python -m bayesian.steer_analysis -c "$run/resolved.yaml"
python -m examples.inference.verify --output-dir "$run"
```

The preparer generates the observations, analytic emulator, and soft-prior
fixture. For an analysis with supplied data, use
`python -m bayesian.steer_analysis -c /path/to/analysis.yaml`.

The `jetscape-bayesian-workflows` study companion owns the corrected soft–hard
paper recipe, input verification, and figure generation. See the
[ownership guide](docs/development/ownership.md) for the archived study inputs
and recipes retained on the development branch.

## Inference examples and tests

The [inference guide](docs/inference_guide.md) starts with a plain Gaussian fit,
then demonstrates model discrepancy, sequential soft-to-hard updates and
two-dataset multistep inference. Native YAML examples run through the real
driver and include numerical verification and figures. See the guide for setup,
method assumptions, outputs, and fast/full test commands.
