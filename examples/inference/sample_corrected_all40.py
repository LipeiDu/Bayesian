"""Sample the corrected all-40 hard-only or sequential target from a completed build."""

import argparse
import shutil
from pathlib import Path

import yaml

from bayesian.steer_analysis import SteerAnalysis


def main():
    repo = Path(__file__).resolve().parents[2]
    recipe = repo / "config/reduced_soft_hard_corrected_all40.yaml"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=repo / "output/reduced_soft_hard_corrected_all40")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--target", choices=("hard", "sequential"), required=True)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--smoke-test", action="store_true", help="Use a short emcee integration check.")
    args = parser.parse_args()
    if not recipe.is_file():
        parser.error("This archived sensitivity run needs the local corrected-all40 recipe. "
                     "Use jetscape-bayesian-workflows for the paper analysis.")

    config = yaml.safe_load(recipe.read_text())
    params = config["analyses"]["reduced_soft_hard"]["parameters"]
    archive = "reduced_soft_hard_exponential"
    source = args.build_dir.resolve() / archive
    output = args.output_dir.resolve()
    required = [config["observables_filename"]]
    required += [f"emulation_group_{group}.pkl" for group in params["emulators"]]
    for name in required:
        if not (source / name).is_file():
            parser.error(f"Missing build artifact: {source / name}")
    if output.exists():
        parser.error(f"Choose a fresh output directory: {output}")

    settings = params["mcmc"]
    settings["random_seed"] = args.seed
    prior = settings["sequential_inference"]
    prior["enabled"] = args.target == "sequential"
    density = (recipe.parent / prior["soft_density_model_file"]).resolve()
    if prior["enabled"] and not density.is_file():
        parser.error(f"Missing soft prior for the sequential target: {density}")
    prior["soft_density_model_file"] = str(density)
    if args.smoke_test:
        settings.update(mcmc_package="emcee", n_walkers=12, n_burn_steps=20, n_sampling_steps=20)
    for name in ("observable_table_dir", "observable_config_dir"):
        config[name] = str((repo / config[name]).resolve())
    config.update(output_dir=str(output), initialize_observables=False, fit_emulators=False, run_mcmc=True)

    output.mkdir(parents=True)
    receiver = output / archive
    receiver.mkdir()
    for name in required:
        shutil.copy2(source / name, receiver / name)
    resolved_config = output / "sample.yaml"
    resolved_config.write_text(yaml.safe_dump(config, sort_keys=False))
    SteerAnalysis(config_file=str(resolved_config)).run_analysis()


if __name__ == "__main__":
    main()
