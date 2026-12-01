# Backend and study ownership

The reusable implementation lives under `src/bayesian`. The native YAML examples and regression tests use generated fixtures. The companion owns the study configurations, input bundle contract and figure workflows. The old top-level study diagnostic modules remain as compatibility imports. Use `bayesian.diagnostics` for numerical helpers and the study companion for portable paper commands.

A companion pins the exact backend source revision it tested. Selecting the source checkout on `PYTHONPATH` makes that revision the one used by the driver and its sampler.
