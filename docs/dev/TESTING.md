# Testing policy

## Tiers

| Tier | Marker | Runs | Budget |
|---|---|---|---|
| Unit | none | every push, and locally with `pytest` | whole suite under ~10 min |
| Reference | `@pytest.mark.reference` | MRs to master, nightly schedule, manual (`pytest -m reference`) | up to 3 h on a shared runner |
| GPU | `@pytest.mark.gpu` | on a machine with CUDA (`pytest -m gpu`) | — |

Cases too heavy for a shared runner go to lxplus/HTCondor; their comparison script still lives here.

## Reference tests

A reference test names its source of truth: a measurement, an independent code (GetDP, FiQuS,
COMSOL, Rat), an analytical solution, or a result of the old code that was itself validated.

Each compared quantity has its own `rtol`/`atol`, with a comment saying where the number comes from:
discretisation error, solver tolerance, measurement uncertainty. Use
`tests/reference/conftest.py::assert_close`.

Tolerances must pass on the Mac (ARM64) and on CI (x86_64). Results differ in the last digits between
platforms (FMA, BLAS, reduction order). A tolerance tighter than that is testing the platform, not the
physics. A tolerance loose enough to hide a real regression is worse. When unsure, measure the spread
on both platforms and set the tolerance a factor of a few above it.

Reference data lives on EOS (`ci/fetch_reference_data.sh`), never in git. Each case stores the
provenance of its reference result next to it: code, version, parameters, date.

## When porting a module

1. Write the reference test against the OLD code's validated result first.
2. Port. The test must pass.
3. Record the runtime of old and new on the same case in `PERFORMANCE.md`.
