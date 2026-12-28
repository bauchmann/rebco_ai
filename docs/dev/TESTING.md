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

## The unit job's time (2026-11-30)

The unit job hit GitLab's one-hour limit on 2026-11-30 (pipeline 16562402) without a failing test: 980 tests,
871 s on one thread of an M3 and three to four times that on a shared runner with `NUMBA_NUM_THREADS=1`. The
suite had grown from about 750 tests in a day. Since then the job runs as two halves side by side (every other
test file each), with a limit of 90 minutes, and prints its 25 slowest tests.

**The nightly reference run failed for three nights unread (2026-12-11 to 13, pipelines 16719640, 16726529,
16733534).** A release was tagged on its push pipeline, which runs the unit tests only; the reference tests run
on the schedule and nothing looked at their result. 0.114.2 broke the SCSC coupling test (KNOWN_ISSUES 0.116.1)
and four tags went out on top of it. Before a tag: list the scheduled pipelines
(`/pipelines?source=schedule`) and read the last one's test report; a red nightly is fixed or explained first.
A change to a module that a reference test covers runs that test locally before the push.

**A push cancels the nightly run if it is under way (2026-12-14, pipeline 16746880).** The schedule starts at
21:33 UTC and the reference job follows the unit job, 12 minutes in. A push at 21:45 UTC cancelled the first
nightly run after the fix of 0.116.1 before its reference job had started (pushing a commit cancels the
pipelines of the commit before it, the scheduled one included). Do not push between 21:30 and 23:30 UTC; if it
happened, say so, and the reference suite is read the night after (or the owner starts the schedule by hand).

**A stalled runner, not a failing test (2026-12-11, pipeline 16711773, commit 946c8b7).** One half of the unit
job ran 3301 s where the other took 1483 s, and `test_em3d_mixed::test_thin_copper_plate_as_a_volume_and_as_a_sheet`
was stopped by pytest-timeout after 600 s inside LAPACK's LU of a 790 x 790 matrix, a call of milliseconds. The
commit touched nothing that test uses, and it passes on the Mac and in the clean clone. A release still waits
for a green pipeline: this note's commit is what ran it again.

That is a stopgap. A unit test is meant to take seconds. On one thread these took the longest (s):
`test_em3d_volume::test_settings_of_the_compressed_time_integration` 57,
`test_em2d_bdf2::test_with_the_yoke_and_field_dependent_critical_current` 44,
`test_kernels_needles::test_preconditioner_pairs_beyond_the_needle_near_field` 37,
`test_em3d_field::test_endless_strip_with_a_uniform_current` 25,
`test_kernels_needles::test_far_field_that_knows_the_needle` 24,
`test_kernels_needles::test_stack_of_needle_tapes_by_row_ranges_and_compressed` 22,
`test_em3d_volume::test_time_domain_reaches_the_frequency_domain_state` 18; then 25 tests between 7 and 15 s.
The first six are a quarter of the suite. **Rule for new tests: a unit test above about 10 s on one thread is
shrunk or marked `reference`; say its time in the hand-over of a branch.**
- Done: `test_em3d_volume::test_settings_of_the_compressed_time_integration` is marked `reference` (57 s warm, 131
  to 145 s with a cold numba cache). It still lives in `tests/unit` and needs no reference data.
- Considered and not done: keeping numba's on-disk cache between pipelines. numba stamps a cached function with
  its source file's modification time, and a fresh checkout gives every file a new one, so the cache would never
  be hit unless the times were restored too.

## The documentation is tested

`tests/unit/test_docs_examples.py` runs `examples/quickstart_2d.py` and `quickstart_3d.py`, compares their losses
with the values `AGENTS.md` quotes (1e-3: the same on ARM and x86 to many more digits), requires `AGENTS.md` to
show the two files verbatim, imports every `from rebco_ai... import ...` written in `AGENTS.md`, `README.md`,
`llms.txt` and `docs/user/*.md`, and requires `AGENTS.md`, `README.md`, `llms.txt` and `docs/user/README.md` to
name the installed version. **A release therefore changes the version in those four files and in the install
line of `docs/user/USAGE.md` together with `pyproject.toml`**; an example that is edited is pasted into `AGENTS.md`
again. The same file checks that every page and heading named in the task map of `AGENTS.md` and in the index of
`docs/user/USAGE.md` exists.
