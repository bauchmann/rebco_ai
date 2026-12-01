# Working in this repository

**Using the package (a study, a number): read `AGENTS.md` and `docs/user/`, not this file.** This file is for
sessions that CHANGE the package; everything in `AGENTS.md` applies to them too.

`rebco_ai` on gitlab.cern.ch: the refactored, tested and optimised successor of the solvers in the
parent folder (`../striation`, `../sc2d`). Screening currents, coupling currents, AC loss and heat
transport in REBCO tapes, cables and magnets, 2D and 3D. Owner: Bernhard Auchmann (CERN).

**This repository is the numerical tool, not its applications** (DECISIONS D7). Magnet studies and design
work happen in other sessions that use this package; do not add application-specific code here.
The cable work (definitions, n-value analysis, homogenisation) is `gitlab.cern.ch/auchmann/rebco_cable` (D24):
formulation and performance are done here, cable-specific modelling there. A session there reports what it
finds missing or wrong in the tool; the change is made here, with a test, and released as a tag (`vX.Y.Z`).

**Read first:** `README.md` (layout), `docs/dev/ROADMAP.md` (what is being built, in what order),
`docs/dev/DECISIONS.md` (what has been decided and why). Users of the code read `docs/user/` instead.

## Where things are

| Path | What |
|---|---|
| `src/rebco_ai/` | The package. Python API and drivers; hot kernels in C++/CUDA once they exist (see DECISIONS D2). |
| `tests/unit/` | Fast tests, run on every push. Seconds each. |
| `tests/reference/` | Simulations with confirmed results, compared with tolerances. Run on merge requests and nightly. |
| `docs/user/` | What a session USING the code reads: capabilities, usage, known issues, documentation standard. |
| `docs/dev/` | Roadmap, decisions, migration map from the old code, test policy. |
| `ci/` | Scripts the GitLab pipeline calls. |
| `../striation`, `../sc2d` | The old code. **Read-only reference.** Never edit it from a session working here. |
| `../<use case folders>` | Magnet studies run with the old code. Source of reference cases. |
| `~/Documents/rebco_ai_private_data/` | Private measurement and reference data. Never commit it here. |

The parent folder's `CLAUDE.md` holds years of hard-won solver knowledge (its "Known weaknesses and
traps" section). **Read the relevant part before porting a module**; every trap listed there must
either be fixed in the port or carried over into `docs/user/KNOWN_ISSUES.md`.

## House rules

- **No `#` comments inside shell commands.** Put the explanation in prose.
- **Reference tests are the contract.** A port of an old module lands together with the reference test
  that shows it reproduces the old result (or a documented, explained difference). No numerical change
  without a test that exercises it.
- **Tolerances are explicit and justified.** Never compare floats for equality. Each reference test states
  rtol/atol per quantity and why (see `docs/dev/TESTING.md`). The Mac is ARM, CI and lxplus are x86_64:
  results are not bit-identical, and a test that only passes on one platform is a broken test.
- **Speed is a requirement.** Every port records its runtime against the old code on the same case in
  `docs/dev/PERFORMANCE.md`. A slowdown needs a stated reason.
- **Halt before a hard formulation step** and agree it with the user rather than guessing.
- **Every computation produces its run report** (`docs/user/DOCUMENTATION_STANDARD.md`). Code that runs
  a simulation without one is incomplete.
- **Commit messages are the lab notebook.** State the finding, not the diff; say what was wrong before.
- **Record decisions** in `docs/dev/DECISIONS.md` when the user makes one, with the reason.
- **Critical-current fits: ASK the user, raw or self-field corrected** (DECISIONS D26), before fitting data or
  choosing a shipped fit for a run. Never pick one silently. A raw fit is Ic against the APPLIED field. Our
  solvers add the sheet currents' own field before they evaluate Kc, so at low field a raw fit counts the self
  field twice: 5-8 % of Ic at zero field, and 3-12 % in the ab peak up to 8 T at 20-40 K
  (`docs/dev/KC_SELF_FIELD.md`). A self-field-corrected fit is meant for models with the self field on.
- **Never block on a long computation.** Long runs go to lxplus/HTCondor or a background job.

## Reusing other code

- **Project-Rat** (gitlab.com/Project-Rat): MIT licensed. Copying or linking is allowed; keep the
  copyright notice in copied files and list them in `THIRD_PARTY.md`. Snapshots are in `../striation/rat-*`.
- **This repository is GPL-3.0-or-later, Copyright CERN.** Code under MIT, BSD, Apache-2.0, LGPL,
  GPL-2.0-or-later or GPL-3.0 may be copied in, keeping its notices. GPL-2.0-only code may not.
- **FiQuS (GPL-3.0) and CERNGetDP (GPL-2.0+)**: compatible. Copying or adapting their code is allowed;
  keep their copyright notices in the file, mark it as modified, and list it in `THIRD_PARTY.md`.
- **steam_sdk, steam_models, steam-material-library**: no licence, so no copying without written permission
  from the STEAM team. Reimplementing a published fit from its paper is fine. Details: DECISIONS D6.

## Git and CI

- This is a local checkout on the Mac. Commit here and push to `origin` (gitlab.cern.ch over Kerberos
  HTTPS, so a valid `kinit` is needed; `klist` shows it). Default branch: `master`.
- The pipeline is `.gitlab-ci.yml`: unit tests on every push, reference tests on merge requests and on
  the nightly schedule. Reference data comes from EOS (`ci/fetch_reference_data.sh`).
