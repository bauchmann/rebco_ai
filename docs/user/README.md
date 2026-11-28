# Using rebco_ai — start here

This folder is written for people **and for Claude sessions** that use the code to run studies. A
session in another folder can load it by adding this line to that folder's `CLAUDE.md`:

```
@~/Documents/rebco_ai/code/docs/user/README.md
```

| File | Read it when |
|---|---|
| `CAPABILITIES.md` | Deciding whether the code can do a study, and with which model |
| `USAGE.md` | Setting up and running a computation, locally or on lxplus |
| `KNOWN_ISSUES.md` | Always, before trusting a result. Tied to the installed version. |
| `DOCUMENTATION_STANDARD.md` | Always. Every computation must produce the run report it describes. |

Check the installed version with `python -c "import rebco_ai; print(rebco_ai.__version__)"` and read
the known issues for that version.

**Status (0.54.0, 2026-11-28):** the 2D solvers (Cartesian and axisymmetric, with iron, circuits, heat, compressed
operators) and the 3D solvers (thin sheets, cables, contacts, volume conductors, iron, quench) are ported, tested
and faster than the research code; `CAPABILITIES.md` is the list, with the test behind every entry. The research
code in `../striation` and `../sc2d` is a read-only reference.

**If you are a session working in ANOTHER repository** (a magnet study, the cable project `rebco_cable`): this
package is your tool, not your workspace. Install it at a named version (`USAGE.md`, first section), read
`KNOWN_ISSUES.md` for that version, write a run report for every computation, and send heavy runs to the cluster
through the job box (`USAGE.md`, second section). Do not copy code out of the package or patch it in place: a
missing capability or a wrong result is changed in the package's own repository, with a test, by a session
working there (its `CLAUDE.md` has the rules), and your project then moves to the new version.
