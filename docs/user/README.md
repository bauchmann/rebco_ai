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

**Status:** scaffold. Nothing is ported yet; use the old code in `../striation` and `../sc2d` meanwhile.
