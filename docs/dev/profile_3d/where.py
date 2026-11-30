"""Where the time of a run goes, by the part of the solver, for any of the profile scripts:

    python where.py pancake3d.py n_az=30 n_z=4 t_end=20
    python where.py team7.py mesh=/path/to/ec3d_team7_h7.npz tol=1e-5 transient=1 scheme=bdf3
    python where.py ../profile_2d/time_compress.py lines=5 ne=40

It times the Python-level entry points of the package while the script runs (exclusive times: a part's time
does not include the parts it calls) and prints the shares at the end:

    far field       the H-matrix products (``linalg.hmat_point.PointHMatrix.apply``, ``linalg.hmat.KernelHMatrix.apply``):
                    what ``apply_batched`` can put on a GPU
    near field      the sparse exact part of the operator products
    triangular      the solves with the preconditioner's (or a direct solver's) factorisation
    factorisation   sparse and dense factorisations
    law             the conductor law with its Jacobian (``Model3D.resistive``, ``Model2D`` likewise)
    field           the field of the currents for Kc(B) and at points
    heat            the thermal steps of a coupled run
    set-up          near-field integrals, building the H-matrices, the contacts
    krylov          the flexible GMRES's own arithmetic (``linalg.gmres.fgmres``, exclusive), with the maps to the
                    current densities and J v of the operator it is given
    transfer        vectors between host and GPU on the resident path (``linalg.device.Backend.to`` / ``host``)
    rest            what none of the above holds: the books, the report, Python

The question it answers is what a faster far field (a GPU) could buy at most: 1 / (1 - share of the far field).
On a GPU (cupy imported) the device is synchronised before and after every timed call, so that work queued
asynchronously is counted where it was launched; that costs some microseconds per call.
Results: ../PERFORMANCE.md.
"""

import runpy
import sys
import time
from collections import defaultdict

import scipy.linalg as sla
import scipy.sparse.linalg as spla


class Clock:
    def __init__(self):
        self.t, self.n, self.stack = defaultdict(float), defaultdict(int), []
        self.sync = lambda: None

    def timed(self, f, label):
        def g(*a, **k):
            self.sync()
            t0 = time.perf_counter()
            self.stack.append(0.0)
            try:
                return f(*a, **k)
            finally:
                self.sync()
                dt = time.perf_counter() - t0
                inner = self.stack.pop()
                self.t[label] += dt - inner
                self.n[label] += 1
                if self.stack:
                    self.stack[-1] += dt

        return g

    def wrap(self, owner, name, label):
        if hasattr(owner, name):
            setattr(owner, name, self.timed(getattr(owner, name), label))


class _Factor:
    """A factorisation whose solves are timed."""

    def __init__(self, lu, clock):
        self._lu = lu
        self.solve = clock.timed(lu.solve, "triangular")

    def __getattr__(self, name):
        return getattr(self._lu, name)


def install(clock):
    from rebco_ai.em2d import model as m2
    from rebco_ai.em3d import compressed, field, mixed, operators, volume
    from rebco_ai.em3d import model as m3
    from rebco_ai.linalg import device, gmres, hmat, hmat_point
    from rebco_ai.thermal import fem

    try:
        import cupy

        cupy.cuda.Device().synchronize()
        clock.sync = lambda: cupy.cuda.Device().synchronize()
    except Exception:  # noqa: BLE001, S110  (no cupy, or no device: nothing runs asynchronously)
        pass

    splu, lu_factor, lu_solve = spla.splu, sla.lu_factor, sla.lu_solve
    spla.splu = lambda *a, **k: _Factor(clock.timed(splu, "factorisation")(*a, **k), clock)
    sla.lu_factor = clock.timed(lu_factor, "factorisation")
    sla.lu_solve = clock.timed(lu_solve, "triangular")
    clock.wrap(hmat_point.PointHMatrix, "apply", "far field")
    clock.wrap(hmat_point.PointHMatrix, "apply_resident", "far field")
    clock.wrap(compressed.CompressedInductance, "apply_currents_resident", "near field")
    clock.wrap(volume.VolumeInductance, "apply_resident", "near field")
    clock.wrap(device.Backend, "to", "transfer")
    clock.wrap(device.Backend, "host", "transfer")
    clock.wrap(gmres, "fgmres", "krylov")
    clock.wrap(m3, "fgmres", "krylov")
    clock.wrap(hmat.KernelHMatrix, "apply", "far field")
    clock.wrap(hmat_point.PointHMatrix, "__init__", "set-up")
    clock.wrap(hmat.KernelHMatrix, "__init__", "set-up")
    clock.wrap(operators.NearField, "rows", "set-up")
    for cls in (compressed.CompressedInductance, mixed.MixedCompressed, volume.VolumeInductance):
        clock.wrap(cls, "apply_currents", "near field")
        clock.wrap(cls, "apply", "near field")
        clock.wrap(cls, "__init__", "set-up")
        clock.wrap(cls, "near_matrix", "set-up")
    clock.wrap(m3.Model3D, "__init__", "set-up")
    clock.wrap(volume.VolumeModel, "__init__", "set-up")
    clock.wrap(volume.TetMesh, "__init__", "set-up")
    clock.wrap(m2.Model2D, "__init__", "set-up")
    clock.wrap(m3.Model3D, "resistive", "law")
    clock.wrap(m2.Model2D, "resistive", "law")
    clock.wrap(field.SheetField, "at_centroids", "field")
    clock.wrap(field.SheetField, "at_points", "field")
    clock.wrap(field.SheetField, "__init__", "set-up")
    clock.wrap(fem.HeatModel, "step", "heat")


if __name__ == "__main__":
    clock = Clock()
    install(clock)
    script, sys.argv = sys.argv[1], sys.argv[1:]
    t0 = time.perf_counter()
    runpy.run_path(script, run_name="__main__")
    total = time.perf_counter() - t0
    rest = total - sum(clock.t.values())
    print(f"\nwhere the {total:.1f} s went ({script} {' '.join(sys.argv[1:])}):")
    for label in ("far field", "near field", "triangular", "factorisation", "law", "field", "heat", "krylov", "transfer", "set-up"):
        if clock.n[label]:
            print(f"  {label:14s} {clock.t[label]:8.1f} s  {clock.t[label] / total:6.1%}   {clock.n[label]} calls")
    print(f"  {'rest':14s} {rest:8.1f} s  {rest / total:6.1%}")
    from rebco_ai.linalg.device import transfers

    if transfers["to_device_calls"]:
        print(f"  host -> GPU {transfers['to_device_calls']} times, {transfers['to_device_bytes'] / 1e9:.2f} GB; GPU -> host {transfers['to_host_calls']} times, "
              f"{transfers['to_host_bytes'] / 1e9:.2f} GB (the old path's transfers sit inside 'far field')")
    run = total - clock.t["set-up"]
    far = clock.t["far field"]
    if far > 0:
        print(f"  without the set-up: far field {far / run:.1%} of {run:.1f} s; a far field ten times faster would make the run {run / (run - 0.9 * far):.2f} times faster, an instant one {run / max(run - far, 1e-9):.2f}")
