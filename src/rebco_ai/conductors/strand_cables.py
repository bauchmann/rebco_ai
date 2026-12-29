"""Cables of round strands as objects: the base every such cable shares, and the Rutherford cable.

The conductor interface (``docs/dev/CONDUCTOR_INTERFACE.md``, DECISIONS D70 and D71): a cable holds ONE ``Strand``
and the number of them, and answers the same questions as a strand in the cable's measure (the cable's current in
A), plus one of its own, ``network()``: the conductances between its strands per metre, which is all the strand
model (``em2d.strands.StrandDynamics``) takes of a cable. A further type, a rope or a cable in a conduit, is a
subclass that gives its own ``network()`` (section 5 of the note); nothing in a model asks which type it holds.

``Rutherford`` is built from one row of the conductor table (``conductors.rutherford.Conductor``), which stays what
a coil keeps per block and what ROXIE's files are read into."""

import numpy as np

from .strand import Strand

__all__ = ["Rutherford", "StrandCable"]


class StrandCable:
    """N strands of one kind in parallel.

    strand: a ``conductors.strand.Strand``; strands: their number; envelope: the cable's outline
    (``coils.cross_section.CableEnvelope``) where it has one.
    The critical current and the electric field are the strands' with the current shared equally, which is what a
    transposed cable does in the mean. The n-value is the STRAND's (``n_of``): a measured cable n is lower
    (inhomogeneity, current transfer) and must not be used to predict field drift (D70, question 7)."""

    kind = "strand cable"
    n_of = "strand"

    def __init__(self, strand, strands, envelope=None, name=None):
        self.strand, self.strands, self.envelope, self.name = strand, int(strands), envelope, name or strand.name
        if self.strands < 1:
            raise ValueError(f"{self.name}: a cable has at least one strand")

    @property
    def normal(self):
        return self.strand.normal

    @property
    def area_sc(self):
        """Superconductor in the cable (m^2)."""
        return self.strands * self.strand.area_sc

    @property
    def area_cu(self):
        """Copper in the cable (m^2)."""
        return self.strands * self.strand.area_cu

    @property
    def n(self):
        return self.strand.n

    # 1. the critical current
    def critical(self, B, T=None):
        """Ic of the cable (A): the strands' sum at the field's size B (T), which is one value for the cable or one
        per strand position averaged by the caller."""
        return self.strands * self.strand.critical(B, T)

    # 2. the electric field
    def electric_field(self, I, B, T=None):
        """(E, dE/dI, share) for the cable's current I (A), shared equally between the strands."""
        E, dE, share = self.strand.electric_field(np.asarray(I, float) / self.strands, B, T)
        return E, dE / self.strands, share

    # 3. magnetisation
    def magnetisation(self):
        """The strands' filament law (per strand: the model holds one history per strand position)."""
        return self.strand.magnetisation()

    def coupling_time(self, B, T=None):
        return self.strand.coupling_time(B, T)

    # 4. heat
    def heat(self):
        """The bare strands as one medium (``Strand.heat``); insulation and helium are the heat model's own parts."""
        return self.strand.heat()

    # 5. the network between the strands
    def network(self, strands=None):
        """The conductances between the strands per metre (S m), strands x strands, or None for a cable whose strands
        are taken as insulated from each other. A cable type gives its own."""
        return

    def in_cross_section(self):
        """Points in the turn, one per strand or per group of strands (D75)."""
        from .section import StrandPoints

        return StrandPoints(self)

    def info(self):
        return dict(type=type(self).__name__, name=self.name, strands=self.strands, n_value_of=self.n_of, strand=self.strand.info())


class Rutherford(StrandCable):
    """A Rutherford cable: strands in two layers, transposed with ``twist_pitch`` (m), in contact where they cross
    (Rc, ohm) and side by side (Ra, ohm). Without Rc there are no interstrand currents."""

    kind = "Rutherford cable"

    def __init__(self, strand, strands, twist_pitch=None, Rc=None, Ra=None, envelope=None, name=None):
        super().__init__(strand, strands, envelope, name)
        self.twist_pitch, self.Rc, self.Ra = twist_pitch, Rc, Ra

    @classmethod
    def of(cls, conductor, rrr=100.0, twist_pitch=None, Rc=None, Ra=None, **strand):
        """From one row of the conductor table. twist_pitch, Rc, Ra: in place of the row's own (an argument of a run
        overrides the cable's stored value, as in ``Coil.dynamics``); strand: further properties of ``Strand``."""
        pick = lambda given, own: own if given is None else given
        return cls(Strand.of(conductor, rrr=rrr, **strand), conductor.strands, pick(twist_pitch, conductor.twist_pitch), pick(Rc, conductor.Rc), pick(Ra, conductor.Ra),
                   envelope=conductor.cable, name=conductor.name)  # fmt: skip

    def network(self, strands=None):
        """``em2d.strands.band_conductance`` of this cable: T (S m) with i = -T dA_z/dt, the positions counted round
        the cable. strands: their number where the model's differs from the cable's (fewer points per layer).
        None for a cable without Rc."""
        if not self.Rc:
            return None
        if self.twist_pitch is None:
            raise ValueError(f"cable {self.name!r} has a contact resistance and no twist pitch")
        from ..em2d.strands import band_conductance

        return band_conductance(self.strands if strands is None else int(strands), self.twist_pitch, self.Rc, self.Ra)

    def info(self):
        return dict(super().info(), twist_pitch=self.twist_pitch, Rc=self.Rc, Ra=self.Ra)
