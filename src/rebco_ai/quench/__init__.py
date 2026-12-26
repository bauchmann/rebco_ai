"""Quench: the field model, the heat model and the circuit solved together.

    sheets2d    tapes and cable layers as sheets in the cross-section: ``Adiabatic``, ``Conduction``
    sheets3d    sheets in 3D with heat conduction on a mesh of its own: ``Conduction``, ``mesh_transfer``
    strands     a coil of round strands in the cross-section, uniform along the magnet: ``StrandQuench``
    along       the same with the direction along the magnet: ``QuenchAlong``
    fronts      whole magnets with tracked fronts, after calibration on ``along``: ``QuenchFronts``

Until 0.120.0 these were ``em2d.quench``, ``em3d.quench``, ``em2d.strand_quench``, ``em2d.strand_quench_z`` and
``em2d.strand_quench_r``; those paths import the modules here, with a warning, until the end of January 2027."""
