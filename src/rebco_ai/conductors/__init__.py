"""Conductor and cable types, whatever the superconductor: what a tape, a strand or a cable is made of and how it is
laid, for the field, heat and quench models to ask.

    tape_cables    tapes on 3D paths as meshes: helical layers, stacks, Roebel and transposed cables, meanders

Being filled in the reorganisation (docs/dev/REORGANISATION.md): the strand, the Rutherford cable and the tape's layup
follow. ``tape_cables`` was ``em3d.cables`` until 0.120.0; that path imports it, with a warning, until 0.123.0."""
