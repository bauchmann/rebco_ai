"""Conductor and cable types, whatever the superconductor: what a tape, a strand or a cable is made of and how it is
laid, for the field, heat and quench models to ask.

    sheet          E(K) laws of a sheet element, which a tape or a layer of a cable is: ``PowerLaw``, ``Stabilised``, ...
    strand         the filaments of a round strand: magnetisation with the full history of the field
    strand_cables  cables of round strands as objects: ``StrandCable`` (the base of any) and ``Rutherford``
    rutherford     a Rutherford cable: envelope, strands, composition, critical surface (``Conductor``)
    tape_cables    tapes on 3D paths as meshes: helical layers, stacks, Roebel and transposed cables, meanders;
                   and as objects with their contact resistance (``Stack``, ``Roebel``, ``T2``, ``Helical``, ``MeanderPair``)

One object per conductor type, with one interface to the models, is the next step of the reorganisation
(docs/dev/REORGANISATION.md, section 5). ``tape_cables`` was ``em3d.cables`` until 0.120.0; that path imports it, with a warning, until the end of January 2027."""
