"""Electrical networks around a magnet: sources, resistors, inductors, capacitors, switches and diodes between nodes,
and the magnet's windings as elements whose voltage a field model supplies.

A network is a list of elements between named nodes, as in a SPICE netlist ("0" is ground). A ``Winding`` is a set
of turns in series: it carries the current I from its first node to its second and has the voltage

    V(n1) - V(n2) = u = R_quench I + length x d(flux linkage)/dt,

which only the field model knows. The windings' currents and the network's own unknowns x (the nodes' potentials,
the currents of inductors and sources) join the field equations with one row per winding and the nodal equations,

    u = S^T x,              A x = b + B I,

solved together (``Network.solve_with``): nothing of the circuit is lagged behind the field. x is NOT eliminated: at
a node between two windings that nothing else holds, only ``gmin`` does, the equivalent u = U0 - Z I has entries of
1/gmin = 1e12 ohm, and Z I is a volt of round-off at 8 kA. Capacitors and inductors are stepped with the same implicit rule as the field
(``bdf`` gives its coefficients: backward Euler or the variable-step BDF2). Switches change at given times, which
the caller must put among the times stepped to; diodes are ideal with a threshold and are found by repeating the step
until every diode's state agrees with its current or voltage.

What this is for: energy extraction (a switch opens onto a dump resistor), CLIQ (a charged capacitor across part of
the winding: two windings, two currents), ESC coils (windings of their own with capacitor and free-wheel diode), a
crowbar across the power converter. ``Network.netlist`` is what a page displays; ``Network.spice`` writes the same
circuit for a SPICE program, the windings as coupled inductors when their inductance matrix is given.

``LumpedWindings`` stands in for the field model where an inductance matrix is enough: tests, and estimates.

Rows for the sheet models
-------------------------
The sheet models (``Model2D.step_net``, ``Model2D.run_circuit``, and the 3D ones) take a network through rows: what
closes the terminals of the circuits of the field model when their currents are not prescribed.

The field model has ``nc`` circuits. Circuit c carries the current I_c and has the terminal voltage

    V_c = - sum_{g in c} ell_g w_g u_g  +  sum_c' Llump[c, c'] dI_c'/dt

(positive V_c I_c is power INTO the field model; u_g is the group's voltage multiplier, ell_g its lumped length,
1 in the axisymmetric metric). A network supplies, every Newton iteration, residual rows

    r(V, I, z) = 0        with their Jacobians dr/dV, dr/dI, dr/dz,

one row per free circuit and one per extra network unknown z (a terminal current, a node potential). The rows
join the field equations in one bordered Newton system, so that diodes and switches are solved WITH the field,
not lagged behind it.

Here:
  ``Diagonal``     independent rows alpha V_c + beta I_c + gamma = 0: a short (1, 0, 0), a resistor (1, R, 0),
                   a turn of a no-insulation winding fed by a known terminal current (1, R, -R I_T)
  ``TurnLadder``   a metal- or no-insulation winding in the turn-level ladder model, its terminal either driven
                   by a current source or closed through an energy-extraction resistor and a diode string
  ``DiodeString``  the forward characteristic used by the ladder

The ladder model, and the one thing that decides whether it applies. Every turn is a circuit of the field model,
shunted by its turn-to-turn contact: the part of the terminal current that does not follow the turn crosses to
the next turn, driven by the turn voltage, V_k = R_k (I_T - I_k). That needs a definite contact resistance per
turn, R_k = rho_ct / (w P_k) for a contact resistivity rho_ct (Ohm m^2), tape width w and turn perimeter P_k,
so it needs a definite turn LENGTH. The axisymmetric metric has one (P_k = 2 pi r_k); a Cartesian model has one
only if the turn length is lumped in the groups' ``ell``. A per-unit-length Cartesian model has no equation for
a finite contact resistance to enter: only "insulated" and "zero resistance" are reachable there.
With ONE contact per turn the model has one family of time constants. A measured no-insulation discharge with
two (a fast and a slow part) cannot be fitted by it: expect about 10 % on the early part only.

Joule heat. A network may have ``heat(t, I, z)``: the power (W, in ONE copy of the modelled circuits) that its
elements deposit in the conductor of each circuit. A run with a thermal model (``quench.sheets2d``) adds it to the
heat source of that circuit's sheets, uniformly over their surface. ``TurnLadder`` has it for its contacts
(each contact into the turn it shunts, unless told otherwise);
what a dump resistor, a diode string or a ``Diagonal`` row dissipates is outside the winding and heats nothing.

``Network.rows_for`` gives the same rows for a network of nodes and elements (capacitors, switches, diodes), so that one
network serves the sheet models and the strand model. ``Diagonal``, ``TurnLadder`` and ``DiodeString`` were ported from
``sc2d/circuit.py`` of the research code and lived in ``em2d.circuit`` until 2026-12-19.

One module until 0.120.0; since 0.121.0 ``network`` (elements, ``Network``, ``NetworkRows``, ``LumpedWindings``),
``protection`` (energy extraction, CLIQ, ESC) and ``ladder`` (``Diagonal``, ``DiodeString``, ``TurnLadder``, and ``Ladders``:
several ladders on one model, each on its own terminal). Every name is
imported from ``rebco_ai.circuits`` as before.
Not here yet: varistors, and the localisation of switching events inside a step.
"""

from .ladder import Diagonal, DiodeString, LadderNetwork, Ladders, TurnLadder, turn_contact_resistance
from .network import C, Diode, L, LumpedWindings, Network, NetworkRows, R, Switch, V, Winding, bdf
from .protection import cliq, energy_extraction, esc

__all__ = ["C", "Diagonal", "Diode", "DiodeString", "L", "LadderNetwork", "Ladders", "LumpedWindings", "Network", "NetworkRows", "R", "Switch", "TurnLadder", "V", "Winding", "bdf", "cliq", "energy_extraction", "esc",
           "turn_contact_resistance"]  # fmt: skip
