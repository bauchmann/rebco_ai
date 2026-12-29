"""What a conductor is in a cross-section: the sixth answer of every conductor (``docs/dev/COIL_INTERFACE.md``,
DECISIONS D75), beside the five of D70. A coil asks ``conductor.in_cross_section()`` and builds its model through
the answer, so neither the coil nor the model asks what kind of conductor it holds, and a further kind of conductor
brings its own answer.

    SheetLines     lines of sheet side by side across the thickness of the turn: a tape, or a stack of tapes
    StrandPoints   points in the turn: the strands of a cable of round strands

Both carry ``model(section, parts, **kw)``: the field model of a ``coils.CrossSection`` whose blocks all gave this
answer."""

__all__ = ["SheetLines", "StrandPoints"]


class SheetLines:
    """conductor: what one line is (a ``Tape`` or a sheet law); count: the lines side by side in a turn, one per
    tape; joined: True if the tapes of a turn are joined at their ends and share the turn's current as the field
    decides, False if each carries its equal share (insulated and transposed, or in series).

    Per unit length these two are the only cases a cross-section has: a finite contact resistance between the
    tapes has no equation there (``docs/user/KNOWN_ISSUES.md``; a turn-to-turn contact with the turn's length lumped
    is another matter, and the coil's)."""

    def __init__(self, conductor, count=1, joined=True):
        self.conductor, self.count, self.joined = conductor, int(count), bool(joined)

    @staticmethod
    def model(section, parts, **kw):
        from ..coils.coil import _sheet_model

        return _sheet_model(section, parts, **kw)


class StrandPoints:
    """conductor: the cable of round strands (or one strand) whose strands are the points."""

    def __init__(self, conductor):
        self.conductor = conductor

    @staticmethod
    def model(section, parts, current=None, **kw):
        from ..coils.coil import _dynamics

        if current is None:
            raise ValueError("the strand model needs its drive: model(current=...), as CrossSection.dynamics")
        if section.contact is not None or section.metric != "cartesian":
            raise NotImplementedError("the strand model has no turn-to-turn contact and no axisymmetric metric")
        return _dynamics(section, section.turns, None, current, **kw)
