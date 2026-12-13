# Anisotropic, homogenised iron (0.115.0)

Asked for by the detector field-model project (iron calorimeters: plates stacked along the beam, or towers of
tubes that point at the interaction point), approved by the owner on 2026-12-13 and relayed by that project's
session. Built under D46: this note is the formulation, written with the build. `DECISIONS.md` D55.

## 1. What was missing

Iron mixed with something non-magnetic and organised along a direction is strongly magnetic along the iron and
weakly across the gaps. The package had the isotropic packed curve only, `BHCurve(B, H, pack=f)`:
B = f B_Fe(H) + (1 - f) mu0 H. That is the law ALONG plates or rods. Across a stack of plates it overstates the
permeability by orders of magnitude: on the test block of section 5 the reaction field of the isotropic block
is 62 % off for flux across the plates and 39 % off at 53 degrees.

## 2. The requirement on any such law: the gradient of an energy

Newton's matrix holds dH/dB (2D, vector potential) or dB/dH (3D, scalar potential). The 3D compressed path
factorises the interior block with a Cholesky factorisation (D40) and preconditions GMRES with it, so the block
must be symmetric positive definite. It is if and only if H = dw/dB for a convex energy density w(B).
Two forms that look natural are NOT:

- H = nu(|B|) N B with a constant tensor N: its tangent has the term (nu'/|B|) (N B) B^T, not symmetric;
- nu_along taken as a function of the total |B|: not symmetric either.

Both laws below are gradients of a convex energy. Tested: the assembled blocks are symmetric to rounding (1e-16
of their largest entry), the eigenvalues of dH/dB are positive at 400 random inductions up to 3 T, and the
compressed 3D path converges without a missed linear solve.

## 3. The separable law (`materials.bh.AnisotropicBH`)

A unit axis e(x), a curve along it and a curve across it:

    w(B) = W_along(B . e) + W_across(|B_perp|),      B_perp = B - (B . e) e
    H    = nu_a(B_a^2) B_a e + nu_c(|B_perp|^2) B_perp
    dH/dB = (nu_a + 2 nu_a' B_a^2) e e^T + nu_c (I - e e^T) + 2 nu_c' B_perp B_perp^T

and, the Legendre transform of a separable energy being separable, the same two curves in H:

    B     = mu_a(|H_a|) H_a e + mu_c(|H_perp|) H_perp
    dB/dH = (mu_a + mu_a' |H_a|) e e^T + mu_c (I - e e^T) + (mu_c' / |H_perp|) H_perp H_perp^T

Each curve is a `BHCurve` (nu piecewise linear in B^2, and its inverse mu(|H|)), so `B_of_H(H_of_B(B)) = B` to
1e-11. The mixing rules that make the two curves from the solid iron's:

| rule | law | exact for |
|---|---|---|
| `parallel(curve, f)` | B = f B_Fe(H) + (1 - f) mu0 H (the packing factor) | flux along straight plates or rods |
| `series(curve, f)` | H = f H_Fe(B) + (1 - f) B / mu0 | flux at right angles to plane plates, no field in their plane |
| `rods_across(f, mu_r)` | mu / mu0 = ((1 + f) mu_r + 1 - f) / ((1 - f) mu_r + 1 + f), a constant; (1 + f) / (1 - f) for mu_r -> infinity | coated cylinders, dilute rods (Maxwell-Garnett in 2D; the Hashin-Shtrikman lower bound) |

**What the separable law leaves out, measured (section 5):** the two directions share the iron. Each direction
saturates here on its own component, so at oblique flux the law lets the iron carry up to sqrt(2) of its
saturation magnetisation. Against explicitly meshed plates it is within the homogenisation error (1 %) at low
field and for flux purely along or across the plates, 11 % off at 45 degrees with the iron at 2.9 T, and 30 %
off at 45 degrees in full saturation. That is not "second order": for plates it is why section 4 exists. For
rods the across curve is linear and small (mu_r <= 3 at f = 0.5), the along direction alone sees the iron's
curve, and the separable law is what there is; what it misses there is that saturated rods lose their
transverse permeability too (the constant is an upper limit at high field).

## 4. A stack of plates, exactly (`materials.bh.LaminatedBH`)

For plates that are thin against the distance over which the field varies, the field is uniform in every
plate and in every gap, and across their faces the normal B and the tangential H are continuous. With the
iron's own isotropic curve, n the unit normal, f the iron's fraction:

    B_n the same in iron and gap,     H_t the same in iron and gap
    H_n = f nu B_n + (1 - f) B_n / mu0
    B_t = f b + (1 - f) mu0 H_t,      H_t = nu b,       b = |B_t,Fe|
    nu  = nu(B_n^2 + b^2)             the iron saturates on its OWN field

Given B, one scalar per element is unknown, b:  g(b) = f b + (1 - f) mu0 nu(B_n^2 + b^2) b - |B_t| = 0, with
g increasing and its root in [0, |B_t| / f]. Given H (3D), the unknown is the iron's normal field h:
f h + (1 - f) mu(sqrt(h^2 + |H_t|^2)) h / mu0 = |H_n|, increasing, root in [0, |H_n| / f]. Both are solved for
all elements at once by Newton steps kept inside the bracket, a bisection where one leaves it
(`_monotone_root`, to 4e-16).

This is the gradient of w(B) = min_b [ f w_Fe(B_n^2 + b^2) + (1 - f) (B_n^2 + B_t,gap^2) / (2 mu0) ] under
f b + (1 - f) B_t,gap = |B_t|: the stationarity condition in b is the continuity of H_t. A minimum over one
argument of a jointly convex function is convex, so dH/dB is symmetric positive definite. The tangent by the
implicit function theorem, with T = nu + 2 nu' b^2, X = 2 nu' B_n b, c = (1 - f) mu0, G = f + c T:

    dH_n/dB_n = f (nu + 2 nu' B_n^2) + (1 - f) / mu0 - f c X^2 / G
    dH_n/dB_t = dH_t/dB_n = f X / G
    dH_t/dB_t = T / G
    directions across both n and B_t:  H_t / |B_t| = nu / (f + c nu)

and in H, with m = |H_Fe|, T = mu + mu' h^2 / m, Y = mu' h |H_t| / m, c2 = (1 - f) / mu0, G = f + c2 T:

    dB_n/dH_n = T / G,     dB_n/dH_t = dB_t/dH_n = sign(H_n) f Y / G
    dB_t/dH_t = f mu + (1 - f) mu0 + f mu' |H_t|^2 / m - f c2 Y^2 / G

Checked against central differences (median 5e-11), as inverses of each other (1e-9), and H against the
gradient of the energy (1e-6). For flux purely across the plates the law IS the series curve, purely along
them the parallel curve; `along` and `across` hold those two for the report.

**What it leaves out:** the plates' ends and corners, within about a pitch (the 1/N error of section 5), and
eddy currents.

## 5. Against the plates themselves

A block 40 x 40 mm of plates with normal y, iron fraction 0.78, in a uniform applied field, 2D Cartesian; the
homogenised block against N plates meshed one by one (`IronMesh.merge`). Compared: the reaction field at four
points outside, relative norm of the difference. Solid iron: mu_r = 1000, or a smooth curve saturating at 2 T
given densely up to 20 T.

| iron, applied field | plates | stack's law | separable | isotropic packed |
|---|---|---|---|---|
| linear, 1 T across | 4 / 8 / 16 | 3.0 / 1.3 / 0.62 % | the same law | 62 % |
| linear, 1 T along | 4 / 8 / 16 | 3.3 / 1.4 / 0.55 % | the same law | 0.8 % |
| linear, 1 T at 53 degrees | 4 / 8 / 16 | 3.2 / 1.4 / 0.58 % | the same law | 39 % |
| saturating, 0.3 T at 45 degrees (iron to 2.0 T) | 4 / 8 | 2.8 / 1.0 % | 2.8 / 1.0 % | 32 % |
| saturating, 1 T across (2.6 T) | 4 / 8 | 1.1 / 0.47 % | 1.5 / 1.1 % | 15 % |
| saturating, 1 T along (2.7 T) | 4 / 8 | 0.71 / 0.34 % | 1.7 / 1.4 % | 1.9 % |
| saturating, 1 T at 45 degrees (3.1 T) | 4 / 8 | 1.5 / 0.61 % | 11.1 / 10.8 % | 21 % |
| saturating, 2.5 T across | 4 / 8 | 0.06 / 0.03 % | 5.0 / 5.0 % | 0.5 % |
| saturating, 2.5 T along | 4 / 8 | 0.36 / 0.06 % | 3.2 / 2.9 % | 0.3 % |
| saturating, 2.5 T at 45 degrees (4.5 T) | 4 / 8 | 0.84 / 0.33 % | 30.1 / 30.1 % | 8.8 % |

The stack's law converges to the plates at first order in the pitch at every field and angle. The separable
law does where the iron is not saturated, and stays 3 to 30 % off where it is. Newton iterations are those of
the plates (5 to 12). The linear and the 1 T at 45 degrees rows are unit tests.

## 6. In the solvers

**2D** (`em2d.iron.Iron`, both metrics). A region's law may be an `AnisotropicBH`; the axis is evaluated at the
triangles' centroids, in the model plane ((x, y), or (z, r)). With b_k = (dN_k/dy, -dN_k/dx), times 1/rbar in
the axisymmetric metric, the field of the shape function N_k, and w the element's weight (area, times the
metric's factor over 1/rbar^2):

    residual_k = w b_k . H(B),       Jacobian_kl = w b_k . (dH/dB) b_l

which for an isotropic curve is the expression that was there. The state holds the secant reluctivity along the
axis in `nu` and across it in `nu_across`; the linearisation's cache watches both. `H_iron` and
`iron_energy_correction` use the law's own H and energy. An axis out of the plane is refused: such iron is
isotropic in the plane, a plain `BHCurve`.

**3D** (`em3d.iron.Iron3D`). `bh` may be an `AnisotropicBH`, or {region: law} with `region=` per tetrahedron
(new: several laws in one iron). Then

    residual_i = -V grad N_i . B(H),     K_ij = V grad N_i . (dB/dH) grad N_j,     H = -grad psi

with B and dB/dH per tetrahedron from its law (magnets: the recoil line). One isotropic curve everywhere keeps
the scalar assembly it had, so results without the new law are unchanged bit for bit.

Checked: an anisotropic cylinder and sphere in a uniform field against H_i = 2 H0_i / (mu_i + 1) and
3 H0_i / (mu_i + 2) on the principal axes, also with the axes turned (2D: 1.8e-4 on 16 x 96 elements, second
order; 3D: 0.3 % on 5 shells, 0.1 % on 8); a ball with mu_r = 4 along the radius and 12 across it (the axis
from a point) against the dipole of an isotropic ball with mu_r = 8; equal linear curves against isotropic
iron (1e-12); the across curve without effect where the flux runs along the axis; the tangent; a barrel of
plates in an axial field (4 Newton iterations against the isotropic curve's 11).

**The two solvers against each other.** A barrel (0.20 < r < 0.30 m, 0.24 m long, mu_r = 1000) round a current
loop of radius 0.1 m, in 3D (scalar potential, B(H)) and axisymmetric (vector potential, H(B)), solid and as
plates stacked along z. The iron's reaction field at four points: 1.8 % apart on 24 x 3 x 8 cells and 0.4 % on
48 x 5 x 14, solid; 1.9 % and 0.4 % laminated. The plates lower the reaction on the axis by 31 %. The barrel
does not go round the loop's cross-section, so the 3D formulation needs no cut here.

## 7. Found on the way, not changed

- **A `BHCurve` above its last point is not on the slope of free space.** The curve continues through points
  at 10 and 50 T that lie on that slope, with nu interpolated linearly in B^2 between them. For a table ending
  at 2.2 T and 1e5 A/m that gives H = 2.1e5 A/m at 3 T where the slope of free space gives 7.4e5, dB/dH between
  2.6 and 4.4 mu0 from 2.2 to 3 T, and 0.64 mu0 above 8 T. It is the research code's (and GetDP's) convention
  and it is in every result that takes iron above its table; a packed curve is continued from ITS last point,
  so `parallel(curve, f)` and the plates of that curve differ above the table by more than any law here (13 %
  on the block at 2.5 T along the plates). Changing it would change published numbers; the owner decided to
  leave it (D55, `KNOWN_ISSUES.md` 0.115.0). Give tables that reach the fields of the run.
- **The B-H figure was never in a 2D run report**: the model added it to the results, which it then cleared.
  It is now part of the material's entry, in 2D and 3D.

## 8. Not built

- The cut that a 3D yoke needs when it closes round a net current (iron that goes round the coil's
  cross-section in the (r, z) half-plane). A barrel with an open bore does not: section 6's last check.
- A coupled law for rods (saturated rods' transverse permeability).
- The axis per element is fixed at the centroid; an element much larger than the distance to `from_point` has
  the axis of its centroid throughout.
