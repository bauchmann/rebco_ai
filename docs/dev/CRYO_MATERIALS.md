# Material fits for LTS quench simulation (`rebco_ai.materials.cryo`)

The fits of ROXIE's quench material database, as plain vectorised functions with a registry by source. A quench
run on a ROXIE input has to be able to use the SAME material data as the input names, because the community trusts
different sources (NIST, MATPRO, CUDI, CryoComp, Fermilab) and compares against runs made with them.

Sources read for this port:

| Short name | What |
|---|---|
| the note | G. Manfreda, "Review of ROXIE's material properties database for quench simulation", CERN TE-MSC Internal Note 2011-24, EDMS 1178007 (December 2011) |
| the tree | `roxieMAT.f90` of the current ROXIE source tree, and `roxieQUENCH.f90` for how the input selects |
| the 2016 copy | a copy of `roxieMAT.f90` dated February 2016 |
| the 2011 files | `cu.f90`, `nbti.f90`, `nb3sn.f90`, `kapton.f90`, `g10.f90`, `helium.f90`, `epoxy.f90` of November 2011, the stand-alone versions written with the note |

The owner's decision (2026-12-18): the FORMULAS are taken from the Fortran, because the note has misprints that the
code corrected. No Fortran was copied: the formulas were re-typed in Python and checked against numbers worked out
separately from the note (`tests/unit/test_materials_cryo.py`). The Fortran sources are private and are not in this
repository. **No Fortran was compiled or run for this port** (the machine has no gfortran): the tests compare with
the note's formulas and printed tables, not with ROXIE's output. ROXIE's own numbers also differ from these at the
1e-7 level, because most of its coefficients are single-precision literals.

## 1. Units and conventions

- T in K, B in T (the magnitude is used), RRR dimensionless, SI out.
- **Heat capacity is volumetric, J/(m^3 K)**, as ROXIE returns it (its `cp...` functions are "VHC"). Where the
  source gives a specific heat, it is multiplied by the density THAT SOURCE uses, kept in `cryo.DENSITY`. The CUDI
  fits are volumetric from the start and carry no density. Divide by `DENSITY[(material, source)]` for J/(kg K).
- Nothing is clamped unless stated: outside its range a fit returns what its formula gives, as in ROXIE. Tables are
  HELD at their end values (see section 4, item 17).
- **RRR is not the same number in the three copper models** (table 1 of the note): NIST defines it between 273 K
  and 4 K, MATPRO between 295 K and 4.2 K, CUDI between 290 K and 4 K.
- **Superconductors**: the superconducting form applies to a conductor that has not yet quenched AND is below
  `Tc0`, the zero-field critical temperature of its critical-current fit, whatever the field. That is ROXIE's rule
  (not `T < Tc(B)`, which is what tables 8 and 9 of the note say), hence the argument `superconducting` (True: not
  quenched; may be an array). `Bc20` is used by the two MATPRO forms only.

## 2. The fits

`cv` = volumetric heat capacity, `k` = thermal conductivity in W/(m K), `rho` = resistivity in Ohm m. "Jump" is the
relative step at a break point, upper side over lower side minus one; each is tested.

### Copper

| Function | Source | Form | Range | Density | Jumps |
|---|---|---|---|---|---|
| `cv_cu_cudi(T)` | CUDI manual, Nov. 2011 | six quartics in T | 0-1000 K | none (volumetric) | below 1.6e-4 at 9.441, 31.134, 123.34, 306.12, 498.15 K |
| `cv_cu_matpro(T)` | MATPRO, Bubble chamber handbook | 10.8e-3 T + 30.6e3 (T/344.5)^3 J/(kg K) to 10 K, table above | 1-300 K; table to 500 K, held to 1000 K | 8960 | +0.42 % at 10 K |
| `cv_cu_nist(T)` | NIST | polynomial in log10 T to 300 K; 361.5 + 0.093 T J/(kg K) above | 4-300 K, line above | 8960 | -4e-6 at 300 K |
| `k_cu_cudi(T, RRR, B)` | CUDI | k_NIST(0) rho_CUDI(0)/rho_CUDI(B) | as its parts | | |
| `k_cu_matpro(T, RRR, B)` | MATPRO (Ametrano, Broggi 1996) | closed form | 1-300 K | | 25-30 % low for RRR > 200, B > 10 T, 15-40 K |
| `k_cu_nist(T, RRR, B)` | NIST Monograph 177 | `k_cu_nist_b0` x rho_NIST(0)/rho_NIST(B) | as its parts | | inherits the jump of `rho_cu_nist` at 0.1 T |
| `k_cu_nist_b0(T, RRR)` | NIST Monograph 177 | 1/(W0 + Wi + Wi0) | closed form | | not in the registry (zero field only) |
| `rho_cu_cudi(T, RRR, B)` | CUDI, after McAshan 1988 | 1e-8 (1.7/RRR + phonon term + 0.005 B) | not stated | | |
| `rho_cu_matpro(T, RRR, B)` | MATPRO (Ametrano, Broggi 1996) | closed form | 1-300 K | | 25-30 % low for RRR > 200, B = 0, 20-30 K; poor for RRR < 11 |
| `rho_cu_nist(T, RRR, B)` | NIST Monograph 177 | rho0 + rhoi + rhoi0, Kohler polynomial for B >= 0.1 T | closed form | | **+0.2 to +1.3 % in B at 0.1 T** (RRR 100) |

### Superconductors (heat capacity only; ROXIE takes k and rho of the strand from the copper)

All four: `(T, B, Tc0, Bc20, superconducting=True)`.

| Function | Source | Superconducting form | Normal form | Density | Jumps (normal state) |
|---|---|---|---|---|---|
| `cv_nbti_cudi` | CUDI | 49.1 T^3 + 64 B T | 16.24 T^3 + 928 T to 28.358 K, then four polynomials to 1000 K | none | -2e-6 at 28.358 K, **+0.40 % at 50.99 K**, +0.11 % at 165.8 K, -0.16 % at 496.54 K |
| `cv_nbti_matpro` | MATPRO (handbook; Wilson) | beta T^3 + gamma (B/Bc20) T, beta = 7.057851e-3 x 6.05/5.6, gamma = 0.1338843 x 6.05/5.6 J/kg | 2.74e-3 T^3 + 0.192 T below 10 K, table above (to 500 K, held to 1000 K) | 5600 | +0.43 % at 10 K |
| `cv_nb3sn_cudi` | CUDI | a3(B) T^3 + a2(B) T^2 + a1(B) T | 7.42 T^3 + 1522 T to 26.113 K, two parabolas to 300 K, 1415377 above | none | below 3e-7; **not monotonic**: falls by 0.30 % from 161.45 K to 169.416 K and by 1.1e-4 from 295.5 K to 300 K |
| `cv_nb3sn_matpro` | Internal Note 2011-22: fit to Knapp, Bader, Fisk (1976); Dresner below 20 K | (beta + 3 gamma/Tc0^2) T^3 + gamma (B/Bc20) T | beta T^3 + gamma T below 20 K; polynomial in log10 T to 400 K; 234.89 + 0.0425 T above; beta = 1.241e-3, gamma = 0.138 | 8950 | +2e-4 at 20 K, +4e-4 at 400 K |

At Tc0 every one of them drops on warming (the specific-heat jump of the transition); that is physics, not a defect.

### Insulation

| Function | Source | Form | Range | Density | Jumps |
|---|---|---|---|---|---|
| `cv_kapton_nist(T)` | NIST polyimide | polynomial in log10 T | 4-300 K, 3 % | 1420 | |
| `k_kapton_nist(T)` | NIST, CUDI's line below 4.3 K | polynomial in log10 T; 0.00378 + 0.00161 T below 4.3 K | 4-300 K, 2 % | | -1.5e-5 at 4.3 K |
| `k_kapton_h_rule(T)` | Rule, Smith, Sparks | sum of a_n ln(T+1)^n, n = 1..4 | 4.2-300 K | | |
| `k_kapton_hn_rule(T)` | Rule, Smith, Sparks | same, Kapton HN | 4.2-300 K | | |
| `cv_g10_nist(T)` | NIST G-10 CR | polynomial in log10 T | 4-300 K, 2 % | 1948 | |
| `cv_g10_cryocomp(T)` | CryoComp 5.1, fitted | polynomial in log10 T | 1-300 K, 5 % | 1948 | |
| `cv_g10_fermi(T)` | Fermilab TD-02-031, fitted | polynomial in log10 T to 300 K; 3.7245 T - 85.05 J/(kg K) above | 1-300 K, 4 % | 1948 | +1.3e-4 at 300 K |
| `k_g10_nist(T, direction)` | NIST G-10 CR | polynomial in log10 T; normal direction: quartic in T below 10 K | normal 10-300 K, parallel 12-300 K, 5 % | | -0.23 % at 10 K (normal) |
| `k_g10_cryocomp(T, direction)` | CryoComp 5.1, fitted | polynomial in log10 T | 1-300 K, 2 % | | |

`direction` is `"normal"` (default, the lower conductivity, and the only one ROXIE uses) or `"parallel"` (also
`"warp"`, or ROXIE's 0 and 1).

### Fillers, heater steel, legacy

| Function | Source | Form | Range | Density |
|---|---|---|---|---|
| `cv_epoxy_cryocomp(T)` | CryoComp 5.1, fitted | polynomial in log10 T | 1-300 K, 3 % | 1150 |
| `cv_epoxy_matpro(T)` | MATPRO (handbook to 100 K; Evseeva, Tanaeva above) | table | 0-300 K; to 500 K, held to 1000 K | 1200 |
| `cv_helium(T)` | Van Sciver, on an ASSUMED pressure path (Schwerg) | tables of cp and of density, multiplied | 1-300 K, held outside 1-1000 K | `density_helium(T)` |
| `cv_steel_fnal(T)` | Fermilab table | table | 0-400 K; to 1000 K | 7930 |
| `cv_resin_legacy(T)` | ROXIE before 2012 | table | 0-300 K, held | 1948 |
| `k_glass_legacy(T)` | ROXIE before 2012, G-10 normal | table | 0-300 K, held | |

Helium is not a property of state here: the pressure is assumed to rise from the lambda point to about 20 bar at
6 K and to stay there. ROXIE multiplies `cv_helium` by the helium fraction of the voids (He% / 100). The two legacy
tables are no longer selectable in ROXIE; they are kept to reproduce runs older than June 2012.

### Not in ROXIE's database

No thermal conductivity or resistivity of Nb-Ti or Nb3Sn, no thermal conductivity of epoxy, helium or steel, no
resistivity of the heater steel in this file. The note explains the first: beside copper they are negligible.

## 3. Choosing a source

```python
from rebco_ai.materials import cryo

rho = cryo.fit("copper", "rho")            # the default source: NIST
rho = cryo.fit("copper", "rho", "CUDI")    # by name
cv_sc = cryo.roxie_fit("SCHeatCapa", 3)    # as a ROXIE input names it: Nb3Sn MATPRO
print(rho.source.citation, rho.source.validity, rho.source.notes)
```

`cryo.FITS[(material, property)]` is `{source: function}`; `cryo.DEFAULT[(material, property)]` the default source.

| Material, property | Sources | Default | Why |
|---|---|---|---|
| copper cv, k, rho | MATPRO, CUDI, NIST; and the sheet models' copper (`copper.py`) as NIST-CLAMPED (cv), NIST-RATIONAL (k), NIST-CONTINUED (rho), since 0.122.30 | cv NIST; k NIST-CLOSED-FORM (the closed form of Monograph 177 with `copper.rho_cu`'s magnetoresistance); rho NIST-CONTINUED, since 0.122.31; cv NIST for the sheets too since 0.122.35 (D74) | D73: the NIST fits that hold at any RRR and down to zero field. ROXIE's choice is `COPPER_ROXIE` (NIST for all three); a conductor read from a .cadata carries what its QUENCH row selects (`io.roxie.read_cadata`, 0.122.31) |
| nbti cv | MATPRO, CUDI | CUDI | closed form to 1000 K, the LHC cable code's fit; MATPRO is a handbook table (OPEN 1) |
| nb3sn cv | MATPRO, CUDI | MATPRO | published data, stated density and error, Tc0 and Bc20 of the conductor; CUDI is > 30 % lower above 50 K (OPEN 1) |
| kapton cv | NIST | NIST | |
| kapton k | NIST, H-RULE, HN-RULE | NIST | |
| g10 cv | NIST, CRYOCOMP, FERMI | NIST | |
| g10 k | NIST, CRYOCOMP | NIST | |
| epoxy cv | CRYOCOMP, MATPRO | CRYOCOMP | the note's choice: a smooth fit to a complete data set |
| helium cv | VANSCIVER | | one source |
| steel cv | FNAL | | one source |
| resin cv, glass k | LEGACY | | one source |

### How a ROXIE input selects (`cryo.ROXIE_OPTIONS`)

The choice is made in the **cable data file (.cadata), table `QUENCH`**, one row per set; a row of the `CONDUCTOR`
table names the set it uses. The columns are integers (read into `PROPS2(:,50:57)` and dispatched in
`roxieQUENCH.f90`, functions `cpsc`, `cpcu`, `tccu`, `rhocu`, `cpinsul`, `tcinsul`, `cpvoid`):

```
QUENCH 1
  1 NB3SN  3  3  3  3  2  5  4  0 'NIST'
 No Name  SCHeatCapa  CuHeatCapa  CuThermCond  CuElecRes  InsHeatCapa  InsThermCond  FillHeatCapa  He%  Comment
```

| Column | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `SCHeatCapa` | Nb-Ti MATPRO | Nb-Ti CUDI | Nb3Sn MATPRO | Nb3Sn CUDI | |
| `CuHeatCapa` | MATPRO | CUDI | NIST | | |
| `CuThermCond` | MATPRO | CUDI | NIST | | |
| `CuElecRes` | MATPRO | CUDI | NIST | | |
| `InsHeatCapa` | Kapton NIST | G-10 NIST | G-10 CryoComp | G-10 Fermilab | |
| `InsThermCond` | Kapton NIST (with CUDI's line) | Kapton H | Kapton HN | G-10 NIST, normal | G-10 CryoComp, normal |
| `FillHeatCapa` | empty (zero) | helium x He%/100 | epoxy MATPRO | epoxy CryoComp | |

Anything else stops ROXIE. `He%` is the helium fraction of the voids in percent; the design variable `QHELL`
overrides it. The quench-heater option `HEATINS` of the `.data` file takes two integers from the `InsThermCond`
list (heater to coil, heater to bath). The heater strip is always `cv_steel_fnal`; there is no option for it.

## 4. Differences between the sources

What was implemented is in the last column. "Jump" figures are from the tests.

### Numbers and formulas

| # | Where | The note | The 2011 files | The 2016 copy | The tree | Implemented, and why |
|---|---|---|---|---|---|---|
| 1 | Cu cv CUDI, 31.134-123.34 K, coefficient of T^4 | **-0.0419** (table 7) | +0.0419 | +0.0419 | +0.0419 | **+0.0419.** With the minus sign the piece is negative at 77 K (-1.2e6) and misses the next one by a factor -6 at 123.34 K; with the plus sign both ends meet to 1.5e-4. Misprint of the note. |
| 2 | Cu rho NIST, constant in the denominator of rhoi | P1 P3 = 1.171e-17 x 3.841e10 = **4.498e-7** (table 2) | 4.48e-7 | 4.48e-7 | 4.48e-7 | **4.48e-7**, the Fortran, by the owner's rule. It looks like a dropped digit: the resistivity is up to 0.4 % higher than with 4.498e-7 above 50 K. `copper.rho_cu` has 4.498e-7. **OPEN 2.** |
| 3 | Cu rho NIST, magnetoresistance at low field | eq. 11 at any field; warns that it fails below a minimum field | none below 0.1 T | none below 0.1 T | none below 0.1 T | **Switched off below 0.1 T**, as the Fortran: a jump of 0.2-1.3 % at 0.1 T. `copper.rho_cu` continues the Kohler curve quadratically to zero instead. **OPEN 3.** |
| 4 | Cu rho NIST, log10 x | log10 | 0.43429 ln | 0.43429 ln | 0.43429 ln | **0.43429 ln** (log10 e = 0.4342945): 4e-5 of the resistivity at 4 K and 5 T. |
| 5 | Cu cv NIST above 300 K | range 4-300 K, nothing said | polynomial at any T | 361.5 + 0.093 T J/(kg K) | same | **The line**: it meets the polynomial to 4e-6 at 300 K and reaches MATPRO's 408 J/(kg K) at 500 K, where the polynomial is not valid. |
| 6 | Cu cv, k, rho MATPRO | eq. 23, tables 3 and 5 of values | call the MATPRO library (`xmatpro`), no formula | formulas and tables typed in | same | **The typed formulas.** They reproduce tables 3 and 5 of the note to the printed digit (tested). |
| 7 | Nb-Ti cv CUDI, above 496.54 K, coefficient of T^2 | -0.257 (table 8) | **+0.257** | -0.257 | -0.257 | **-0.257.** Jump at 496.54 K: -0.16 % with the minus sign, +4.3 % with the plus. Sign error of the 2011 file. |
| 8 | Nb3Sn cv CUDI, 26.113-169.416 K, constant | -305807 (table 9) | **+305807** | -305807 | -305807 | **-305807.** Continuous to 5e-8 at 26.113 K; with the plus sign the value jumps by a factor 4.6. Sign error of the 2011 file. |
| 9 | Nb3Sn MATPRO ("alternative fit"), order of the polynomial coefficients | table 10 lists **a0 = 0.1662252 ... a7 = 79.78547** | constant term 79.78547 | same | same | **Constant term 79.78547**, highest 0.1662252. The other order gives 7e19 J/(kg K) at 20 K; this one gives 12.69 against the 12.68 of the data. The note's table is printed in reverse. |
| 10 | Nb3Sn MATPRO, beta | "beta = **1.241** J/(K^4 kg)" | 1.241e-3 | 1.241e-3 | 1.241e-3 | **1.241e-3.** It is what makes the two forms meet at 20 K (to 2e-4). The note dropped the exponent. |
| 11 | Nb3Sn MATPRO above 400 K | range 20-400 K, nothing said | polynomial at any T | 234.89 + 0.0425 **T** | 234.89 + 0.0425 (the constant 234.9325) | **234.89 + 0.0425 T**, the 2016 copy, NOT the tree: it meets the polynomial to 4e-4 at 400 K; the tree's constant drops by 6.7 % there and stays flat. The factor T was lost when the function was restructured. Bug of the tree. |
| 12 | Nb-Ti and Nb3Sn MATPRO, which test comes first | superconducting form "under 20 K" (Nb3Sn) | T >= 20 K: polynomial, whatever the state | T >= 10 K (Nb-Ti) or 20 K (Nb3Sn): normal form, whatever the state | superconducting if not quenched and T < Tc0, whatever T | **The tree's order.** The two differ only for Tc0 > 10 K (Nb-Ti) or > 20 K (Nb3Sn), which no conductor has. |
| 13 | Superconducting below what | T < Tc(B) (tables 8, 9) | not quenched and T < Tc0 | same | same | **Not quenched and T < Tc0**, as every Fortran version. **OPEN 5.** |
| 14 | Kapton k, Rule-Smith-Sparks coefficients | 8 digits (table 12) | 4-5 digits | 4-5 digits | 4-5 digits | **The Fortran's**, cut. Below 1.5e-4 of the conductivity. **OPEN 4.** |
| 15 | G-10 k NIST below 10 K, normal direction | NIST polynomial; "probably not accurate" below 10 K | NIST polynomial | quartic in T "from MATPRO", for ROXIE only | same | **The quartic**: it is what ROXIE runs with. -0.23 % at 10 K; negative below 0.07 K. |
| 16 | G-10 cv Fermilab above 300 K | range 1-300 K | polynomial at any T | 3.7245 T - 85.05 J/(kg K) | same | **The line**, which meets the polynomial to 1.3e-4. |
| 17 | Tables outside their range | - | - | helium, steel: linear extrapolation of the first or last interval; MATPRO tables: index 0, i.e. out of bounds | same | **End value held.** Below 1 K helium's extrapolation is unphysical; above 1000 K ROXIE divides by zero (two equal abscissae) or reads out of bounds. Inside the tables there is no difference. |
| 18 | MATPRO table, T exactly at the last point (1000 K) | - | - | reads one element past the end of the table | last interval | **Last interval** (the tree corrected this). |
| 19 | Lorenz number (not in the material file) | 2.45e-8 | - | - | 2.44e-8 in `roxieQUENCH.f90` | Not part of this module. |

### Present in the Fortran, absent from the note

Epoxy MATPRO (the note keeps CryoComp only), the heater steel (`cv_steel_fnal`), the two legacy tables, the
numerical coefficients of the CryoComp fits (G-10 cv and k, epoxy cv), of MATPRO's superconducting Nb-Ti form and
the helium table. For these there is one source of numbers, the Fortran (identical in the tree, the 2016 copy and,
where they exist, the 2011 files), and the tests can only check them for sanity and against the note's statements
("NIST more than 3 times CryoComp at 4 K", and so on).

### Naming

ROXIE's input calls the Knapp-Bader-Fisk fit of item 9 "Nb3Sn MATPRO"; the note calls it the "alternative fit" and
says MATPRO's own Nb3Sn data were left out. The registry keeps ROXIE's name, since that is what an input says.

## 5. What looks like a bug in the Fortran

By reading, not by running. None of these is reproduced here.

1. **Tree, Nb3Sn MATPRO above 400 K**: the constant 234.9325 J/(kg K) in place of 234.89 + 0.0425 T (item 11).
2. **Tree, all four superconductor functions**: `LOGICAL :: LSC = .FALSE.` in the declaration gives the variable
   the SAVE attribute. It is set to true for a conductor that has not quenched and never set back, so after the
   first such call EVERY later call takes the superconducting form below Tc0, quenched or not. The 2016 copy tests
   the quench time directly and does not have this.
3. **Tree, MATPRO tables**: `LININT` now declares its tables DOUBLE PRECISION, while `cpcumatpro` and
   `cpepoxymatpro` pass REAL tables and a REAL result; and `cpnbtimatpro` declares and fills `TH`, `CAL` but passes
   `ZTH`, `ZCAL`, which are undeclared (single-precision scalars by the implicit rule) and never set. The build
   passes `-fallow-argument-mismatch`, so this compiles. If it is as it reads, copper MATPRO above 10 K, epoxy
   MATPRO, and normal Nb-Ti MATPRO above 10 K return garbage in the current tree. The 2016 copy is consistent
   (REAL throughout). **OPEN 6: to be confirmed with a build.**
4. **Both, G-10 k NIST, parallel direction below 10 K**: the low-temperature coefficients are set in the normal
   branch only and used in both. ROXIE always asks for the normal direction, so it never shows. Here the parallel
   NIST polynomial is evaluated as it stands.
5. **Both, `rhocumatpro`**: declares `RH0273` (with a zero) and uses `RHO273`, which is therefore an implicit
   single-precision REAL. Harmless (1e-7).
6. **Both, `interpola`** (helium, steel, legacy): above the last distinct abscissa it divides by zero; below the
   first it extrapolates (item 17).
7. **2016 copy, `LININT`**: at T equal to the last abscissa it reads past the end of the table (item 18).
8. **Tree, `roxieQUENCH.f90`, `QUENCH_0D` and `gammaQ0D`**: the copper RESISTIVITY fit is chosen by
   `PROPS2(.,54)`, which is the `InsHeatCapa` column; `CuElecRes` is column 53. With G-10 Fermilab insulation
   (option 4) the 0D estimate reports the resistivity as undefined. The main quench routine (`rhocu`) is right.
9. **2011 files**: the two sign errors of items 7 and 8.

## 6. Against what the toolkit already had

Since 0.122.30 the three copper functions of the first rows are sources of the registry too (`NIST-CLAMPED`,
`NIST-RATIONAL` with the magnetoresistance of `copper.rho_cu`, `NIST-CONTINUED`; together
`cryo.COPPER_OF_THE_SHEETS`), and `thermal.Copper`, `OhmicT.copper` and `Stabilised` take a `source=`. The defaults
were left as they were in that release (DECISIONS D72). **Since 0.122.31 there is one default (D73):** k
`NIST-CLOSED-FORM`, rho `NIST-CONTINUED`, for sheets and strands alike; `COPPER_ROXIE` names what ROXIE's NIST
option is. **Since 0.122.35 the heat capacity is `NIST` for both (D74)**; until then `thermal.Copper` took
`NIST-CLAMPED` (the same from 4 to 300 K, linear in T below, held above), which stays a source by that name.

| Toolkit | `cryo` | Relation (tested) |
|---|---|---|
| `copper.cv_cu` | `cv_cu_nist` | the same coefficients (now one constant, `copper.CP_CU_NIST`); equal to round-off from 4 to 300 K. Outside, `cv_cu` clamps; `cv_cu_nist` follows the polynomial below 4 K and ROXIE's line above 300 K |
| `copper.rho_cu` | `rho_cu_nist` | the same formula with 4.498e-7 for ROXIE's 4.48e-7: equal below 25 K, up to 0.39 % lower above; in field equal to that where the Kohler polynomial is in range; different by design below it (items 2, 3) |
| `copper.k_cu_nist` | `k_cu_nist_b0` | DIFFERENT fits: NIST's rational fit at RRR 50-500 against the closed form of Monograph 177. Within 2.7 % from 5 to 300 K for RRR 50, 100, 300 |
| `thermal.Kapton()` | `cv_kapton_nist`, `k_kapton_nist` | the same NIST polynomials (constants now shared); `thermal` clamps k to 4-300 K and continues cv as T^3 below 4 K, `cryo` has CUDI's line for k below 4.3 K |
| `thermal.G10()` | `cv_g10_nist`, `k_g10_nist` | the same NIST polynomials; **density 1850 kg/m^3 there, 1948 here** (ROXIE: the CryoComp and Fermilab value). k equal from 10 K; below, `cryo` has ROXIE's quartic |
| `thermal.SS316()` | `cv_steel_fnal` | different sources (NIST fit, 7990 kg/m^3; Fermilab table, 7930) |

`copper.py` and `thermal.py` changed only in that these coefficient lists became named module constants.

## 7. OPEN, for the owner

1. **Default source for Nb-Ti and Nb3Sn**, where NIST has nothing. Chosen: CUDI for Nb-Ti, MATPRO (the
   Knapp-Bader-Fisk fit) for Nb3Sn, for the reasons in section 3. A judgement; a ROXIE input always names its own.
2. **4.48e-7 or 4.498e-7 in the NIST copper resistivity** (item 2). The Fortran was followed. If it is a typing
   slip in ROXIE, the toolkit's `copper.rho_cu` already has the published value.
3. **Which NIST resistivity the registry's default should be**: ROXIE's, with its step at 0.1 T, or the toolkit's
   continued one. ROXIE's was registered, so that a run on a ROXIE input uses ROXIE's data; a solver that
   differentiates rho in B will meet the step.
4. **Rule-Smith-Sparks coefficients** (item 14): the Fortran's 4-5 digits or the note's 8. 1.5e-4, so it only
   matters for a comparison to many digits.
5. **`superconducting`**: who sets it in the toolkit's quench model, and whether "below Tc0 and not yet quenched"
   (ROXIE) or "below Tc(B)" (the note; current sharing) is wanted. The functions take either: pass
   `superconducting = T < Tcs` and a large `Tc0` for the second.
6. **Bug 3 of section 5** needs a build to confirm. If confirmed, runs of the current ROXIE with MATPRO copper,
   MATPRO epoxy or MATPRO Nb-Ti are affected, and reference results from it must not be used for those options.
7. **The factor 6.05/5.6 in MATPRO's superconducting Nb-Ti form** is unexplained in every source (a rescaling
   between two densities, presumably). Kept as it is.
8. **Tables held at their ends** (item 17) rather than extrapolated as ROXIE does. It differs from ROXIE only for
   helium below 1 K and for anything above 1000 K.
