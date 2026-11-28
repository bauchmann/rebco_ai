# Self-field-corrected critical-current fits, and the Pracht law as a fit family

DECISIONS D26 and ROADMAP N8. Step 1 of the work on branch `kc-fitting`: the double counting quantified, and the
method proposed. Step 1 (sections a-c) was agreed by the owner on 2026-11-28 (DECISIONS D27) and step 2 is built; its results
are the last section.

## (a) How large the double counting is

The shipped fits (`senatore.superox`, `senatore.ffj`) are fits of the measured Ic per width against the APPLIED
field. Our solvers then add the sheet currents' own field before they evaluate Kc(B), so at low applied field the
self field counts twice. To size this, each dataset's sample is modelled as it was measured: a thin sheet the
width of the bridge, carrying transport current in the applied field, with the raw fit as its Kc(B, angle) and the
self field on. The model's Ic at the measurement criterion is then compared with the measured Ic.

**The bridges, from the datasets' `Description.txt`.** SuperOx SOX021: a 4 mm tape laser-patterned to a 1 mm × 5 mm
bridge. FFJ FDY003: patterned to 0.5 mm × 5 mm. Both are measured to the criterion 0.5 µV over a 5 mm tap spacing,
that is 1 µV/cm = 1e-4 V/m, which is our `sheet.EC`. Ic comes from a power-law fit V = V0 + V1 I + Vc (I/Ic)^n.
The datasets do not give the REBCO thickness, and a sheet model does not need it.
The angle is between the sample normal and the field: 0 means perpendicular to the tape, 90 parallel. The field
turns in the plane normal to the current, so the problem is 2D. Two choices keep this consistent with the raw fit:
`fitting.select` uses the SET angle and the set temperature, and so does this model.

**The model.** `em2d.Model2D` builds one sheet from -w/2 to w/2 along x: 200 elements, graded towards the edges
(grade 0.7). The law is `KcFromFit(fit, signed=True)` with face +1. The applied field is Bt = B sin(angle),
Bn = -B cos(angle), which gives the fitter's own surface angle, angle - 90 deg. In steady state at the criterion,
E_z is uniform and equal to Ec across the bridge. Then K(x) = Kc(B_app + B_self[K](x)) at every element, a fixed
point that does not depend on n. It is solved by damped Picard iteration with the model's own self-field operators
`Bxo`, `Byo`, which give the mean of the two faces, as `Model2D` and `Model3D` both use. All points of one
temperature are solved at once, to a relative change of 1e-10.

**Checks.**
- *Element count.* 50 / 200 / 800 elements change the ratio by under 1e-3 and 1e-4.
- *Against a transient run.* `Model2D.run` ramped the current to 1.1 Ic and read Ic where the group voltage
  crosses Ec, at three points (FFJ, 20 K; 0 T; 0.2 T perpendicular; 2 T parallel). A 100 s ramp gives Ic 0.27 %
  below the fixed point, and a 1000 s ramp 0.03 % below. The fixed point is the slow-ramp limit, as it should be.
- *Sign of the current.* Reversing it changes Ic by at most 8e-4: the tilted ab peak barely sees it.
- *Self field at Ic (FFJ, 20 K, 0 T).* 433 A in 0.5 mm, mu0 K/2 = 0.54 T, |Bn| = 1.09 T at the edge element.
  The current density at the centre of the bridge is 1.53x that at its edges. Pracht's FE map (slide 19) peaks
  at 1.15 T. SuperOx at 20 K: 0.69 T. At 77.5 K both are 0.06-0.07 T.

Ratios below, at 1e-3 resolution. Rows at 75-85 K and above 5 T are dominated by the fit's own residual there
(8-10 % rms): read tables (ii)-(iv), which remove it.

#### FFJ FDY003, 0.5 mm bridge

(i) Ic_bridge / Ic_measured, median over all angles

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.943 | 0.937 | 0.935 | 0.949 | 0.985 | 1.003 | 0.997 | 0.988 | 1.005 |
| 30 | 0.945 | 0.937 | 0.938 | 0.963 | 1.000 | 1.003 | 1.000 | 0.986 | 1.007 |
| 40 | 0.948 | 0.942 | 0.946 | 0.985 | 0.998 | 1.006 | 0.995 | 0.977 | 1.020 |
| 50 | 0.951 | 0.949 | 0.960 | 0.994 | 1.005 | 1.005 | 0.989 | 0.971 | 1.032 |
| 60 | 0.952 | 0.952 | 0.980 | 0.997 | 1.004 | 1.006 | 0.991 | 1.002 | 1.015 |
| 70 | 0.958 | 0.970 | 0.989 | 0.998 | 1.013 | 0.989 | 0.994 | 1.008 | 1.010 |
| 80 | 0.947 | 0.994 | 1.009 | 0.996 | 0.971 | 1.026 | 1.010 | (2.6) | 0.933 |

(ii) Ic_bridge / raw fit at the applied field (the double counting alone): field perpendicular (0/180 ± 2 deg)

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.931 | 0.935 | 0.947 | 0.981 | 1.001 | 1.001 | 1.000 | 1.000 | 0.999 |
| 30 | 0.933 | 0.940 | 0.956 | 0.992 | 1.002 | 1.000 | 1.000 | 1.000 | 0.999 |
| 40 | 0.939 | 0.949 | 0.968 | 1.001 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 |
| 50 | 0.944 | 0.959 | 0.982 | 1.003 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 60 | 0.944 | 0.970 | 0.995 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 70 | 0.939 | 0.990 | 1.002 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 80 | 0.903 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | – |

(iii) the same, field parallel (90 ± 0.5 deg)

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.928 | 0.919 | 0.916 | 0.923 | 0.929 | 0.933 | 0.945 | 0.951 | 0.965 |
| 30 | 0.929 | 0.920 | 0.919 | 0.929 | 0.930 | 0.944 | 0.947 | 0.948 | 0.970 |
| 40 | 0.936 | 0.929 | 0.932 | 0.944 | 0.952 | 0.941 | 0.952 | 0.985 | 0.997 |
| 50 | 0.942 | 0.941 | 0.951 | 0.966 | 0.970 | 0.989 | 1.001 | 1.002 | 1.001 |
| 60 | 0.929 | 0.928 | 0.948 | 0.983 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 |
| 70 | 0.928 | 0.935 | 0.962 | 0.994 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| 80 | 0.900 | 0.959 | 0.988 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

(iv) the same, smallest over all angles

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 20 | 0.928 | 0.919 | 0.916 | 0.923 | 0.929 | 0.931 | 0.942 | 0.929 | 0.898 |
| 30 | 0.929 | 0.920 | 0.919 | 0.928 | 0.928 | 0.940 | 0.936 | 0.906 | 0.899 |
| 40 | 0.936 | 0.929 | 0.932 | 0.943 | 0.947 | 0.916 | 0.882 | 0.902 | 0.947 |
| 50 | 0.941 | 0.941 | 0.950 | 0.962 | 0.960 | 0.938 | 0.954 | 0.980 | 0.992 |
| 60 | 0.923 | 0.921 | 0.938 | 0.968 | 0.991 | 0.998 | 0.999 | 1.000 | 1.000 |
| 70 | 0.928 | 0.935 | 0.959 | 0.986 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 |
| 80 | 0.890 | 0.953 | 0.983 | 0.998 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

#### SuperOx SOX021, 1 mm bridge

(i) Ic_bridge / Ic_measured, median over all angles

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.932 | 0.932 | 0.936 | 0.962 | 1.000 | 0.999 | 1.001 | 1.002 | 1.000 |
| 20 | 0.931 | 0.932 | 0.937 | 0.969 | 0.997 | 1.001 | 1.007 | 1.004 | 0.998 |
| 30 | 0.929 | 0.932 | 0.943 | 0.982 | 0.993 | 1.007 | 1.012 | 1.003 | 1.003 |
| 40 | 0.926 | 0.934 | 0.948 | 0.987 | 0.999 | 1.009 | 1.009 | 0.998 | 1.005 |
| 50 | 0.925 | 0.944 | 0.964 | 0.995 | 1.005 | 1.007 | 1.001 | 0.987 | 1.021 |
| 60 | 0.927 | 0.962 | 0.983 | 0.999 | 1.005 | 1.008 | 1.000 | 0.986 | 1.027 |
| 70 | 0.918 | 0.978 | 0.996 | 1.000 | 0.995 | 1.003 | 0.995 | 0.999 | 1.013 |
| 80 | 0.904 | 0.999 | 0.992 | 1.007 | 1.000 | 0.960 | 1.069 | (1.5) | – |

(ii) Ic_bridge / raw fit, field perpendicular

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.926 | 0.936 | 0.955 | 0.991 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 |
| 20 | 0.925 | 0.936 | 0.957 | 0.994 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 |
| 30 | 0.926 | 0.942 | 0.967 | 1.000 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 |
| 40 | 0.927 | 0.951 | 0.981 | 1.002 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 50 | 0.927 | 0.966 | 0.996 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 60 | 0.932 | 0.985 | 1.002 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 70 | 0.933 | 0.999 | 1.001 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 80 | 0.913 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | – |

(iii) the same, field parallel

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.934 | 0.929 | 0.929 | 0.940 | 0.940 | 0.952 | 0.964 | 0.969 | 0.965 |
| 20 | 0.932 | 0.927 | 0.928 | 0.939 | 0.939 | 0.956 | 0.968 | 0.973 | 0.973 |
| 30 | 0.930 | 0.927 | 0.933 | 0.943 | 0.952 | 0.977 | 0.986 | 0.991 | 0.992 |
| 40 | 0.930 | 0.933 | 0.944 | 0.961 | 0.984 | 1.005 | 1.007 | 1.003 | 1.000 |
| 50 | 0.934 | 0.946 | 0.964 | 0.991 | 1.005 | 1.006 | 1.003 | 1.001 | 1.000 |
| 60 | 0.946 | 0.973 | 0.993 | 1.002 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 70 | 0.937 | 0.984 | 0.996 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| 80 | 0.916 | 0.990 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | – |

(iv) the same, smallest over all angles

| T (K) | 0 T | 0.1 T | 0.2 T | 0.5 T | 1 T | 2 T | 3 T | 5 T | 8 T |
|---|---|---|---|---|---|---|---|---|---|
| 15 | 0.907 | 0.901 | 0.902 | 0.917 | 0.921 | 0.936 | 0.946 | 0.943 | 0.928 |
| 20 | 0.905 | 0.899 | 0.901 | 0.915 | 0.916 | 0.936 | 0.942 | 0.939 | 0.929 |
| 30 | 0.905 | 0.901 | 0.906 | 0.913 | 0.916 | 0.931 | 0.924 | 0.938 | 0.944 |
| 40 | 0.912 | 0.912 | 0.920 | 0.923 | 0.930 | 0.915 | 0.908 | 0.958 | 0.978 |
| 50 | 0.913 | 0.918 | 0.928 | 0.940 | 0.948 | 0.955 | 0.962 | 0.989 | 0.998 |
| 60 | 0.888 | 0.903 | 0.925 | 0.972 | 0.993 | 0.999 | 1.000 | 1.000 | 1.000 |
| 70 | 0.895 | 0.940 | 0.966 | 0.994 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 |
| 80 | 0.866 | 0.967 | 0.992 | 0.999 | 1.000 | 1.000 | 1.000 | 1.000 | – |

Over all points (20-85 K for FFJ, 15-85 K for SuperOx), the bridge with the raw fit misses the measured Ic by a median of
4.95 % for FFJ and 5.09 % for SuperOx. The 95th percentile is 11.6 % and 10.8 %. The raw fit against the same data
at the applied field: median 1.35 % and 1.53 %.

**What the numbers say.**
1. **At low field the self field is counted twice, and it costs 5-8 % of Ic.** At zero applied field the model's
   Ic is 0.93-0.95 of the measurement at every temperature. The tables say Ic, not Kc. Kc is a local quantity,
   and the corrected law has to lift it by much more than 1/0.93 where the local field is small (see (b)).
2. **In perpendicular field it is gone from 0.5 T at 20 K and from 0.1-0.2 T at 60-70 K**, as the brief expected.
3. **In the ab peak it does not go away at high field.** At 20-40 K the bridge with the raw fit is 3-8 % low at
   5-8 T in parallel field, and up to 12 % low on the flanks of the peak (table iv). The cause is the normal
   component of the self field. It is up to ±0.5-1 T at the edges at 20 K and tilts the local field out of a
   sharp peak: 3-4 deg at 8 T against a fitted width of 2-3 deg. The measured peak is therefore the material's
   peak smeared by the self field, and the raw fit has learned the smeared one. A corrected fit will have a
   sharper and higher ab peak. **The brief's validation "above about 1 T corrected and raw agree" holds only
   outside the ab peak.** I propose to test it in that form (see (b)).
4. The FFJ edge field at Ic (1.09 T) matches the top of Pracht's FE colour scale (1.15 T).

## (b) The correction: proposal

**What is fitted.** For each dataset, the local sheet law Kc(B, angle, T) such that the thin-sheet bridge model
above, run at the measurement's criterion, reproduces the measured Ic. The law stays in the same family and has
the same parameters as the raw fit. Only the data it is fitted to change.

**This is not a pointwise deconvolution: the inverse problem is ill-posed below the self-field scale.** At 20 K,
in perpendicular field, I tried a free correction factor at 16 field nodes (0-8 T), updated multiplicatively.
It oscillates between neighbouring nodes by factors 1.0-2.3 below 0.2 T and does not converge. A bridge at an
applied field of 0-0.2 T sees local fields of 0-1.1 T, so those Ic values are nearly the same average, and they
do not pin Kc at any single local field. A smooth monotone form fitted through the bridge model is well posed.
The test case was Kc = A (1 + sqrt(B^2 + Bsf^2)/B0)^-alpha, which is the field dependence of a Senatore component:

| perpendicular field | raw: Bsf | through the bridge: Bsf | corrected/raw Kc at local B = 0 | 0.1 T | 0.5 T | 1 T |
|---|---|---|---|---|---|---|
| FFJ 20 K | 0.476 T | 1e-4 T (at its bound) | **1.354** | 1.204 | 1.015 | 0.993 |
| FFJ 50 K | 0.148 T | 1e-4 T | 1.296 | 1.065 | 0.993 | 0.997 |
| SuperOx 20 K | 0.317 T | 0.065 T | 1.269 | 1.168 | 0.997 | 0.994 |
| SuperOx 50 K | 0.070 T | 1e-4 T | 1.285 | 1.052 | 0.995 | 0.992 |

Both fits reproduce their targets to 0.2-1.3 % rms, and each took 10-20 evaluations of the bridge. **Pracht's ×1.34
at B → 0 and 20 K (slide 19) is reproduced: ×1.35 here.** At 0.1, 0.5 and 1 T their curve reads about 1.23, 1.01
and 1.00; ours gives 1.20, 1.02 and 0.99. The raw fit's `Bsf` (0.48 T at 20 K) is in effect the bridge's own self
field. Through the bridge model it falls to its floor, because the physics now accounts for it. The lift at zero
local field rests on the form's continuation below the self field: the data cannot fix it there, and the
corrected fit file will say so.

**How the inverse problem is solved (recommended: correction factors on the data, family-independent).**
1. Fit the law to the measured data with the existing fitter. This is the raw fit.
2. For every data point, compute f = law(B_app, angle) × w / Ic_bridge(law, B_app, angle). Each factor comes from
   the model alone: the law at the applied field against the same law in the bridge.
3. Refit the law to Ic_meas × f, warm-started from the previous fit.
4. Repeat until f changes by less than 1e-3. Then check by the forward round trip.

At convergence the law in the bridge reproduces the measured Ic, to the fit's own residual. Putting the factor on
the MEASURED data, not on the previous iterate, keeps the fit residual from piling up (at 75-85 K it is 8-10 %).
This is what Pracht did: an FE factor applied to the measured Ic. The factors f are stored per point as a
"corrected dataset" (one float per row, beside the RRI file, CC BY 4.0 derivative), so the Fleiter and Pracht
families fit the SAME corrected data and need no correction of their own.

*Fallback, only if the iteration stalls in the ab peak:* direct least squares on ln(Ic_bridge(p)/Ic_meas),
with the Jacobian by implicit differentiation of the fixed point. That is one Ne × Ne solve per point, Ne ≈ 60,
so a Jacobian costs about as much as one forward evaluation.

**Cost.** One forward evaluation of a whole dataset (17 500 points, 200 elements, cold start) took 2.5-4 min on
one core of the Mac. With 60 elements (still within 1e-3, see the element check above) and a warm start it should
be under 1 min. The raw fit takes 22 s. Five to ten outer iterations come to under an hour per dataset, run as a
background job. lxplus is not needed.

**What is assumed about the bridge.** These choices are stated in the file and in the docstring:
- *A thin sheet, uniform across its width.* Laser damage at the edges is ignored, and so is the length (5 mm taps
  on a 25 mm sample, 2D).
- *Only the REBCO carries current at the criterion.* The stabiliser's share is RRI's linear V1 term. The
  substrate is non-magnetic.
- *Set temperature and set angle,* as in the raw fit. Self-heating is ignored.
- *The field is the mean of the sheet's two faces,* as in both our solvers. This is the one real choice, put to
  the owner below. In the film, the tangential self field runs from -mu0 K/2 to +mu0 K/2 across the thickness
  (±0.54 T at 20 K for FFJ). A thin sheet does not resolve that, and neither do our solvers. The corrected law is
  therefore "the sheet law that reproduces the measurement in OUR sheet solvers". It is not the film's local
  Jc(B). Pracht's FE resolves the thickness (slide 19). Their ×1.34 agrees with our ×1.35, so at 20 K
  perpendicular the difference is small. It has not been checked in the ab peak.

**Angle convention and the asymmetric ab peak.** These are unchanged. The bridge uses `signed=True` and face +1,
and the data's angle maps to the fitter's surface angle (angle - 90 deg). A flat single sheet's averaged self field
is purely NORMAL, so it shifts the local signed angle and |B| point by point, and the tilt parameters (th_inf,
dth, d2) are refitted with the rest. Current sign: 8e-4 at most. The corrected fit is evaluated exactly as the raw
one is (`sigma_c_surface`, `f2f`, `signed`).

**The n-value.** A bridge's n is not the local n. With a uniform n_local, the ratio n_bridge/n_local does not
depend on n (checked at n = 20 and 40). It is 1.10-1.14 at zero field and 1.00 above 0.5 T in perpendicular
field. In the ab peak it is 0.99-1.12 at 2 T and 20-50 K. That is a systematic shift of the size of the
n fit's own rms (14 %). Proposal: correct the n data explicitly, n_local = n_meas / rho(B, angle, T), with rho
from the bridge model and the corrected Kc. Then refit the n model with the corrected local Kc as its argument.
No iteration is needed, because rho does not depend on n.

**Validation (the reference tests).**
1. *Round trip.* The corrected fit put back into the bridge model reproduces the measured Ic. The median and 95th
   percentile of |Ic_bridge/Ic_meas - 1| must be within 10 % (relative) of the raw fit's against the data at the
   applied field (now 1.35 % and 11.6 % for FFJ). This runs per dataset, on a subsample of points in the unit
   tests and in full in the reference tests.
2. *Agreement at high field outside the ab peak.* Corrected and raw within the fit residual (the raw fit's rms per
   temperature) for |B| ≥ 1 T and |angle - 90| ≥ 15 deg at T ≤ 70 K. In the peak window the round trip is the
   arbiter, and the test states the size of the difference rather than asserting it is zero.
3. *The raw fits unchanged bit for bit.* SHA256 of the shipped files, plus `SenatoreFit` values at fixed points
   compared with `==` on purpose: this is a no-change test, not a tolerance.
4. *The bridge model itself.* The fixed point against `Model2D.run` on a slow ramp, to 1e-3.

**What the fit file and `info()` record.** A key `"kind"`: `"raw"` or `"self_field_corrected"`. A file without
the key is raw, so the shipped raw files keep their bytes. A corrected file also records a `"correction"` entry:
model (`em2d` thin sheet, mean of the two faces), bridge width, element count, criterion (1e-4 V/m), angle and
temperature source (set values), outer iterations, the largest and median factor f per temperature, the
round-trip residuals, the package version and the date. `SenatoreFit.info()` reports the kind and the correction
summary. `KcFromFit.info()` passes it on, so every run report shows it.

**The user's choice, without a default.**
- `fitting.fit_ic(data, ..., self_field=...)` and `fit_n` gain a keyword-only argument with no default.
  `self_field="raw"` fits as today. `self_field="corrected"` needs `bridge=fitting.Bridge(width=..., Ec=1e-4)`.
  `rri.BRIDGES` holds the two datasets' geometry from their descriptions.
- Omitting the argument raises a TypeError that explains the choice. The existing calls in tests and examples
  then say `self_field="raw"`, and their results do not change.
- New files: `superox_13708690_sf_ic.json`, `ffj_23536374_sf_ic.json` and `ffj_23536374_sf_n.json`.

**A mismatch warning.** A raw fit in a model with the self field on, or a corrected fit with it off, gives one
warning per model, in a category of its own (`materials.SelfFieldMismatchWarning`) that a user can filter. In
`materials/` this is a helper `sheet.self_field_check(law, self_field_on)` that returns the message or None. The
call sits in `Model2D.__init__` (self field on unless `field_ops=False`) and `Model3D.__init__` (`self.self_field`).
Each is one line outside `materials/`, so it is left to the solver session.

## (c) The Pracht law as a fit family: proposal

**What the slides give** (slide 17, the analytic law; 18, the PIML; 19, the correction):

    Jc(T, B, theta) = [J1 + J2] (1 - b)^q(t),   t = T/Tc,   b = B eps(theta) / Birr(T)
    J_i = Jc0_i(t, theta) (1 + B / B0_i(t, theta))^(-alpha_i(t, theta))
    Jc0_i = 10^A_i(theta) (1 - t^a_i(theta))^g_i(theta)
    B0_i  = Bfl_i(theta) + Bb_i(theta) (1 - t^m_i(theta))^s_i(theta)
    alpha_i = aH_i(theta) + (aL_i(theta) - aH_i(theta)) / (1 + exp((t - tA_i(theta)) / wA_i(theta)))
    q(t) = q_lo + dq / (1 + exp(-(t - t_q)/w_q)),  eps = sqrt(cos^2 theta + sin^2 theta / gamma^2),
    Birr(T) = Birr0 (1 - t)^s_irr

Each of the 11 coefficients per component is a combination of four angular functions, [1, cos 2 theta, K_ab,
K_c], inside a stated range [min, max]. That gives 84 numbers in the table, plus the ab-kernel width (9.56 deg),
its skew (-0.727), the ab-peak offset (94.3 deg) and the c-axis kernel width (25 deg): 88 fitted. Tc, Birr0, s_irr,
gamma and the q constants are frozen.

**What the slides do NOT give:**
- the shape of the kernels K_ab and K_c (Gaussian, Lorentzian, in angle or in tan),
- how the skew "warps the coordinate",
- the kernels' normalisation,
- the map from the combination onto [min, max],
- the unit of Jc and the thickness behind it.

**Can the 88 published FFJ numbers be used? Not as they stand.** I tested the most natural reading: a sigmoid onto
[min, max], with three kernel shapes (Lorentzian in angle, Gaussian, Lorentzian in tan) and three skew warps. On
the measured data at 1-8 T and 20-70 K, outside most of the self-field range, only the scale was fitted.
- *The scale is right.* Jc comes out in A/mm², and the ratio 51-54 A/mm² per A/cm means a REBCO layer of about
  1.9 µm, consistent with slide 19's 450 kA/mm².
- *The angular law is not.* The best reading has a median deviation of 7 % and a 95th percentile of 63 %. The
  talk claims 1.43 % and 4.9 % against corrected data, which differ from raw data by little there.
- At 45 deg, where Gaussian kernels vanish, the field slope from 1 to 8 T is wrong by 30 %, so the kernels matter
  even there.

**Recommendation:** do NOT ship the slide's numbers as a named fit now. Ask STEAM for the definitions (or the
manuscript) and a licence statement. Once they arrive, `pracht.ffj_steam2026()` is a constructor and a test
against values they compute.

**What I propose instead.**
- *The class.* `materials/pracht.py`, class `PrachtFit`, with the interface of `SenatoreFit`, so that `KcFromFit`
  takes it unchanged: `ic(B, th_surf_deg)` in A/cm, `sigma_c`, `sigma_c_surface`, `sigma_c_signed`, `n_from_sigma`,
  `params`/`info`, with the citation (D. Pracht et al., ASC 2026, 2MOr2B-07) under D6.
- *Our own choices for the missing pieces,* stated in the module as ours: a sigmoid onto the slide's ranges,
  Lorentzian kernels in the wrapped angle (the best of the nine readings), and a skew of our own definition.
- *Fitted in Ic/w, not Jc,* so no thickness enters.
- *It has no n,* and neither does theirs. The class takes our n model's coefficients from a separate fit, as
  `SenatoreFit` does.
- *The fitter.* `fitting.fit_pracht(data, self_field=...)`, ONE global least squares over all temperatures, since
  the law is closed in T. That is 88 parameters and 17 500 points, a Jacobian of 1.5 M entries: minutes.
- *Fitted four ways:* FFJ and SuperOx, raw and corrected, the corrected fits on the shared corrected data.
- *Reported in the talk's measures* (median and 95th percentile of the relative error per dataset, 20-80 K, 0-8 T):
  Senatore raw and corrected, Pracht raw and corrected. Corrected fits are reported both against the corrected
  data (comparable with the talk) and by the round trip against the measured Ic (the honest one).

**What can and cannot be reproduced of their numbers.** The analytic law's level (1.43 % median, 4.9 % 95th)
should be reachable with our choices: ours per temperature is already 1.28 % / 9.7 % on raw data. Their network
level (0.34 % / 0.6 %) cannot be reached, because its weights are not published.

**A bounded correction of our own on top?** Not now. Their network is 5 221 parameters to move the 95th percentile
from 4.9 % to 0.6 %. Our tail is at 65-80 K, where the data are near the irreversibility line and the bridge
model's assumptions are weakest. If wanted later, a tensor-product spline r(B, angle, T) with |r| ≤ 0.25 through
tanh (a few hundred coefficients, fitted to the residuals, reported separately) would do the same job without a
network.

## Decisions asked of the owner

1. **The field the correction uses:** mean of the two faces, consistent with our sheet solvers (recommended). The
   alternative resolves the film thickness, which is closer to the film's local Jc but inconsistent with every
   solver we have.
2. **The method:** correction factors on the data, iterated and shared by all families (recommended). The
   alternative is the direct forward least squares per family.
3. **The validation criterion:** "corrected = raw above 1 T" applies OUTSIDE the ab peak (|angle - 90| ≥ 15 deg).
   In the peak the round trip decides, because the self field smears the peak at every field we have data for.
4. **The shipped constructors:** `superox(T)` and `ffj(T)` keep the raw fit as their default and gain
   `self_field="raw" | "corrected"`, so that no existing result changes. The other option is to make the choice
   mandatory there too, which would change every caller.
5. **The 88 slide numbers:** not shipped until STEAM provides the kernel and map definitions; `PrachtFit` uses
   our stated choices. Ask STEAM?
6. **The bounded correction:** not proposed now.

## Results of step 2 (built 2026-11-28)

**Method as built.** It is the method of (b), with two changes found on the way:
- *The stopping rule is on the bridge Ic, the observable, not on the factors.* The factors keep drifting slowly in
  the two directions the data do not fix: Kc at zero local field, and the sharpness of the ab peak.
- *It uses the 99.5th percentile of rows at T <= 70 K.* Single rows near the irreversibility line jump between
  iterations.

Neither dataset reached 3e-4 within 30 iterations (6e-4 and 1.9e-3 at the cap); the files say so. Each correction
took 10-17 min on one core.

**The talk's measures**: median and 95th percentile of |model/data - 1| per dataset. "Round trip" is the law in the
measured bridge against the MEASURED Ic. For a corrected Senatore fit it equals "against its data" by construction,
at convergence.

| FFJ 23536374 | 20-85 K | 20-80 K (the talk's range) | round trip, 20-80 K |
|---|---|---|---|
| Senatore raw, against measured | 1.33 % / 10.4 % | 1.28 % / 9.7 % | – |
| Senatore corrected, against corrected | 0.55 % / 9.8 % | 0.50 % / 9.4 % | 0.49 % / 9.4 % |
| Pracht (ours) raw | 2.59 % / 7.4 % | 2.51 % / 6.8 % | – |
| Pracht (ours) corrected | 2.55 % / 8.0 % | 2.48 % / 7.2 % | 2.12 % / 6.2 % |
| *talk: analytic law, against corrected* | | *1.43 % / 4.9 %* | |
| *talk: with network* | | *0.34 % / 0.6 %* | |

| SuperOx 13708690 | 15-85 K | 20-80 K | round trip, 20-80 K |
|---|---|---|---|
| Senatore raw | 1.50 % / 9.0 % | 1.52 % / 8.6 % | – |
| Senatore corrected | 1.01 % / 9.1 % | 1.06 % / 8.8 % | 1.10 % / 8.8 % |
| Pracht (ours) raw | 2.34 % / 8.8 % | 2.25 % / 8.1 % | – |
| Pracht (ours) corrected | 1.82 % / 8.6 % | 1.77 % / 7.8 % | 1.55 % / 6.0 % |

- **The correction improves the Senatore median by a factor 1.5-2.6.** The raw fits had to absorb the self field
  through their `Bsf` term and could not.
- **Our Pracht form has a better tail than Senatore** (7-8 % against 9-10 %) **and a worse median** (1.8-2.6 %
  against 0.5-1.1 %). The talk's analytic law (1.43 % / 4.9 %) is better than our version of the same form in both
  measures. The difference must lie in the unpublished kernels and map, or in their fit. Our fits stop at a local
  minimum: restarts from the solution and from the slide's numbers end at the same place.
- In the corrected Pracht fits the c-axis kernel width (FFJ) and one temperature coefficient are at their bounds,
  as in the talk (w_c at its bound).

**Correction factors**, per row (Ic_local / Ic_measured):
- *Zero field:* 1.12-1.20 (FFJ) and 1.32-1.44 (SuperOx).
- *Above 1 T in field normal component, off the peak:* 1.000; 98 % of points within ±0.6 %.
- *In the ab peak above 1 T:* the 99th percentile is 1.12-1.24.
- *n ratio, bridge over local:* median 1.2-1.3 at zero field, extremes 0.8-2.2.

**Loss**, corrected over raw, second cycle at 50 Hz (`examples/self_field_fit_loss_report.py`, run reports in
`runs/`):

| case | raw | corrected | ratio |
|---|---|---|---|
| 4 mm strip, 77.5 K, 100 A transport | 0.1736 mJ/m | 0.1645 mJ/m | 0.947 |
| 10 insulated 4 mm tapes, 0.2 mm apart, 20 K, 0.2 T perpendicular | 24.84 mJ/m | 23.83 mJ/m | 0.959 |

## How the numbers were made

These are scratch scripts, not package code. They are kept outside the repository with the per-point results
(`r_<dataset>.npy`: T, B, angle, Ic measured, Ic of the raw fit at the applied field, Ic of the bridge). The
folder is the session notes, `kc-fitting-step1/`. `bridge.py` holds the fixed point. The other scripts are the
element check (`conv.py`), the transient ramp (`ramp.py`), the self field (`sf.py`), the free and parametric
inversions (`inv1d.py`, `inv1dp.py`), n (`nbridge.py`) and the readings of slide 17 (`pracht45.py`, `pracht_k.py`).
Step 2 turns `bridge.py` into tested package code.
