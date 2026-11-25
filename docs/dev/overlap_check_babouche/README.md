# Overlap check: can the Babouche et al. FFJ/SuperOx tape constrain the RRI fits outside their data?

2026-11-25. Background: DECISIONS D12. The RRI fits (`senatore.superox`, `senatore.ffj`) have data at 15/20-85 K
and 0-8 T. Babouche et al., Supercond. Sci. Technol. 39 085021 (2026), doi:10.1088/1361-6668/ae940e (CC BY 4.0),
measured a tape of the same manufacturer family (FFJ/SuperOx #3155) at 4.2, 20 and 40 K up to 19 T. The idea
is to keep the RRI-fitted parameters and borrow the behaviour below 15 K and above 8 T from that tape. Before
borrowing, the two must agree where both have data: 20 and 40 K, 2-8 T.

## Data

`ffj3155_fig1_digitised.json`: full-width Ic (A) of tape #3155 from the paper's fig. 1, right column, read off
a 600 dpi render by marker colour and position: `{T: {angle from the surface: [[B, Ic, marker height px], ...]}}`.
Checks against numbers the paper states in its text and table 1: 1178 A read against 1160 A (4.2 K, 19 T, 0 deg),
121 against 120 A (20 K, 19 T, 90 deg), 148 against 150 A (40 K, 19 T, 0 deg). Reading error 1-2 %. Markers that
hide each other were skipped (7.5 deg at 40 K above 11 T, a few 80 deg points).

## Result

Compared as Ic / Ic(77 K, self field), the paper's tape with 169 A, at the five angles of the paper and
B = 2, 4, 6, 7, 8 T. RRI values are the mean of the two mirror orientations.

| | against RRI FFJ (FDY003) | against RRI SuperOx (SOX021) |
|---|---|---|
| Level: lift of #3155 / lift of the RRI tape | 0.32-0.67 | 0.60-1.00 |
| ... and its dependence on angle | 0.37 at 90 deg, 0.50-0.62 at 0 deg | 0.70 at 90 deg, 0.69-0.99 near 0 deg |
| Field shape 2-8 T at fixed angle and T (ratio normalised at 4 T) | rms 7.7 %, range 0.83-1.17 | rms 7.2 %, range 0.78-1.11 |
| ... near perpendicular field (80, 90 deg) at 20 K | 0.96-1.06 | 0.98-1.03 |
| ... in the ab plane (0 deg), 4 T -> 8 T | -16 % | -22 % |
| Temperature ratio Ic(40 K) / Ic(20 K), paper / RRI | mean 1.00, range 0.88-1.13 | mean 0.95, range 0.82-1.14 |

## Reading

- The tapes are NOT the same conductor. The level and the anisotropy differ by up to a factor 2-3 from FDY003
  (the database's 'best ever' tape) and by up to 40 % from SOX021. Neither the level nor the angular shape can
  be borrowed.
- What does transfer is the dependence on B and on T at a fixed angle: to about 8 % rms over a factor 4 in field,
  and without bias over a factor 2 in temperature (mean 1.00 and 0.95), with a spread of +-12 to 18 %.
- Compare with what the unconstrained extrapolation does (hide-and-predict on the RRI data): biased HIGH by 4 %
  over 10 K and 7-8 % over 15 K on average, single points +50 to +60 %; in field -17 to -22 % at 20-40 K
  from 3 to 8 T. So a constraint from this tape would remove the bias and the outliers and leave a random
  error of roughly 10-15 %. It would not reach the 1-5 % of the fit inside its data.
- SOX021 is the closer relative of #3155 than FDY003.

Not built yet: the constrained fit itself (the paper's points entered as ratios to their own 20 K values at
the same field and angle). To be agreed first.
