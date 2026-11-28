# From tape data to the critical surface in a magnet: the chain, its uncertainties, and a toolkit

Written 2026-11-28 with the owner, after the self-field work (`KC_SELF_FIELD.md`) and the comparison of the Senatore
and Pracht laws. **This is a plan. Nothing in it is built yet.** It sets out what a magnet design actually knows
about the conductor's critical current, where each piece of knowledge comes from, how uncertain each step is, and
what the toolkit should provide so that the whole chain runs as one calculation with its uncertainty.

## 1. The chain as it is today

What a design knows for sure is little. Each link adds uncertainty, and the links multiply.

| # | link | where it comes from | what is uncertain |
|---|---|---|---|
| 1 | Ic along each reel at 77 K, self field | producer's reel-to-reel data (TapeStar, magnetic, calibrated against transport on end samples): Ic_avg, Ic_min, drop-outs | the calibration (a few %); the length over which "min" is defined; what TapeStar's own field does to the value |
| 2 | lift factor, 77 K self field to (T, B) | producer statistics on short pieces (one FFJ set is in the private data folder, `producer_statistics/`, not citable) | **the largest single uncertainty.** The low-temperature, high-field Ic of a piece is only weakly correlated with its 77 K value: the spread at a given 77 K Ic is tens of per cent. It is not known whether these statistics refer to pieces, to Ic_min or to Ic_avg |
| 3 | how Ic varies along the length at low temperature | **no data**: there is no cold reel-to-reel measurement | whether the 77 K minima are where the low-temperature minima are; the correlation length of the lift factor along a reel (cm? m? the whole reel?) |
| 4 | dependence on B, T and angle (the "shape") | RRI database (FFJ recommends the 2021 SuperOx set as the average of its production); UNIGE and Tohoku measurements of recent tapes (Babouche et al.), only partly published | recent FFJ tapes do not match the RRI SuperOx sample; shape differs between producers and between batches |
| 5 | the fit and its extrapolation | our fits (Senatore type, Fleiter, Pracht) | 15 K to 4.2 K and 8 T to 20 T: tens of per cent from the law alone (`KC_SELF_FIELD.md`, and the hold-out numbers of `senatore.SenatoreFit`) |
| 6 | the self field of the measurement | the bridge model of `KC_SELF_FIELD.md` | settled for the RRI sets; 5-8 % at low field, more in the ab peak |
| 7 | the conductor in the winding | cable, strain, temperature margin, n-value | outside this document |

Sometimes, not always, a project gets low-temperature, high-field measurements of its own reels. Those are the most
valuable data in the chain: they measure link 2 for that reel or batch directly.

**What follows from the table.** At the design stage the only firm statement is "FFJ production on average follows
the RRI SuperOx shape and level". Every number at 4.2 K or 20 K and 20 T is a distribution, and the width of that
distribution is set by links 2 and 3, not by the fit (links 4-6). Effort spent making the fit 1 % better in the
measured range (the Pracht network) buys nothing at the operating point.

## 2. The synthesis: three layers, each from its own data

Write the critical sheet current of a piece of conductor at position x along a reel as

    Kc(B, theta, T; x) = level(reel) * f(x) * shape(B, theta, T; process)

- **shape**: the dependence on field, angle and temperature, normalised to 1 at a reference point (77 K self field,
  or a low-temperature reference). It is fitted jointly to every dataset of one process family: RRI (dense in angle and
  T up to 8 T, self-field corrected) together with UNIGE/Tohoku data on recent tapes (4.2-40 K up to 19-24 T). **Each
  sample in the joint fit gets its own scale factor, so only the shape is shared.** Points at 4.2 K and 19 T then sit
  in the fit, and 8-19 T becomes interpolation between data rather than extrapolation from one side. The law is
  Senatore-type: two ab-plane and up to two c-axis components, whose amplitudes and widths depend on B and T through
  a closed form in T (Pracht-style). The amplitudes follow Kim with a Kramer roll-off; the irreversibility field is
  Blatter-scaled in angle. That gives one surface, smooth in T, and the angular freedom that tapes with BZO columns
  or with an ultra-sharp ab peak need. Senatore's trends in his own fits (peak widths almost flat above 5 T, centres
  fixed) enter as priors, not as data.
- **level(reel)**: the reel's 77 K data (link 1) times a lift factor drawn from the producer's statistics (link 2).
  When a project has measured that reel or batch at low temperature, the measurement replaces the drawn lift factor.
  This is a Bayesian update: a cold measurement narrows the distribution strongly, while 77 K data narrow it only as
  far as the correlation in link 2 allows.
- **f(x)**: the variation along the reel. At 77 K it is measured (TapeStar). At low temperature it is modelled as the
  77 K profile times a random field in the lift factor with an assumed correlation length. Because link 3 has no
  data, the calculation is run at the two bounds: the lift factor constant over the reel, and the lift factor
  uncorrelated from piece to piece. The answer for the magnet lies between the two, and the gap between them is the
  value of a cold reel-to-reel measurement.

**Is the lift factor constant along a reel?** (The owner's question, 2026-11-28; unknown, and nothing in hand
settles it.) Local variations seen at 77 K come in two kinds that transfer differently to low temperature:
- *Cross-section defects*: missing width, cracks, particulates, thin spots. They remove the same fraction of
  current at every temperature and field, so the lift factor stays the same through them.
- *Defects that depress Tc or the links between grains*, for example oxygen deficiency. These cut Ic at 77 K far
  more than at 20 K (77 K is close to Tc), so the lift factor is locally HIGHER there. A 77 K drop-out then
  overstates the deficit at low temperature.

A third kind is invisible at 77 K: a stretch with a poor pinning landscape (fewer artificial or native pinning
particles, from drifting deposition conditions) but a good Tc. It carries normal 77 K self-field Ic and low Ic at
low temperature and high field. Within one reel this most likely varies slowly (one deposition run), on a scale of
metres to the whole reel, rather than from centimetre to centimetre.

The producer's correlation plot does NOT answer this. Its spread mixes reels, batches and years, so applying it
point by point along Ic(x, 77 K) treats the variation between reels as if it were variation along one reel. The
data that would separate the two:
- several pieces of ONE reel measured at both conditions; quality control often cuts both ends of a reel;
- the same plot with reel and batch identifiers, so the variance can be split into between batches, between reels
  and within a reel.

Default until then:
- the lift factor is constant per reel and drawn from the between-reel distribution, and the 77 K profile, drop-outs
  included, is carried over in full. This is conservative for the minimum (Tc-type drop-outs are less severe when
  cold);
- an optional slowly varying factor along the reel, with a stated correlation length and amplitude, stands for the
  third kind.

The toolkit should provide the variance decomposition as soon as data with identifiers exist.

**The output** is not one Ic but a distribution: a best guess (the median), and a band (for example the 5th and
95th percentile) at the operating point, for each reel and for the winding. The minimum over the winding governs
protection and margin; the average governs the screening currents and field quality. These two are different
statistics of the same distribution.

**What the self-field and fit work of this branch contributes**: links 4-6. The correction of the RRI data and the
joint shape fit are the pieces built first. The Pracht law's network is deferred indefinitely: its gain sits inside
the measured range.

**Validation** of the whole approach, by hiding data: fit the shape using only data at 20 K and above and up to 8 T,
then predict the 4.2 K and 19 T measurements of tapes that were not in the fit. Report the error as the shape's
extrapolation uncertainty, beside the spread of links 2 and 3.

## 3. The toolkit (`rebco_ai.conductor`, proposed)

The owner, 2026-11-28: "would be good if we could provide a toolkit for all this statistical behavior .. loading
tapestar data directly, different suppliers, etc". This is general and belongs here under D7 (it is the tool, not
an application). A project's reels and its procurement data stay in the project.

| module | what it does |
|---|---|
| `conductor.io` | Readers for producers' reel data: TapeStar files, and each supplier's own reel reports (FFJ, Fujikura, SuperPower, SST, SuperOx, SuNAM, ...). They return one common `Reel` object: position, Ic(77 K, sf), the producer's own Ic_avg and Ic_min with the length they are defined over, plus metadata (supplier, batch, width, substrate, stabiliser, date). Each reader is tested on a real file, which stays in the private data folder. |
| `conductor.reel` | Statistics of one reel and of a set of reels: distribution of Ic, drop-outs (depth, length, spacing), Ic_min over a given length, the correlation length of the 77 K profile. |
| `conductor.lift` | Lift-factor models from producer statistics: a distribution of L(T, B) given Ic(77 K), with its correlation with the 77 K value. Fitted to a table of paired measurements; the tables are private and are loaded from a path, never shipped. |
| `conductor.shape` | The joint shape fit of §2: several datasets, one scale factor per sample, priors. Builds on `materials.fitting` and on the self-field correction. |
| `conductor.ensemble` | Monte Carlo realisations: from a set of reels and a winding order, Kc per element of a model, drawn from level × f(x) × shape, at either correlation bound. Bayesian update when cold measurements of a reel exist. Output: per-element Kc fields to drive `em2d` and `em3d`, and summary statistics (median, percentiles, minimum over the winding). |

What the solvers need for `conductor.ensemble`: a Kc scale per element instead of one `s_T` per law. In `materials`
this is a law wrapper that multiplies by a per-element array; whether `Model2D` and `Model3D` can pass element
indices to a law is a question for the solver session.

## 4. Questions open

1. For the FFJ lift-factor statistics: are the points short pieces measured at both conditions, or reels' Ic_min
   or Ic_avg? Field angle and criterion at 20 K, 20 T? (Ask FFJ.)
2. Can we get the UNIGE and Tohoku data as tables (Senatore; the CERN MuCol co-authors)? They are the anchor at
   4.2 K and 19-24 T.
3. Sample TapeStar files and reel reports from each supplier, for the readers and their tests.
4. Is there any cold reel-to-reel measurement anywhere (even a few metres) to bound the correlation length of link 3?
5. Which statistic does a design quote: a percentile of the local Ic, or the minimum over the winding at a given
   probability?

## 5. Order of work (proposed)

1. Finish this branch: self-field correction of the RRI data, corrected fits, raw fits unchanged (step 2 of
   `KC_SELF_FIELD.md`). The Pracht family shrinks to its T-continuous structure, used inside the joint shape law.
2. Joint shape fit with a scale factor per sample: RRI FFJ and SuperOx (corrected) plus the published Babouche
   data already in `materials/data/babouche2026`. Hold-out validation as in §2.
3. `conductor.io` and `conductor.reel` as soon as sample files exist (question 3).
4. `conductor.lift` and `conductor.ensemble`, with the per-element Kc wrapper; the solver hook from the solver
   session.
