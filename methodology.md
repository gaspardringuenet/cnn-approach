# Methodology: spatially informed frequency-response distributions

## Objective

Discover and describe recurring acoustic frequency responses associated with
spatio-temporal features in an echogram, while allowing for the possibility that
some responses form continua rather than discrete groups.

For a pixel \(i\), define the response in dB relative to 38 kHz as

\[
R_i(f) = Sv_i(f) - Sv_i(38).
\]

Shoals, layers and patches can be spatially coherent despite substantial
pixel-to-pixel noise and gradual boundaries. Pooling all pixels without regard
to location may obscure this structure, producing an approximately unimodal
blob even when coherent regions have different response distributions. This is
a motivation for spatial analysis, not by itself evidence that distinct
response classes exist.

The target is **a distribution of responses associated with spatial features**,
not necessarily a single response per RFCM class. The analysis should be able
to report concentrated recurring regions of response space, diffuse regions
and gradients simultaneously. Acoustic response groups are not automatically
biological taxa.

## Main methodological risk

An RFCM model has a fixed number of classes and rewards both response
similarity and spatial cohesion. It can therefore produce coherent partitions
even when the underlying response field varies continuously. If dSv is used to
define objects, finding different dSv distributions between them is partly
built into the procedure. Spatial smoothing can also merge distinct features
or conceal real gradients.

Conversely, using spatial information is not a flaw: it is central to the
question. The goal is to determine which structure persists beyond the
assumptions of a particular segmentation, and at which spatial and response
scales. Independent segmentation baselines, held-out observations, realistic
simulations and sensitivity analyses are needed to distinguish a useful
spatial signal from structure imposed by the method.

## What the current implementation does

- The model takes two dSv channels and a validity mask; it can optionally also
  receive reference-channel Sv. The small CNN has a 5-by-5-pixel receptive
  field; the UNet uses a wider context.
- The RFCM distance loss always compares the two **raw dSv values**, even
  when reference Sv is supplied to the network. Inputs are normalized for the
  network, but the loss is not. Thus channel scale and noise affect the
  distance term. `--reference-input` alone does not explicitly reward
  intensity homogeneity.
- Centers are either global or calculated separately per patch. Global centers
  encourage shared prototypes. Patch centers allow local adaptation, but do
  not by themselves establish comparable survey-wide prototypes.
- The spatial term penalizes cross-cluster neighboring memberships, using
  powers of membership. Increasing its weight does not necessarily produce
  sharper objects: monitor diffuse or collapsed solutions as well as excessive
  smoothing.
- The training code currently randomly splits patches. Neighboring patches can
  appear in both training and validation. The saved prediction model provides
  membership maps; the separately trained loss and its global centers are not
  saved with that model. Whole-survey response summaries can instead be
  calculated from predictions and the original data.

Predictions use only the model's selected channels and return NaN where any of
them is invalid. The same predictions can subsequently be paired with other
available frequencies, subject to their own quality and availability masks.

## Recommended analysis

### 1. Prepare data and independent evaluation blocks

Check calibration, channel alignment, beam and resolution differences, noise,
attenuation and surface/bottom artifacts. Define and document quality masks,
including frequency-specific signal-to-noise criteria and how missing channels
are handled. A valid low-intensity signal should not be automatically equated
with noise.

Separate training, model selection and final evaluation by independent time
blocks, transects or surveys, with spatial/temporal buffers where appropriate.
Compute training normalization only from training blocks. Use held-out blocks
throughout model selection; reserve a final set for assessing the chosen
pipeline. Record availability and exclusions by frequency, depth and block:
complete-case analysis can favor specific conditions or object types.

### 2. Establish segmentations and controls

Run the current dSv RFCM over a range of seeds, cluster counts, fuzzifiers and
spatial weights. Compare global and patch centers and, where useful, the CNN
and UNet. Tune for spatial features and response preservation, not validation
loss alone.

Alongside it, construct at least one segmentation that does **not** use the
response under study. An Sv(38)-only spatial segmentation is a useful baseline:
it can highlight intensity structures without directly fitting dSv. It is not
fully independent of dSv, however, because the reference is shared and the
signals and their errors can be correlated. Intensity-only segmentation can
also merge different responses or split a gradient. Fixed spatial windows and
representative manual annotations, if available, offer additional baselines.

Optionally compare a joint intensity-and-dSv objective with explicit relative
weights. This requires changing the present loss. Using multifrequency Sv
instead of dSv does not remove circularity: the network or loss can recover
their differences. Holdout frequencies not used in segmentation provide a
useful additional check, but correlated channels make them only partially
independent.

### 3. Extract spatial units and within-unit distributions

From membership maps, define candidate cores and connected regions in the
two-dimensional ping-time-by-depth echogram. Respect time gaps and valid-data
boundaries; express size and neighborhood scales in physical units where
possible. Explore several membership thresholds and minimum sizes rather than
treating one cutoff as ground truth. Soft weights can retain information near
boundaries; overlapping soft objects require explicit accounting to avoid
counting the same signal multiple times.

For each candidate, retain its location, extent, depth, reference intensity,
valid frequencies and membership characteristics, as well as:

- A representative response vector and within-object response distribution,
  including spread and evidence of gradients or multiple modes.
- Measurement quality and an uncertainty estimate for its summary, accounting
  for spatial correlation rather than treating pixels as independent.
- Examples in the echogram and response space, including boundaries and
  low-membership areas.

Fuzzy memberships are relative model outputs, not calibrated probabilities of
object identity. High-membership filtering is a sensitivity analysis, not a
guarantee of purity. It can discard precisely the gradients of interest.
Thresholding can fragment long layers or merge nearby objects; examine
multi-scale regions and fixed windows as alternatives. Do not equate every
connected fragment with an independent biological event.

Use the same spatial support and weights across frequencies when comparing a
response vector where possible. If support differs, report it and evaluate the
resulting bias. Distinguish:

1. A weighted mean or median of pixel dSv values in dB, describing the
   distribution of pixel-level log ratios.
2. The difference in dB between weighted, **linear-scale** mean backscatter at
   each frequency and at 38 kHz, describing a ratio of aggregated backscatter.

These are different estimands and can differ substantially. State which is
used and compare them where scientifically relevant.

### 4. Describe the response distribution at multiple levels

Plot pixel-level, spatial-unit-level and within-unit response distributions.
The pixel-pooled distribution is a useful baseline, even if it is unimodal.
Inspect object responses jointly in the two-dSv plane and, when available, at
additional frequencies. Color or stratify by time block, depth, object
morphology, intensity, quality and within-object heterogeneity.

Compare distributions under different weighting schemes:

- **Equal unit:** each extracted unit contributes equally; this reduces
  domination by large regions but can overrepresent fragmented ones.
- **Area or backscatter weighted:** describes a different, pixel- or
  signal-dominated population and can be dominated by large layers.
- **Event or block balanced:** groups related fragments or balances independent
  sampling blocks to assess recurrence rather than repeated observations of
  one feature.

Report the unit and weighting for every result. An object average alone may
conceal a mixture or gradient, and a response mode may be driven by one large
event. Where useful, model the within-object distributions themselves rather
than clustering only their means.

### 5. Test for recurring concentrations and gradients

Start with response-space density visualizations and uncertainty, then compare
approaches rather than forcing every observation into a class:

- Density-based or hierarchical methods can identify concentrated regions at
  several scales and leave diffuse observations unassigned.
- Mixture models can describe concentrated components alongside a broad
  background, but a fitted component does not necessarily imply a separate
  density mode or biological class.
- Smooth density models, regression against spatial or environmental
  covariates, and low-dimensional continuous representations can describe
  gradients and overlapping structures.

Look for **local** evidence: a stable concentration in one part of response
space can coexist with a continuum elsewhere. Compare results across parameter
choices, segmentation methods and independent held-out blocks. Report
recurrence as the number and distribution of independent events or blocks
supporting a response, not the number of neighboring pixels.

Use block bootstrap or resampling at an appropriate event/transect/day level,
including re-extraction of objects when feasible, to quantify uncertainty and
stability. Quantile bands describe variation among observations; they are not
automatically confidence intervals for a representative curve. Match response
regions across runs before comparing them, and report unmatched or unstable
regions rather than forcing a match.

### 6. Challenge apparent structure

Use synthetic or simulated echograms that span plausible cases: spatially
coherent discrete responses, smooth spatial gradients, mixtures, and
combinations of these. Include realistic noise, spatial correlation, masking,
sampling and unequal object sizes. Run the complete pipeline on them to see
when it creates, misses, merges or splits response concentrations. Compare
with continuous null models that reflect plausible covariance and gradients;
a single Gaussian null is generally too restrictive.

As a diagnostic, compare against data with spatial relationships disrupted,
while preserving the joint multifrequency pixel distribution. This tests the
contribution of spatial organization, but is not automatically a valid
significance test: naive shuffling also destroys natural autocorrelation and
other structure. Tailor any formal null to the actual question.

Evaluate the ability to detect recurring groups of relevant size and
separation. A negative result means no robust structure was detected under
the studied conditions, not that the data contain no structure. Conversely,
spatial coherence and repeatability alone do not prove discrete biological
populations.

## RFCM fitting decisions to investigate

- **Relative loss scales:** compare the distance and spatial terms, not just
  their sum. Changing units, channel scaling or neighbor weights changes the
  meaning of the spatial coefficient. If adding intensity, specify its
  weighting and noise scale explicitly; do not assume normalizing network
  inputs normalizes the loss.
- **Number of classes and fuzzifier:** use a range of values. Fixed \(K\)
  creates partitions, not an estimate of the true number of response groups.
  Inspect membership distributions, effective class mass, prototype
  separation, fragmentation and the stability of downstream results.
- **Cohesion and resolution:** compare weak through strong spatial weights.
  Account for the different physical scales of ping and depth axes and for
  varying ping spacing. Strong cohesion may erase boundaries and gradients;
  weak cohesion may produce noisy fragments.
- **Center mode and context:** compare global and patch centers and network
  receptive fields. Patch-local centers are not necessarily globally
  interpretable; a wider receptive field can join context but can also blur
  small features.
- **Quality and sampling:** inspect performance across depths, intensity
  ranges, transects and missing-data patterns. Rare objects can be overwhelmed
  by abundant background in pixel-weighted training.

## Practical sequence and deliverables

1. Define quality masks, independent blocks and representative inspection
   examples. Establish the pixel-pooled response distribution.
2. Fit a small RFCM sensitivity grid and an intensity-only spatial baseline.
   Inspect both maps and response distributions on held-out blocks.
3. Extract spatial units at several scales; retain within-unit distributions
   and compare equal-unit, event-balanced and area-weighted summaries.
4. Evaluate local concentrations and gradients across independent blocks,
   segmentation choices and continuous alternatives; challenge them with
   simulations and suitable nulls.
5. Report response regions, diffuse areas, uncertainty, detection limits,
   excluded data and representative echogram examples. Preserve the
   distinction between acoustic patterns and biological interpretation.

The strongest outcome is not necessarily a single optimal clustering. It is a
reproducible characterization of **where spatially coherent response
concentrations exist, where they overlap or grade into one another, and how
those conclusions depend on scale and segmentation**.
