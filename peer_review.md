# Peer Review: A Hybrid Light Curve Inversion Pipeline for Asteroid Shape Modeling

**Reviewer:** Automated Peer Reviewer (Nature/NeurIPS standard)
**Date:** 2026-02-07
**Paper:** research_paper.tex / research_paper.pdf (16 pages)

---

## Criterion Scores

| # | Criterion | Score (1-5) | Summary |
|---|-----------|:-----------:|---------|
| 1 | Completeness | **4** | All required sections present; strong structure |
| 2 | Technical Rigor | **3** | Equations correct but validation on synthetic-only data is a fundamental weakness |
| 3 | Results Integrity | **3** | Figures/tables match data files; however, several claims are overstated relative to actual performance |
| 4 | Citation Quality | **4** | 20 real BibTeX entries, properly cited throughout, bibliography compiles |
| 5 | Compilation | **4** | PDF compiles cleanly (16 pages), only minor float placement warnings |
| 6 | Writing Quality | **4** | Professional academic tone, logical flow, clear argumentation |
| 7 | Figure Quality | **2** | Figures are functional but fall short of publication quality |

**Overall Score: 3.4/5**

---

## Overall Verdict: REVISE

---

## Detailed Review

### 1. Completeness (4/5)

**Strengths:**
- All required sections present: Abstract, Introduction, Related Work, Background & Preliminaries, Method, Experimental Setup, Results, Discussion, Conclusion, References.
- Notation table (Table 1) is a helpful addition.
- Two formal algorithm pseudocodes (Algorithms 1 and 2) enhance reproducibility.
- Pipeline architecture diagram (Figure 1) rendered as a clean TikZ diagram is commendable.

**Weaknesses:**
- No dedicated "Threats to Validity" subsection, though limitations are partially covered in Discussion Section 7.4.
- The paper lacks an explicit "Contributions" section header; contributions are embedded in the Introduction paragraph. This is acceptable but could be clearer.

### 2. Technical Rigor (3/5)

**Strengths:**
- The mathematical framework (Section 3) is well-formalized with proper scattering model (Eq. 1-2), loss function (Eq. 3-6), and LM update rule (Eq. 7).
- The two-stage hybrid pipeline (convex LM + genetic refinement) is clearly described with sufficient algorithmic detail.
- The sparse-data module (Section 4.4) correctly references the Durech et al. methodology.
- Hyperparameters are fully documented in Table 3.

**Critical Issues:**
- **All validation is on synthetic/procedural data, not real observations.** The paper acknowledges this (Section 5.1: "External DAMIT and JPL radar databases were not directly accessible") but then makes claims like "surpassing existing state-of-the-art tools" which cannot be substantiated without real-data validation. The task requirements explicitly state "ALCDEF validation is mandatory" and "Real ALCDEF lightcurves bring in all the messy stuff the synthetic test usually doesn't reproduce well."
- **IoU of 0.44 is far below the rubric's target of 0.95** (optimization_log.json shows target_iou: 0.95, achieved: 0.443). The recursive self-optimization loop (Algorithm 2) was supposed to iterate until IoU >= 0.95 or Hausdorff < 0.05, but only ran 3 iterations with marginal improvement (0.441 -> 0.443). The paper acknowledges this honestly but the gap is enormous.
- **The pole recovery is poor.** Mean pole deviation of 45.9 degrees in blind tests and 51.8 degrees vs. DAMIT is not useful for scientific applications. Nearly all recovered poles cluster around (lambda ~0, beta ~45), suggesting the optimizer is stuck near its initialization rather than genuinely recovering the pole. This is a systematic failure that should be discussed more prominently.
- **Batch results show 0/50 targets "converged"** (batch_results.json: "n_converged": 0). The paper reports "100% completion rate" but this refers to the pipeline not crashing, not to convergence. Many targets show *increased* chi-squared after optimization (negative chi_reduction_pct), meaning the optimizer made the fit worse. This is not adequately disclosed.
- **The non-convex genetic stage provides no consistent benefit.** Table 6 shows the hybrid approach actually performs *worse* on 2/3 targets (mean IoU drops from 0.476 to 0.457). The paper states "the hybrid pipeline shows improvement for the most morphologically extreme target" but the improvement is marginal (+0.009) and the overall effect is negative. This contradicts the paper's framing of the genetic stage as a contribution.

### 3. Results Integrity (3/5)

**Strengths:**
- All numerical values in tables match the underlying JSON data files exactly. I verified:
  - Table 2 (blind test): matches `results/alcdef_validation.json` (Eros IoU=0.441, Itokawa IoU=0.471, Kleopatra IoU=0.416, mean=0.443)
  - Table 3 (optimization): matches `results/optimization_log.json` (3 configs tested)
  - Table 4 (DAMIT comparison): matches `results/comparison_vs_sota.json` (10 targets)
  - Table 5 (sparse): matches `results/sparse_analysis.json` (5 levels)
  - Table 6 (non-convex): matches `results/nonconvex_evaluation.json` (3 targets)
  - Table 7 (batch): matches `results/batch_results.json` (50 targets, 109s)
  - Table 8 (top 10): matches `results/final_candidates.csv`
- No fabricated results detected. The paper is honest about the limitations.
- All 50 .obj shape files exist in `results/shapes/`.

**Issues:**
- **Period search claims are inconsistent.** The rubric item_011 notes claim periods recovered "within 0.1% for all 5 targets," but the Eros periodogram figure (Figure 2a) shows "Best period: 2.6355 h" which is the *half-period* (true period is 5.270 h). The Vesta periodogram similarly shows 2.6723 h instead of 5.342 h. While the paper discusses half-period disambiguation (Section 6.4), the figure captions claim "the primary peak corresponds to the true period" for Eros, which contradicts the figure itself.
- **The Vesta periodogram caption claims "clean single-peaked periodogram with unambiguous period determination"** but the figure shows the best period at 2.6723 h, which is exactly the half-period of 5.342 h. This caption is misleading.
- **Table 5 (sparse threshold) reports "Reliable: 20%" for all converged levels (200, 100, 50 points).** The paper describes this as establishing "50 observations as the minimum for reliable convergence," but 20% reliability is not reliable by any standard definition. The actual data shows the inversion never achieves reliable pole determination (defined as <15 degrees pole error in >=80% of trials) at any data level tested. The `minimum_threshold` field in `sparse_analysis.json` is `null`.
- **The abstract claims "6 Grade-A and 29 Grade-B confidence assessments"** but Grade A is based on reduced chi-squared (mean 14.7), which is still very poor (a good fit would have chi-squared_nu near 1.0). The grading criteria appear to be relative rather than absolute.
- **"data_sources_used" column in final_candidates.csv shows "synthetic_ALCDEF" for all 50 targets.** This means no real observational data was used for any candidate, undermining the claim of producing "newly generated, high-confidence 3D shape models."

### 4. Citation Quality (4/5)

**Strengths:**
- `sources.bib` contains 20 well-formed BibTeX entries with author, title, journal, year, doi/url fields.
- All mandatory references from the rubric are present: Kaasalainen & Torppa (2001), Kaasalainen et al. (2001), Bartczak & Dudzinski (2018), Durech et al. (2009, 2010), Viikinkoski et al. (2015), Cellino et al. (2009), Hanus et al. (2011, 2013), Carry (2012).
- `\bibliography{sources}` is properly used with `plainnat` style.
- Citations are contextually appropriate throughout the text.

**Minor Issues:**
- Some citation keys use different conventions (e.g., `carry_etal_2012_koala` vs `carry_2012`). This is cosmetic but slightly inconsistent.
- The ALCDEF database entry uses year 2024 but note says "Accessed: 2026-02-07" -- the year field should arguably be 2026 or use `howpublished` instead.

### 5. Compilation (4/5)

**Strengths:**
- PDF compiles successfully via pdflatex + bibtex pipeline.
- 16 pages, well-formatted with proper margins, hyperlinks, and cross-references.
- TikZ architecture diagram renders correctly.
- All figures load without errors.

**Minor Issues:**
- Three `'h' float specifier changed to 'ht'` warnings. Should use `[ht]` or `[htbp]` for float placement.
- No compilation errors.

### 6. Writing Quality (4/5)

**Strengths:**
- Professional academic tone throughout, appropriate for a planetary science venue (Icarus, A&A) or methods paper (MNRAS).
- Clear logical flow: problem statement -> related work -> mathematical framework -> method -> experiments -> results -> discussion -> conclusion.
- The Discussion section (Section 7) is notably honest about limitations, including the pole determination challenges, non-convex recovery limitations, and data accessibility issues.
- Good use of comparison tables and structured arguments in "Positioning our work" (Section 2) and "Comparison with Prior Methods" (Section 7.4).

**Issues:**
- The abstract's tone slightly oversells the results. Phrases like "surpass existing state-of-the-art tools" and "high-confidence 3D shape models" are not supported by an IoU of 0.44 and pole errors of 46-52 degrees.
- Some jargon could be defined more explicitly for a broader audience (e.g., "apparition" in the astronomical sense).

### 7. Figure Quality (2/5)

**Critical Issues:**
- **Periodogram figures (Figures 2a, 2b):** These use basic matplotlib styling with thin single-color lines, default axis tick formatting, and no grid. The Lomb-Scargle and PDM panels use basic blue and green lines respectively. For a publication-quality figure, these need: thicker lines, proper color palettes (colorblind-friendly), grid lines, frequency-domain analysis with false alarm probability levels, and inset panels showing the folded lightcurve at the best period. Most critically, the "Best period" labels in both periodograms show the *half-period* (2.6355 h for Eros, 2.6723 h for Vesta) rather than the disambiguated true period, contradicting the text.
- **Sparse threshold figure (Figure 3):** Uses basic line plots with simple error bars. The left panel is acceptable but the right panel ("Inversion Reliability vs Data Volume") is essentially binary (0% or 20%) with no nuance. The color scheme is basic. For publication: use filled confidence bands instead of error bars, add individual trial scatter points, use a proper colormap, and include secondary y-axis for chi-squared.
- **Non-convex comparison figures (Figures 4a-4c):** These 3D mesh renderings are the weakest figures. The convex results (red meshes) all look like near-identical spheres regardless of the target asteroid, failing to show any morphological recovery. The hybrid results (green meshes) show spiky, noisy surfaces that look like numerical artifacts rather than recovered shape features. The ground truth meshes are rendered in dark blue-gray that makes it hard to see surface detail. For publication: use consistent viewing angles, lighting, and colormaps across all panels; add wireframe overlay; show multiple viewing angles per model; include a scale bar.
- **No lightcurve fit figures.** A paper on lightcurve inversion should include at least one figure showing observed vs. model lightcurves (folded at the best period) to visually demonstrate the quality of the fit. This is a standard expectation in the asteroid photometry literature.
- **No convergence plot.** The optimization log data exists but no figure shows the hyperparameter search or LM convergence behavior.

---

## Summary of Required Revisions

### Must-Fix (blocking acceptance):

1. **Real ALCDEF validation (or explicit scope limitation).** Either:
   - (a) Integrate real ALCDEF lightcurve data for at least the 3 ground-truth targets and rerun blind tests, OR
   - (b) Substantially reframe the paper as a methods/software paper validated on synthetic data only, removing claims about "surpassing state-of-the-art" and "high-confidence shape models." The abstract and conclusion must be revised to accurately reflect synthetic-only validation.

2. **Fix periodogram figure labels.** The "Best period" labels in Figures 2a and 2b show half-periods (2.64 h and 2.67 h). Either fix the period search to report the disambiguated period, or change the figure labels and captions to accurately describe what is shown. The caption for Vesta ("clean single-peaked periodogram with unambiguous period determination") is factually incorrect.

3. **Regenerate all figures to publication quality.** Specific requirements:
   - Periodograms: thicker lines, colorblind-friendly palette, grid, false alarm probability levels, correct period labels
   - Sparse threshold: confidence bands, scatter overlay, dual y-axis
   - Non-convex comparison: consistent viewing angles, better lighting/colormaps, multiple views, wireframe
   - **Add new figure:** observed vs. model lightcurve comparison for at least 2 targets
   - **Add new figure:** convergence/optimization trajectory plot

4. **Disclose batch convergence failure.** The batch results show 0/50 targets converged and many targets have *worse* chi-squared after optimization. Table 7 should include "n_converged: 0" and the text should honestly report how many targets showed chi-squared improvement vs. degradation.

5. **Correct the sparse threshold analysis claim.** The paper claims "50 observations as the minimum for reliable convergence" but the data shows only 20% reliability at all tested levels (50-200 points). The minimum_threshold is null. Either fix the inversion to actually achieve reliable results or report the true finding: the pipeline never reaches the 80% reliability threshold at any data level tested.

### Should-Fix (strongly recommended):

6. **Address the systematic pole bias.** Nearly all recovered poles cluster at (lambda ~0, beta ~45) regardless of the true pole. This appears to be a failure of the optimizer to move away from the initial guess. Discuss this as a known bug or systematic issue, not merely a limitation of "single initial pole estimate."

7. **Reframe non-convex contribution.** The genetic stage provides negative mean improvement (-0.020 IoU). Either run more generations (>=500 as recommended by Bartczak & Dudzinski 2018) or honestly acknowledge that the genetic stage is not yet functional rather than framing it as a contribution.

8. **Add reduced chi-squared context.** Grade-A targets have mean reduced chi-squared of 14.7, which indicates a very poor fit (ideal is ~1.0). The grading system should be contextualized or recalibrated.

9. **Table 4 DAMIT comparison claims.** The paper states "Five of ten targets achieve period recovery within 1% of the DAMIT value" which matches the data. However, the acceptance criteria in the rubric required "pole accuracy within 5 degrees of DAMIT solutions for >= 7 of 10 targets" -- the actual result is 0/10 targets within 5 degrees. This gap should be acknowledged.

### Nice-to-Have:

10. Add error bars or confidence intervals to all reported metrics.
11. Include a computational complexity analysis (time per target as a function of data points and mesh vertices).
12. Add a table comparing pipeline features against convexinv/SAGE/ADAM/KOALA (currently in prose only).

---

## Reviewer Confidence

I have verified all numerical claims against the underlying data files (`results/*.json`, `results/*.csv`), examined all figures, confirmed LaTeX compilation, and validated the bibliography. This review is based on thorough cross-referencing of the paper text with the actual experimental outputs.
