# GenkiX — Data Dictionary

**Dataset:** *Continuous multi-sensor wearable data and daily subject-reported
fatigue of healthy adults*
**Source:** Zenodo record [4266157](https://zenodo.org/records/4266157)
**DOI:** `10.5281/zenodo.4266157`
**Authors:** De Luca V., Luo H., Clay I. (2020)
**Reference paper:** Luo H. et al. (2020), *Assessment of Fatigue using Wearable
Sensors: A Pilot Study*, Digit Biomark 4(Suppl 1):59–72, DOI `10.1159/000512166`
**Recording device:** Biovotion **Everion** armband (Biovotion AG, Switzerland) +
SymTrack mobile app for the daily questionnaire (confirmed from the reference paper).
**Licence:** **CC-BY-4.0** (confirmed from the Zenodo record API, `metadata.license`).
**Local path:** `data/raw/`
**Profiling evidence:** `reports/phase1_dataset_profile.md` / `.json`

> **Verification status:** All dimensions, ranges, counts, missingness and the
> **download integrity (Zenodo MD5) were verified directly** from the raw files
> and the Zenodo REST API (see profiling report §7). **Units** were verified
> against the reference paper's Table 1 and the Everion manufacturer manual
> where available; any remaining uncertainty is marked explicitly below.
> The archive itself contains **no README or data dictionary file**.

---

## 1. Files

| File pattern | Count | Format | Description |
|---|---:|---|---|
| `subjectID_<n>.csv` | 28 | CSV | Per-participant 1-minute multisensor time series |
| `fatiguePROs.csv` | 1 | CSV | Daily patient-reported outcomes (long format) |

- Total raw size: **84.9 MB**; no license/README file is included in the archive
  (the licence is declared on the Zenodo record instead).
- **Download integrity verified:** all **29/29** CSV files match the official
  Zenodo MD5 checksums (0 mismatches) — see `reports/phase1_dataset_profile.md` §7
  and `verify_checksums()` in `src/fatigue/data/validate.py`.
- Timestamp format in both files: `dd.MM.yy HH:MM` (verified: zero parse failures).
- All raw files are treated as **immutable** and are never modified.

---

## 2. Sensor time-series schema (`subjectID_<n>.csv`)

1-minute resolution. Median inter-row gap = 1 min for every participant;
**zero duplicate timestamps** detected.

| Column | Meaning | Unit | Unit status | Observed range | Present in | Missing % |
|---|---|---|---|---|---:|---:|
| `Timestamp` | Recording timestamp (1-min grid) | — | — | 2017-12-19 → 2019-09-13 | 28 | 0 |
| `ActivityClass` | Activity/behaviour class | category | **verified** (paper Table 1: 0=undefined, 1=resting, 9=other, 10=biking, 11=running, 12=walking) | 0 – 12 | 27 | 60.87 |
| `ActivityCounts` | Activity intensity | unitless | **verified** (paper Table 1: "–") | 0.78 – 89.02 | 28 | 54.15 |
| `Barometer` | Atmospheric pressure | hPa (= mbar) | **verified** (device manual: 860–1060 mbar) | 900 – 1044.25 | 28 | 54.66 |
| `BloodPerfusion` | Peripheral blood perfusion | unitless (% change) | **verified** (paper Table 1: "–") | 0 – 2.55 | 28 | 55.09 |
| `BloodPulseWave` | Blood pulse wave (BVP) | unitless | **verified** (paper Table 1: "–"; manual 0–5.2) | 0 – 5 | 28 | 55.19 |
| `EnergyExpenditure` | Energy expenditure | kCal/day (nominal) | **unverified** — manual says 0–65 535 kCal/day, but observed values (16 – 22 682.8) do not clearly match a per-minute kCal interpretation | 16 – 22682.8 | 28 | 54.15 |
| `GalvanicSkinResponse` | Electrodermal activity (EDA/GSR) | µS *(assumed)* | **unverified** — manual lists EDA as 0–21.8 kΩ (resistance); the dataset's 0.10–5 range is more consistent with µS (conductance) | 0.1047 – 5 | 28 | 67.71 |
| `HR` | Heart rate | bpm | **verified** (paper Table 1) | 0 – 186.63 | 28 | 55.09 |
| `HRV` | Heart-rate variability | ms (RMSSD) | **verified** (paper Table 1 / manual) | 0 – 140 | 28 | 60.93 |
| `RESP` | Respiratory rate | breaths/min | **verified** (paper Table 1) | 0 – 40 | 28 | 56.03 |
| `Steps` | Step count | steps/min | **verified** (manual: steps per day) | 0 – 189 | 28 | 54.22 |
| `SkinTemperature` | Skin temperature | °C | **verified** (manual: 0–60 °C ± 1 °C) | 13.41 – 51.65 | 27 | 54.02 |

**Unit provenance.** The archive contains **no unit documentation**. Units were
verified against (a) the reference paper's **Table 1** (parameter description +
unit column) and (b) the **Biovotion Everion instructions-for-use manual**. Any
value not resolvable from those sources is explicitly marked *unverified* above
and must be treated as unknown rather than assumed.

### Schema inconsistencies (verified)

| File | Deviation |
|---|---|
| `subjectID_1.csv` | **Missing the `ActivityClass` column** (12 channels instead of 13). |
| `subjectID_4.csv` | Last column named **`SkinTemperature.Value`** instead of `SkinTemperature`. |

All other 26 files share the canonical schema:
`Timestamp, ActivityClass, ActivityCounts, Barometer, BloodPerfusion,
BloodPulseWave, EnergyExpenditure, GalvanicSkinResponse, HR, HRV, RESP, Steps,
SkinTemperature`

---

## 3. PRO schema (`fatiguePROs.csv`, long/tidy format)

| Column | Description |
|---|---|
| `SubjectID` | Participant id (1–28) |
| `DateTime` | Response timestamp (`dd.MM.yy HH:MM`) |
| `Timezone` | Always `UTC` |
| `PROquestion` | Question text |
| `PROanswer_value` | Numeric answer (only for the fatigue-scale question) |
| `PROanswer_choice` | Categorical answer (for the other questions) |

Rows: **2,271** · Participants: **28** · Date range: **2017-12-13 → 2019-07-11**
· Unique calendar days (union): **274** · Subject-days: **477** · Unparsed
datetimes: **0**.

### Questions

| # | Question | Answer type | Responses | Distribution |
|---|---|---|---:|---|
| Q1 | *Describe fatigue on a scale of 1 to 10, where 1 means you don't feel tired at all and 10 means the worst tiredness you can imagine* | numeric 1–10 | 526 (525 numeric) | 1:80, 2:90, 3:95, 4:78, 5:71, 6:53, 7:31, 8:18, 9:7, 10:2 |
| Q2 | *Are you feeling better, worse or the same as yesterday?* | choice | 526 | Same:196, Better:189, Worse:139 |
| Q3 | *Physically, today how often did you feel exhausted?* | ordinal choice | 526 | Never:136, Sometimes:269, Regularly:85, Often:26, Always:7 |
| Q4 | *Mentally, today how often did you feel exhausted?* | ordinal choice | 526 | Never:187, Sometimes:219, Regularly:74, Often:37, Always:6 |
| Q5 | *Did you do sport today?* | choice | 167 | No:85, Yes:78 |

---

## 4. Target variables

| Target | Source | Type | Role | Notes |
|---|---|---|---|---|
| **Fatigue score** | Q1 `PROanswer_value` | continuous 1–10 (integer) | **Primary regression target** | Genuine, subject-reported. Kept on its **original 1–10 scale**; 1 value missing of 526. |
| Physical exhaustion | Q3 | ordinal (5 levels) | **Primary classification target** | Genuine questionnaire item; ordered scale. |
| Mental exhaustion | Q4 | ordinal (5 levels) | **Primary classification target** | Genuine questionnaire item; ordered scale. |
| Trend vs. yesterday | Q2 | 3-class | Secondary classification target | Better/Same/Worse. |
| Sport today | Q5 | binary | Auxiliary feature/target | Only 167 responses (subset). |
| Fatigue category *(optional)* | discretised Q1 | ordinal/categorical | **Secondary, non-clinical** | Only if a single fatigue-bucket label is required. Cut-points are distribution-based, **explicitly non-clinical**, justified for a stated purpose, and their thresholds are learned on **training folds only**. This is *not* the default classification target. |

**No labels are fabricated.** All primary targets come from the PRO questionnaire
(Q1 for regression; Q3/Q4 for classification). Classification uses the **existing
ordinal responses** rather than inventing clinical fatigue categories from the
regression score.

The fatigue-score distribution is **left-skewed toward low fatigue**: scores
1–3 account for 265/525 (≈50%), while 9–10 account for only 9/525 (≈1.7%).
This drives the Phase 2 decisions on class cut-points and `class_weight`.

---

## 5. Cohort and coverage

| Metric | Value |
|---|---:|
| Participant files | 28 |
| Total sensor rows | 1,355,475 |
| Rows with real data | 621,455 (45.9%) |
| Empty rows (only Timestamp) | 734,020 (54.1%) |
| Recorded subject-days (≥1 timestamp) | 973 |
| Data subject-days (≥1 real measurement) | 563 |
| Data days meeting ≥20% completeness (any channel) | 530 (27 subjects) |
| Fatigued-score answers | 526 |
| Fatigue-score subject-days | 477 |
| **Fatigue × sensor overlap (recorded days)** | **450** |
| **Fatigue × sensor overlap (data days, lax ≥1 row)** | **416** (28 subjects) |
| **Fatigue × sensor overlap (≥20% complete day, paper-aligned)** | **406** (27 subjects) |

**Why 416 vs the paper's 405.** The dataset's own Zenodo description states
"27 subjects and 405 recording days" when sensor and PRO data are matched; the
reference paper specifies the exact rule: *"we excluded days where more than 80%
of the 1,440 samples were missing ... This filtering step led to a total of 27
subjects and 530 days of data. We selected only days when PROs were completed,
resulting in a total of D = 405 days from 27 subjects."* Reproducing that rule
(a day is kept when **at least one channel has ≥ 288 (20 % of 1,440) non-missing
samples**) yields **exactly 530 data days from 27 subjects** — an exact match to
the paper — and **406** fatigue-overlap days (27 subjects) versus the paper's
405. The residual 1-day gap is within the tolerance of details the paper does not
specify (e.g. exact "PRO completed" definition, day-boundary/timezone handling).
The difference between our lax **416** and the paper-aligned **406** is entirely
explained by the paper's completeness filter, which drops 10 fatigue days that
have *some* but < 20 % sensor coverage:

| Subject | Day | Non-empty rows | % of day |
|---:|---|---:|---:|
| 2 | 2019-04-16 | 162 | 11.3 % |
| 6 | 2019-04-03 | 29 | 2.0 % |
| 6 | 2019-04-05 | 125 | 8.7 % |
| 6 | 2019-04-06 | 47 | 3.3 % |
| 24 | 2017-12-31 | 2 | 0.1 % |
| 25 | 2018-02-23 | 84 | 5.8 % |
| 25 | 2018-03-07 | 22 | 1.5 % |
| 26 | 2018-08-15 | 89 | 6.2 % |
| 28 | 2018-08-13 | 240 | 16.7 % |
| 28 | 2018-08-16 | 258 | 17.9 % |

- The **973 recorded subject-days matches the source paper exactly**, and the
  paper-aligned filter reproduces the paper's **530 days exactly** — strong
  corroboration that the correct files were obtained. We do **not** force the
  dataset to match 405 exactly.
- Participant recording spans vary widely: short dense sessions (subjects 1–22,
  ~7–13 days) vs long sparse sessions (subjects 23–28, 22–219 days).
- Subject 2 has a single sensor day that also fails the ≥20 % rule → effectively
  **27 participants** with usable paired data (matches the paper's "27 subjects").

---

## 6. Data-quality observations (verified; action in Phase 2)

1. **Presumed non-wear rows:** 54.1 % of sensor rows are fully empty (all
   channels NaN). They form **1,114 contiguous blocks** (median 35.5 min,
   p90 326 min, max 260,799 min; 42.8 % of blocks ≥ 1 h), i.e. long unbroken
   gaps consistent with the device not being worn (e.g. charging).
   **Important:** the archive contains **no wear flag**, so these are
   **presumed** — *not confirmed* — non-wear periods. They are dropped before
   day-level aggregation; a per-day minimum-coverage rule is required.
2. **Zero values are channel-specific, not blanket-missing** (zeros counted
   among non-NaN entries only):
   - `Steps = 0` in **89.8 %** of minutes — **valid** (you are not stepping
     most minutes); must **not** be converted to NaN.
   - `HR` (51), `HRV` (66), `RESP` (450) zeros — rates of 0 are
     physiologically impossible → **suspected sensor artifacts / missing**.
   - `BloodPerfusion` (1.72 %) and `BloodPulseWave` (2.19 %) zeros → suspected
     signal loss / invalid readings.
   - `ActivityClass` zeros (0.87 %) are a **valid category code** (0 = undefined),
     not missing.
   Phase 2 must decide per-channel handling; **do not blanket-replace zeros**.
3. **Extreme values:** `EnergyExpenditure` up to 22 682.8 and `SkinTemperature`
   up to 51.65 °C (device max 60 °C but physiologically high for skin) look like
   artifacts/spikes; flagged, not yet corrected.
4. **Schema drift:** `ActivityClass` absent in subject 1; `SkinTemperature.Value`
   in subject 4 — must be harmonised before concatenation.
5. **Repeated same-day fatigue assessments:** 526 fatigue answers over
   477 (subject, day) pairs. 45 subject-days have > 1 answer (max 5 in a day),
   and **28 of those days contain conflicting values**. Response time is
   overwhelmingly evening (median hour = 20:00, range 0–23).

   **Proposed label-selection policy (for Phase 2):**
   - Reduce each (subject, day) to **one** label.
   - Default: **last (latest-timestamp) answer of the day**, consistent with the
     evening PRO convention and with "today's" cumulative fatigue.
   - **Sensitivity check:** also build a version using the **mean** (rounded) and
     the **first** answer, and verify that headline model metrics are stable to
     the choice. Days with conflicting answers are flagged so this can be audited.
   - Record both the chosen value and a `n_answers`/`value_range` audit field.
6. **Timestamp semantics:** sensor and PRO timestamps share the same calendar
   date; PRO responses typically occur in the evening (median 20:00). Sensor
   features used to estimate a day's fatigue must therefore be drawn from
   **at or before** the questionnaire timestamp to avoid temporal leakage.

---

## 7. Alignment and modelling implications

- **Granularity mismatch:** sensors are 1-minute; labels are **daily**. The
  modelling unit is therefore the **participant-day** (one feature vector
  aggregated from that day's minute-level data), or an **assessment-aligned
  observation** when a day has multiple PRO answers and the chosen label policy
  keeps more than one — see §6.5. Either way the row is keyed by
  `(SubjectID, date)` / `(SubjectID, DateTime)`.
- **Primary regression target:** the genuine **Q1 fatigue score on its original
  1–10 scale** (subject-reported). Physical (Q3) and mental (Q4) exhaustion are
  kept **on their own ordinal 5-level scales** and are not rescaled onto 1–10.
- **Classification targets come from real ordinal questionnaire items**, not from
  discretising the regression score: Q3 (physical exhaustion), Q4 (mental
  exhaustion) and Q2 (Better/Same/Worse) are genuine categorical targets. If a
  fatigue-score category is ever needed, cut-points are **data-driven and
  non-clinical**, learned on **training folds only**, and explicitly labelled as
  non-clinical (§4).
- **Temporal alignment / leakage:** PRO answers are typically evening
  (median 20:00). Sensor features used to estimate a given day's fatigue must be
  drawn from **at or before the PRO timestamp** so no future-in-day information
  leaks into the label's predictors.
- **Forecasting:** labels exist only at **daily** resolution. **No minute-level
  or intra-day fatigue forecasting is claimed.** Same-day concurrent assessment
  is the primary framing; any next-day prediction is limited to the few
  long-span participants and is exploratory only.

---

## 8. Licence and attribution

- **Licence: CC-BY-4.0** — confirmed from the Zenodo record 4266157 REST API
  (`metadata.license.id = "cc-by-4.0"`, 2026-12 verification). The archive
  contains no licence *file*; the licence is declared on the Zenodo record.
- Raw data is **never committed** to GitHub (`.gitignore` excludes `data/raw/*`).
- **Required attribution (all downstream use):** De Luca V., Luo H., Clay I.
  (2020), *Continuous multi-sensor wearable data and daily subject-reported
  fatigue of healthy adults*, Zenodo, DOI `10.5281/zenodo.4266157`; and the
  reference paper Luo H. et al. (2020), Digit Biomark 4(Suppl 1):59–72,
  DOI `10.1159/000512166`.

---

## 9. Open questions for Phase 2

- Determine the per-day **coverage threshold** (e.g. minimum valid hours) for a
  "usable" day, beyond the paper-aligned ≥20 % rule.
- Decide **per-channel** handling of zero-encoded physiology values and extreme
  spikes (§6.2–6.3); Steps=0 and ActivityClass=0 are valid (keep).
- Finalise the **label-selection policy** for repeated same-day answers (§6.5)
  and the sensitivity check.
- Confirm whether sensor timestamps are UTC or local time (both sources are
  labelled `UTC`; underlying device timezone unverified).
- Define the data-driven, **non-clinical** fatigue-score cut-points (if used) and
  their training-fold-only derivation.
