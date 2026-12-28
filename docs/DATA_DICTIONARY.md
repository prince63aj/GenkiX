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
| `DateTime` | Response timestamp (`dd.MM.yy HH:MM`), **local wall-clock** |
| `Timezone` | Response timezone — **not uniform** (corrected in Phase 2): `UTC` for subjects 1–22; `CET`/`CEST` for subjects 23–28 (DST-consistent; `CET` on/before 2018-03-24, `CEST` from 2018-03-26). Counts: UTC 835, CET 964, CEST 472. |
| `PROquestion` | Question text |
| `PROanswer_value` | Numeric answer (only for the fatigue-scale question) |
| `PROanswer_choice` | Categorical answer (for the other questions) |

> **⚠️ Correction to a Phase 1 assumption.** Phase 1 recorded `Timezone` as
> "always UTC". Phase 2 verified this is **false**: 22 of 28 subjects logged
> responses in `UTC`, while subjects 23–28 logged `CET`/`CEST`, switching on the
> EU DST boundary (~2018-03-25). This is why temporal alignment must normalise
> local PRO time to UTC before comparing with sensor timestamps (§10.4, §10.5).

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
| **Phase 2 eligible assessments (≥20% coverage *before* the assessment cutoff)** | **389** (27 subjects) — the leak-free modelling set (§10) |

**Why the Phase 2 eligible set is 389, not 406.** The paper-aligned 406 counts
pairs whose *whole* day (including the evening, *after* the questionnaire) is
≥20 % complete. That would leak post-assessment sensor information. Phase 2
therefore requires ≥20 % coverage over the **pre-assessment window only**
(midnight → the UTC-normalised cutoff). This stricter, leak-free rule yields
**389 eligible assessments from 27 subjects**; the 60-day reduction is
concentrated on days whose usable coverage arrives *after* the PRO answer. The
count is reported as computed and is **never forced** to 405/406.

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

   **Label-selection policy — implemented in Phase 2 (§10.3):**
   - Reduce each (subject, day) to **one** label.
   - Default/primary: **last (latest-timestamp) valid answer of the day**,
     consistent with the evening PRO convention and with "today's" cumulative
     fatigue.
   - **Sensitivity check:** a version using the **first** answer and a version
     using the **rounded mean** are also produced, and headline model metrics
     must be shown to be stable to the choice. Days with conflicting answers are
     flagged so this can be audited.
   - Record the chosen value plus `n_Q1_answers`, `Q1_first`, `Q1_mean` and a
     `Q1_conflict` audit field; full per-day detail is kept locally (gitignored).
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
  keeps more than one — see §6 item 5 / §10.3. Either way the row is keyed by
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

## 9. Open questions from Phase 1 — resolution status

| Question | Status | Resolution |
|---|---|---|
| Per-day coverage threshold | ✅ Resolved | Paper-aligned ≥20 %/channel for the reference; **≥20 % pre-assessment coverage** for eligibility (§10.5) |
| Per-channel zero handling & spikes | ✅ Resolved | Documented per-channel rule (§10.2); zeros never blanket-replaced; device-range values flagged, not modified; confirmed vs suspected-artifact zeros distinguished; rule is configurable |
| Label-selection policy | ✅ Resolved | Last valid Q1 per day, with first/mean sensitivity (§10.3) |
| Sensor timestamp timezone | ⚠️ Partially resolved | PRO timezone found **non-uniform** (§3); sensor timestamps carry **no timezone** → residual uncertainty documented + sensitivity (389 vs 399) (§10.4) |
| Non-clinical fatigue cut-points | ⏳ Deferred | Only needed if a single fatigue category is required; learned on training folds only (Phase 7) |

---

## 10. Phase 2 — cleaning & preprocessing outcomes

Implemented in `src/fatigue/data/preprocess.py`, run via
`scripts/preprocess_dataset.py`. Aggregate report:
`reports/phase2_preprocessing_report.md`. Raw files are **never modified**.

### 10.1 Schema harmonisation
- `SkinTemperature.Value` → `SkinTemperature` (subject 4).
- `ActivityClass` added as **all-NaN** for subject 1 — **never fabricated**.
- All 28 files reduced to the canonical 12-channel schema + `Timestamp` +
  `SubjectID`. Numeric dtypes: `float32` channels, `Int16` `ActivityClass`,
  `int16` `SubjectID` (memory-efficient on the ~8 GB target laptop).

### 10.2 Missing-value and zero-value handling
- **No global statistical imputation.** Missing values remain `NaN`; any
  imputation belongs inside training folds in later phases.
- **Presumed non-wear** = fully-empty rows (all channels `NaN`) — **734,020**
  rows (54.1 %). Preserved in the day-coverage table *before* removal, then
  dropped from the stored stream (raw integrity documented, coverage retained).
- **Channel-specific zero rule** (zeros counted among non-NaN entries),
  separating **confirmed-impossible** from **suspected-artifact** zeros:

  | Channel | Zeros | Rule | Justification |
  |---|---:|---|---|
  | `HR` | 51 | → `NaN` | *confirmed impossible* — a worn device on a living subject cannot report a heart rate of 0 |
  | `RESP` | 450 | → `NaN` | *confirmed impossible* — 0 respiration rate is incompatible with a worn, living subject |
  | `HRV` | 66 | → `NaN` | *suspected artifact* — HRV (a variability metric) is undefined/zero on loss of a stable beat-to-beat signal |
  | `BloodPerfusion` | 10,452 | → `NaN` | *suspected artifact* — a zero optical-perfusion signal indicates sensor dropout/contact loss, not a real reading |
  | `BloodPulseWave` | 13,296 | → `NaN` | *suspected artifact* — zero pulse-wave amplitude indicates no usable optical signal (dropout) |
  | `Steps` | large (valid) | **preserved** | 0 steps/min is a legitimate measurement |
  | `ActivityClass` | valid | **preserved** | 0 is a valid category code (undefined) |
  | `ActivityCounts`,`Barometer`,`EnergyExpenditure`,`GalvanicSkinResponse`,`SkinTemperature` | valid | **preserved** | 0 is a legitimate value/code |

- **Uncertainty is explicit, not hidden.** The `HR`/`RESP` zeros are
  physiologically impossible for a worn device (high confidence). The
  `HRV`/`BloodPerfusion`/`BloodPulseWave` zeros are treated as **suspected**
  dropouts: the archive documents no explicit "0 = no signal" sentinel, so this
  is a **documented modelling assumption** rather than a datasheet fact. Because
  it is uncertain the rule is **configurable** (`ZERO_MASKING_ENABLED`,
  `ZERO_IS_INVALID`) and the retain-vs-mask sensitivity shows it is
  **immaterial** to eligibility (§10.6a). Original zeros remain in the immutable
  raw files.
- **Out-of-device-range values are flagged, not modified** (SkinTemperature,
  Barometer, EnergyExpenditure) using documented manufacturer bounds. **No
  arbitrary physiological thresholds** are applied.

### 10.3 Questionnaire preprocessing
- All five question types validated and preserved on their original scales:
  Q1 numeric 1–10 (526 answers, 525 valid), Q3/Q4 ordinal 0–4, Q2 (Better/Same/
  Worse), Q5 (No/Yes, 167 responses). Out-of-range Q1 → missing (1 value).
- **Primary label = last valid Q1 per day.** Sensitivity alternatives recorded
  (`Q1_first`, `Q1_mean`): last vs first differ on **28** days; last vs rounded
  mean differ on **19** days (45 repeated days, 28 conflicting). The primary
  policy is never silently replaced.

### 10.4 Temporal alignment (leak-free)
- PRO `DateTime` is **local wall-clock**. **Supporting evidence** (not conclusive
  proof on its own): its `Timezone` label switches CET→CEST **exactly on the
  2018-03-25 EU DST boundary** (`CET` last day 2018-03-24, `CEST` first day
  2018-03-26), which an already-normalised UTC column would not do. It is
  normalised to UTC via the subject's `Timezone` offset before comparison — this
  also prevents accidental **double** conversion (the raw value is treated as
  local, once).
- Sensor timestamps carry **no timezone** (documented uncertainty); the archive
  ships no sensor clock label. **Absolute** sensor↔label alignment therefore
  remains **UNVERIFIED**, and **no unconditional real-world leakage prevention is
  claimed**.
- **Assessment cutoff** = the chosen Q1 answer's timestamp, expressed in UTC
  (`cutoff_utc`). Only sensor rows on the **same local day** **at or before** the
  cutoff are eligible → **no post-assessment sensor observation ever enters the
  inputs** (see the assumptions below).
- **Timezone sensitivity** — two interpretations of the *unlabelled* sensor clock
  are evaluated; **both are leak-free** because each only ever compares sensor
  rows to a cutoff expressed in the **same** clock frame:
  - **Sensor = UTC (primary):** cutoff = `cutoff_utc` → **389** eligible
    assessments (27 subjects).
  - **Sensor = subject-local (sensitivity):** cutoff = `cutoff_local` → **399**
    eligible assessments.
- **Reconciled exactly (the two eligible sets are NOT nested):**

  | Subset | Count |
  |---|---:|
  | Eligible under **both** interpretations | **388** |
  | Eligible **only** under the UTC interpretation | **1** |
  | Eligible **only** under the local interpretation | **11** |
  | **Net difference (local − UTC)** | **+10** |

  The UTC set is **not** a strict subset of the local set. Cause: eligibility is
  the **ratio** `n_eligible_valid_rows / pre_window_minutes`, and that
  **denominator differs between bases** — the local window is longer by the tz
  offset. The extra offset-hours (1–2 h for CET/CEST subjects) can carry few
  valid rows, pushing an assessment that passed the 20 % threshold under UTC
  *below* it under local (subject 28: UTC coverage 0.204 vs local 0.185). This is
  an arithmetic consequence of the ratio, **not** an alignment error.
- **Why the primary cut is still conservative under *both* interpretations
  (verified, not merely a lower count):** `cutoff_utc = cutoff_local − offset`
  with `offset ≥ 0`, and both bases select on the **same** local-day mask, so
  every row the UTC basis keeps satisfies `ts ≤ cutoff_utc ≤ cutoff_local`. The
  primary selection is therefore **row-wise a subset** of the local selection:
  the sensor observations the primary cut keeps are pre-assessment under **both**
  clock frames — asserted on the real outputs by
  `TestTimezoneReconciliation.test_sets_not_nested_but_rowwise_contained` — not
  merely fewer in number.
- **Assumptions under which the cutoff prevents temporal leakage:** (i) PRO
  timestamps are the local wall-clock time of the day the questionnaire refers
  to; (ii) the sensor stream's own clock is expressed in one fixed frame (UTC or
  subject-local); (iii) each cutoff is compared against sensor rows in the *same*
  assumed frame. Under these assumptions no post-assessment observation is ever
  eligible. Passing the timestamp-comparison unit tests verifies the **rule**, not
  real-world absolute alignment, which stays UNVERIFIED.
- Other questionnaire responses (**not** used as predictive features).

### 10.4a Target-specific alignment
- Q2–Q5 do **not** inherit the Q1 cutoff: each question is aligned with **its
  own** last-answer timestamp (built by `build_target_day_table`).
- Alignment feasibility per target (own-timestamp, ≥20 % pre-assessment
  coverage, *before* any label-value filter): Q1–Q4 ≈ **390** subject-days;
  Q5 (sparse) **138** (obs. median answer hour 21:00 local; Q5 20:00).
- Q1 remains the **primary regression target**; Q3/Q4 remain genuine **5-level
  ordinal** classification targets; Q2 (Better/Same/Worse) and Q5 (No/Yes) keep
  their original scales. **No fabricated fatigue categories.**

### 10.5 Coverage criteria and eligibility
- **Reference (paper-aligned):** a full day is kept if **≥1 channel has
  ≥288 (20 % of 1,440) non-missing** samples — reproduces the paper's 530 days.
- **Pre-assessment coverage (exact formula):**
  `coverage = n_eligible_valid_rows / pre_window_minutes`, where the
  **numerator** counts in-window sensor rows (same local day, `ts ≤ UTC cutoff`)
  with **≥1 non-missing continuous channel**, and the **denominator**
  `pre_window_minutes` is the minutes from local midnight to the cutoff.
  **Threshold = 0.20** (mirrors the paper's 20 % rule). The window only ever
  looks **backwards** from the assessment → eligibility does **not** depend on
  any future sensor measurement.
- **Consistent definitions under each interpretation.** The rule is identical in
  both bases; only the cutoff frame changes:
  - *Sensor-day boundary*: a row belongs to the naive calendar date of its own
    `Timestamp` (`Timestamp.date()`), compared to the assessment's local date
    (identical in both bases; under UTC this is conservative near local
    midnight).
  - *Coverage numerator*: in-window rows (same local day, `ts ≤ cutoff`) with
    ≥1 non-missing continuous channel.
  - *Coverage denominator*: `pre_window_minutes` = minutes from local midnight to
    the cutoff **in the same frame** (UTC basis: `cutoff_utc`; local basis:
    `cutoff_local`) — hence it differs between bases, which is why the eligible
    sets are not nested (§10.4).
  - *Inclusive minute boundary*: the comparison is `ts ≤ cutoff`, so the cutoff
    minute itself is included ("at or before the assessment"); the denominator is
    the elapsed minute count, so the ratio can exceed 1 sample/minute by at most
    one row.
  - *DST transitions*: CET/CEST offsets come from the per-row `Timezone` label
    (`CET`=+1, `CEST`=+2); no offset is inferred from the date, so the 2018-03-25
    EU switch is handled by the data, not by a calendar rule.
- **Eligibility (leak-free):** `Q1_valid` **and** a sensor day present **and**
  **≥20 % pre-assessment coverage**. Final **389 eligible assessments from 27
  subjects** (never forced to 405/406).
- **Exclusion funnel:** 526 Q1 answers → 477 subject-days → 476 valid Q1 →
  449 with a sensor day → **389 eligible** (exclusions: 1 no-valid-Q1,
  27 no-sensor-day, 60 low pre-assessment coverage).
- **Phase 1 (406) vs Phase 2 (405) reconciliation:** Phase 1 counted a
  paper-aligned full-day pair with **any** Q1 answer (**406**); Phase 2's
  paper-aligned reference requires a **valid numeric** Q1 (**405**). The gap of
  **1** is a single paper-aligned subject-day whose only Q1 answer is out of
  range — i.e. **label validity**, not zero handling or timezone handling. The
  two figures are different quantities, not a contradiction. (The exact
  subject/day is retained only in the local, gitignored audit.)

### 10.6a Zero-value retain-vs-mask sensitivity
- Zeros masked in total: **24,315** (HR 51, HRV 66, RESP 450, BloodPerfusion
  10,452, BloodPulseWave 13,296).
- Eligibility is **unchanged** by masking: **389** (masked) vs **389**
  (retained); **0** assessments flip; mean pre-assessment coverage identical
  (**0.6989** both). Masking alters per-channel *feature values* only, never the
  sample. Original zeros remain in the immutable raw files; the rule is a single
  configurable constant (`ZERO_MASKING_ENABLED` / `ZERO_IS_INVALID`).
- **Caveat (important):** unchanged eligibility — and even unchanged mean
  coverage — does **not** establish that per-channel **feature distributions** or
  downstream **model performance** are unchanged; masking does change feature
  values. Feature-level and model-level sensitivity to this choice is therefore
  **deferred to the feature-engineering (§10.2/Phases 4–5) and modelling
  (Phases 6–7) phases**, and the rule remains a single configurable constant so
  the experiment can be rerun there.

### 10.6 Before / after dimensions

| Quantity | Before (raw) | After (cleaned) |
|---|---:|---:|
| Sensor rows | 1,355,475 | 621,455 (734,020 non-wear dropped) |
| Duplicate timestamps | 0 | 0 |
| PRO rows | 2,271 | 2,271 classified (525 valid Q1) |
| Subject-days (assessments) | — | 477 |
| **Eligible assessments** | — | **389** |

### 10.7 Outputs (participant-level artefacts are gitignored)
| Path | Content |
|---|---|
| `data/interim/sensor_clean/subjectID_<n>.parquet` | cleaned per-subject stream (28 files) |
| `data/interim/pro_clean.parquet` | normalised long-format questionnaire |
| `data/interim/day_coverage.parquet` | per-subject-day coverage (pre-filter) |
| `data/processed/participant_day.parquet` | **model-ready** participant-day / assessment-alignment table |
| `data/interim/phase2_local_audit/repeated_assessments.json` | local audit of repeated same-day Q1 |
| `data/interim/phase2_local_audit/subject_audit.json` | local per-subject audit (pseudonymous ids, filenames, per-subject stats) |
| `reports/phase2_preprocessing_report.md` / `.json` | aggregate, privacy-reviewed report |

**Privacy policy (both phases).** Public reports under `reports/` are
**aggregate-only**: they contain no participant ids, no participant-specific
filenames and no per-subject statistics. Every particle of participant-level
detail (per-subject statistics, per-file integrity lists, per-subject
timezone/day counts, per-file added columns) is written **only** to gitignored
`data/interim/` audit files (`phase1_participant_audit.json`,
`phase2_local_audit/subject_audit.json`) and is never published. The
report-generation code enforces this **by construction** (participant fields are
dropped before the public dicts are built), so reruns cannot reintroduce the
detail. All aggregate statistics and scientific findings are preserved.

### 10.8 Runtime & memory
Full pipeline: **~38–41 s wall-clock** on the Intel Core Ultra 5 125H / ~8 GB
RAM laptop (participant-by-participant; includes the extra Q1–Q5
target-alignment passes). Memory is reported two ways:
- **Peak *traced* Python memory (`tracemalloc`): ~65 MB** — a lower bound that
  counts only Python allocations tracked by `tracemalloc`.
- **Peak *process* RSS (OS working set): ~234 MB** — the whole process
  (interpreter + pandas/pyarrow + buffers), read via stdlib `ctypes`
  (`K32GetProcessMemoryInfo`); no third-party monitoring dependency is added.
The participant-by-participant strategy is preserved (one file in memory at a
time; `del` between files).

### 10.9 Remaining limitations
- **Timezone uncertainty:** sensor timestamps are unlabelled; PRO offsets are
  inferred from the `Timezone` column (the CET/CEST boundary shift is *supporting
  evidence*, not conclusive proof). Each basis is leak-free because each cutoff is
  compared against sensor rows in the **same** assumed frame, and the primary
  (UTC) cut is **row-wise contained** in the local cut — so the observations it
  keeps are pre-assessment under **both** interpretations (389 as UTC vs 399 as
  local, net **+10**; sets reconciled in §10.4). The **absolute** UTC alignment
  remains **unverified**, so no unconditional real-world leakage prevention is
  claimed.
- **Presumed (not confirmed) non-wear:** no wear flag exists in the archive.
- **Q5 sparsity:** only 167 "sport today" responses → limited as a feature/target.
- **Eligibility < paper count (389 vs 406)** by design (leak-free rule); not an error.
- **`EnergyExpenditure` / `GalvanicSkinResponse` units remain unverified.**

---

## 11. Phase 3 — exploratory data analysis outcomes

Phase 3 is a **read-only, descriptive** pass over the Phase-2 outputs (no feature
engineering, no model training, no data modification). Logic lives in
`src/fatigue/data/eda.py`; the driver is `scripts/run_eda.py`.

### 11.1 Granularities kept distinct
| Granularity | Count | Independent? |
|---|---:|---|
| Minute-level cleaned sensor rows | 621,455 | **No** (repeated measures) |
| Participant-day rows | 477 | No (repeats within participants) |
| Eligible assessments (Q1, sensor=UTC) | **389** | Analysis unit |
- Minute-level rows feed **distribution summaries only**; the participant-day is
  the unit of analysis for anything involving the target.

### 11.2 Target analysis (eligible set)
- **Q1** (primary, genuine 1–10): n = 389; mean = 3.80; median = 4; std = 2.10;
  min = 1; max = 10; skew = +0.50; floor (score = 1) = 15.4 %;
  participant-level ICC(1,1) ≈ 0.42 → repeated days are **not** independent.
- **Q2** (Better/Same/Worse) treated as nominal 3-class; **Q3/Q4** are genuine
  5-level ordinal scales (Never..Always), order preserved; **Q5** is a sparse
  binary target (answered on a subset of days).
- **Alignment feasibility is reported separately from valid labels** and the two
  are never conflated; no label threshold is invented.

### 11.3 Missingness & coverage
- Per-channel missingness is reported for all 12 channels **including the
  categorical `ActivityClass`**.
- Fully-empty runs are **PRESUMED (not confirmed) non-wear** — the archive has no
  wear flag; no claim of randomness is made.
- The **≥ 20 % pre-assessment coverage** rule selects well-covered days, so the
  eligible sample is coverage-dependent (excluded days with a valid label are
  systematically less covered). The 20 % threshold is **primary**; alternatives
  (10/15/25/30 %) are shown for robustness only and are never optimised against
  any outcome.

### 11.4 Sensitivity
- **Timezone:** sensor = UTC → **389**; sensor = subject-local → **399**. The two
  assessment-level sets are **NOT nested** (they share 388; 1 is UTC-only, 11
  local-only) because the coverage denominator differs between bases; both are
  leak-free at the observation level.
- **Zero masking** (retain-vs-mask) distribution shifts are reported per channel;
  unchanged eligibility ≠ unchanged feature distributions or model performance.

### 11.5 Statistical stance
All associations are **EXPLORATORY, not confirmatory**. Spearman and Pearson are
reported side by side; uncertainty uses a **participant-clustered bootstrap**
(whole-participant resampling) and multiple comparisons use **Benjamini-Hochberg
FDR**. Pearson is **never** applied to `ActivityClass` codes. No feature is
removed automatically; the effective independent sample is ≈ participants.

### 11.6 Outputs & privacy
| Path | Content |
|---|---|
| `reports/phase3_eda_report.md` / `.json` | aggregate, privacy-reviewed report |
| `reports/figures/phase3_*.png` | 10 aggregate, publishable figures |
| `data/interim/phase3_local_eda/participant_analysis.json` | local per-subject detail (gitignored) |
| `data/interim/phase3_local_eda/sensor_per_subject.json` | local per-subject stream summaries (gitignored) |
| `data/interim/phase3_local_eda/figures/local_*.png` | local per-subject figures (gitignored) |

The same **aggregate-only** privacy policy as Phases 1–2 applies: public reports
carry no participant ids, filenames or per-subject statistics; every
participant-level artefact is written to gitignored `data/interim/` and is never
published.

### 11.7 Runtime & memory
Full EDA: **~62 s wall-clock** on the Intel Core Ultra 5 125H / ~8 GB laptop
(participant-by-participant streaming). Peak *traced* Python memory ≈ 96 MB;
peak *process* RSS ≈ 419 MB. The one-file-at-a-time strategy is preserved.

### 11.8 Remaining limitations (Phase 3)
- Sensor-clock alignment remains **UNVERIFIED**; timezone uncertainty preserved.
- `EnergyExpenditure` / `GalvanicSkinResponse` units remain **UNVERIFIED**.
- Fully-empty rows are **presumed**, not confirmed, non-wear.
- All EDA associations are **exploratory**; supervised feature selection must
  happen **inside training folds** in Phase 4.

## 12. Phase 7.2 temporal extension

Run `.venv\Scripts\python.exe -B scripts/build_temporal.py` after Phases 2, 4
and 5. The private `data/interim/phase7_2_temporal_dev.parquet` contains
318 development assessments, keyed by `SubjectID` and `day`, plus 33 predictors.
Join one-to-one on both keys to the frozen development rows only. Keys are
never predictors. The original 128 predictors, Q1 values and splits stay in
their original files. No answers enter this extension.

### Window definitions

The Phase 4 `window_minutes` offset from study-day midnight reproduces the
conservative UTC cutoff. Use minute slots through the cutoff inclusive,
stopping at midnight when looking back within the current day. Missing rows
count as missing slots. There is no interpolation. Historical days follow
the same naive sensor calendar, including days without an assessment.
Absolute timezone alignment remains unverified. Calendar boundaries may
differ from local civil time. EnergyExpenditure and GalvanicSkinResponse
units remain unverified and neither channel is used here.

HR and HRV capture cardiac level and variability, RESP captures breathing,
SkinTemperature captures peripheral temperature and ActivityCounts captures
movement intensity. Each contributes the five summaries below in its original
units, with slopes in units per hour. These complement the existing means.

| Suffix | Definition |
|---|---|
| `_std_1h` | Sample SD over the last 60 slots, at least 30 finite values |
| `_delta_1h` | Last 60-slot mean minus the preceding nonoverlapping 60-slot mean, at least 30 observations each |
| `_slope_3h` | Least-squares slope on elapsed time over the last 180 slots, at least 90 observations spanning at least 90 minutes |
| `_prev_day_mean` | Mean on exactly D−1, at least 288 of 1,440 minutes observed |
| `_dev_3d` | Current day-to-cutoff mean minus the equally weighted mean of D−1, D−2 and D−3 daily means |

Daily means require 20% channel coverage independently on every contributing
day, including the elapsed part of today. Missing or sparse days invalidate
the deviation. Older days never substitute. Partial-day versus full-day
comparisons can reflect time of day and wear patterns. These coverage rules
are engineering choices. Unavailable estimates remain NaN.

### Eight quality indicators

- `HR_coverage_3h`, `HRV_coverage_3h`, `RESP_coverage_3h` measure observed
  fractions of available same-day slots. Temperature and activity coverage
  were omitted because their rankings coincided and tracked existing row counts.
- `selected_missing_1h` is the missing fraction across all five channels and
  available same-day slots in the last hour.
- `longest_gap_3h_min` counts the longest run of minutes without any selected
  channel, including edge gaps. `last_seen_3h_min` is minutes since the last
  selected observation in that window, or NaN if none.
- `previous_day_coverage` is the D−1 fraction of minutes with any selected
  channel. `history_streak_days` counts consecutive days back from D−1 meeting
  20% any-channel coverage, capped at three. No observations give zero
  coverage. This streak alone does not qualify a channel for a deviation.
