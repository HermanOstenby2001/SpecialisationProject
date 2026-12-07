# Zero-shot csPCa detection with MedGemma 1.5

Part of an NTNU specialization project (TDT4501, autumn 2026), in preparation for a master's thesis
on detecting clinically significant prostate cancer (csPCa) in MRI with AI.

This folder tests `google/medgemma-1.5-4b-it`, a vision-language model, **zero-shot** (no training) on
MRI exams from the [PI-CAI Grand Challenge](https://pi-cai.grand-challenge.org/). The whole volume of one
exam is sent in one prompt. The model answers whether csPCa (ISUP grade ≥ 2) is present and gives a slice
number and a bounding box. The main metric is AUROC from P(YES), the model's probability for the
YES token in its answer.

**Main result:** MedGemma is at chance level on the images (AUROC 0.48–0.53 on 100 balanced cases).
Clinical text alone does better (0.65), and simple baselines do better still: PSA density 0.72,
PSA 0.69, and the 10th percentile of ADC inside the prostate 0.63. See [Findings](#findings).

## Setup

The code runs on NTNU's IDUN HPC cluster. Running the model needs a GPU. Analysing saved runs does not.

```bash
conda env create -f environment.yml      # creates the conda env "master_thesis"
conda env update -n master_thesis -f environment.yml   # later updates
```

- `environment.yml` pins the main packages to the exact versions that produced all runs
  (Python 3.11.16, `torch==2.14.0+cu126`, transformers 5.17.0, accelerate 1.15.0, ...).
- `requirements-lock.txt` lists every installed package (made with `pip list --format=freeze`).
  To install from it: `pip install -r requirements-lock.txt --extra-index-url https://download.pytorch.org/whl/cu126`.
- torch is the CUDA 12.6 build, because IDUN's GPU driver supports up to CUDA 12.9. That build only
  exists on the PyTorch index (`https://download.pytorch.org/whl/cu126`), not on PyPI. A plain
  `pip install torch` gives a CUDA 13 build that cannot see the GPU.
- The MedGemma weights come from Hugging Face (`google/medgemma-1.5-4b-it`, gated model: accept the
  licence and log in with `huggingface-cli login` first).

## Data

PI-CAI v2.0, read-only on IDUN at `/cluster/projects/vc/data/mic/open/Prostate/PI-CAI-V2.0/`.

- `images/<patient_id>/<patient_id>_<study_id>_{t2w,adc,hbv,cor,sag}.mha`: 1500 studies of 1476 patients.
  Case `10000` has no T2W and is left out.
- `picai_labels/clinical_information/marksheet.csv`: one row per study, with age, PSA, prostate volume
  and the label `case_csPCa` (425 YES, 1075 NO). The answer columns (`histopath_type`, `lesion_GS`,
  `lesion_ISUP`, `case_ISUP`, `case_csPCa`) are never put in the prompt. PSA density is always computed
  as PSA ÷ volume, because the marksheet's `psad` column is missing for 451 studies and wrong for some.
- Expert lesion masks (`picai_labels/csPCa_lesion_delineations/human_expert/`), used only to score
  the predicted slice: `original` (1295 cases, values = ISUP grade per lesion) put on the T2W grid with
  nearest neighbour and binarized with `>= 2`, plus `Pooch25` (the other 205 positives, binary).
  `resampled` is not used, since it is shifted 1–2.5 slices in some cases (e.g. 10117).
- Whole-gland masks (`picai_labels/anatomical_delineations/whole_gland/AI/Guerbet23`) are made by an
  AI model, not by experts. They are used to crop around the prostate, as an automatic first step of
  the pipeline.

## Method in short

- **Images:** T2W, and optionally ADC and HBV put on the T2W grid (`sitk.Resample`), so slice *i* is the
  same position in every sequence. Optionally every slice is cropped to the same 100 mm square around
  the prostate. Each volume is min-max normalized and every slice is followed by `SLICE {i}`, as in the
  MedGemma 1.5 technical report.
- **Clinical text** (optional): age, PSA, prostate volume and PSA density, before the slices.
- **Answer:** JSON with `csPCa` (YES/NO), `slice` and `box_2d`. Greedy decoding, so runs are reproducible.
  P(YES) is read at the YES/NO token, with the scores computed in 32-bit.
- **Case subsets** (fixed seed): `debug_10` (5 positive, 5 negative) for tuning the prompt, and
  `balanced_100` (50/50) for comparing runs. `balanced_100` has one study per patient, only studies
  with PSA density, and no `debug_10` patients.
- **Image baseline:** the 10th percentile of ADC inside the Guerbet23 gland (low ADC = suspicious).
  The 10th percentile was the only ADC percentile computed, and it was fixed before any AUROC was seen.
  Before that, one positive case (10117, in balanced_100) was inspected: 34% of its lesion voxels lay
  below the 10th percentile of the rest of the gland, and 64% below the 25th.
  One other image baseline was computed in the same pass, the 90th percentile of HBV inside the gland
  (high HBV = suspicious), and it gave AUROC 0.51. No other percentiles or sequences were tried.
- **Statistics:** 95% CIs from 2000 stratified bootstrap resamples (seed 42); differences between runs
  use the same resamples (paired).

## Notebooks

All in `notebooks/`, using the `master_thesis` kernel. Run each from top to bottom.

| Notebook | What it does | Needs |
|---|---|---|
| `medGemma_zero_shot.ipynb` | The main pipeline: loads the volumes, builds the prompt, runs MedGemma on every case of a subset, scores the run and saves it. | GPU |
| `analysis.ipynb` | Computes the numbers in the report from saved runs: AUROC with bootstrap CIs, paired differences, Spearman correlations, the PSA, PSA density and ADC baselines, the cases with more than 85 images, and lesion hits of the predicted slice. | CPU |
| `roc_curves.ipynb` | Plots ROC curves of v2, v5, v7, PSA density and ADC p10 (the other runs are in the AUROC table of `analysis.ipynb`). Run `analysis.ipynb` first to include the ADC curve. | CPU |
| `data_exploration.ipynb` | Checks the marksheet (label counts, clinical values, studies per patient) and the T2W headers (slices, slice size, voxel spacing). | CPU |
| `pixel_inspection.ipynb` | Plots one T2W volume (and ADC/HBV) with its expert lesion mask on top, and compares the `original` and `resampled` masks. | CPU |
| `test.ipynb` | Smoke test: checks that torch sees the GPU, loads MedGemma and asks one question. | GPU |

**A new run** (`medGemma_zero_shot.ipynb`): set the `config` dict in the *Settings* cell (subset,
sequences, cropping, clinical text, a short `note`, ...) and run the whole notebook on a GPU node.
With `"log_run": True` the run gets the next free name (`v1`, `v2`, ...) and is saved; old runs are never
overwritten. With `False` it is a test run and nothing is saved. The case lists are only created if their
files do not exist yet, so rerunning the notebook can not change them.

## Results

Saved in `results/<subset>/` (git-ignored, like `case_subsets/`):

- `v<N>.csv`: one row per case, with the true label, the answer, P(YES), the predicted slice and box,
  and the raw model output. `first_slice` maps the prompt's slice numbers back to T2W numbering
  (`pred_slice + first_slice - 1`), since edge slices not covered by ADC/HBV are left out.
- `v<N>_config.json`: all settings of the run, including the exact prompt texts, model and date.
- `v<N>_scores.json`: sensitivity/specificity counts and AUROC.
- `runs.csv`: one row per run, with its note, what changed since the previous run, and the scores.
- `psa_density_baseline.json`: AUROC of PSA density alone on the subset.
- `adc_p10_baseline.csv`: 10th percentile of ADC inside the prostate per case (from `analysis.ipynb`).
- `roc_curves.png`: the ROC figure (from `roc_curves.ipynb`).

The case IDs of each subset are in `case_subsets/<name>.csv`.

### Runs on balanced_100

| Run | Input |
|---|---|
| v1 | T2W |
| v2 | T2W + clinical text |
| v3 | Black images + clinical text (control) |
| v4 | T2W cropped to 100 mm + clinical text |
| v5 | Clinical text only, no images (control) |
| v6 | Cropped T2W + clinical text, same new wording as v5 |
| v7 | Cropped T2W + ADC + HBV + clinical text |
| v8 | Cropped T2W + ADC + HBV, no clinical text |

## Findings

### debug_10 (prompt tuning)

- Reasoning first (v2) was worse than JSON-only: almost all YES, repetition loops, made-up findings (e.g. T1/PSMA sequences that were never given).
- Black-image control (v4): all 10 answers NO, against 4 YES with real images (v3). So the images change the answer, but the real-image answers are at chance level (sens 2/5, spec 3/5).
- Predicted slices are nearly always 13 or the middle slice, and boxes sit near the image centre, so the localization looks like a default, not a finding.
- Greedy decoding is reproducible: v5 repeated v3 and all 10 raw outputs were identical.
- The chat template joins consecutive text parts with nothing in between. Text that follows other text is therefore put in the same part, after a blank line (fixed in v8).
- The 16-bit scores rounded P(YES) to steps of 0.125 in the YES–NO gap. This was fixed in v7 with 32-bit YES/NO scores.
- Clinical text (v9) shifted scores slightly but didn't change the ranking: AUROC 0.52. On the 9 cases with PSA density (10110 has no volume): PSA density alone 0.65, MedGemma v9 0.55.
- Text-only + reasoning (test run, `max_new_tokens` 1000): MedGemma always reasons first on text-only prompts (`<unused94>thought`), even with a JSON-only question. All answers finished within 377–651 tokens. P(YES) after reasoning is ~0 or ~1, so AUROC is not meaningful for reasoning runs. The reasoning invents age-specific PSA/PSA-density "criteria" for csPCa and doesn't apply them consistently; the answers mostly follow PSA (sens 3/5, spec 1/5).

### balanced_100

- AUROC (95% bootstrap CI): images 0.52 (0.41–0.63, v1), images + clinical 0.53 (0.42–0.64, v2), black images + clinical 0.51 (0.40–0.62, v3). PSA alone 0.69 (0.58–0.79), PSA density alone 0.72 (0.61–0.81). MedGemma image runs are at chance level: every CI contains 0.5.
- Black images gave fewer YES answers (10 against 25–30), so the images change the answer, but not in a way related to cancer.
- P(YES) correlates with PSA and prostate volume (Spearman 0.35–0.49 and 0.26–0.45 across image runs), much less with PSA density (0.04–0.25). Larger glands get a higher P(YES), the opposite of what PSA density does. This is correlational; a test that changes one clinical number at a time would confirm it.
- Cropping to 100 mm around the prostate (v4, otherwise like v2): AUROC 0.50 (0.39–0.62; v4 − v2 −0.03, CI −0.11 to +0.05, not significant). It shifted P(YES) up for all cases (55 YES against 30), but the ranking stayed close to v2 (Spearman 0.72). P(YES) still follows PSA and volume. On the true positives, the predicted slice hit the lesion in 19/28, the same as always picking the slice with the most prostate on those cases (19/28).
- New wording (Question "Does this patient information show…") and blocked reasoning: images + clinical v6 AUROC 0.50 (0.39–0.61), same as v4 (ranking Spearman 0.95), but more YES answers (85 against 55). Predicted slice hits the lesion in 29/41 true positives (baseline on the same cases 26/41).
- Text-only control (v5: clinical text only, no images, reasoning blocked): AUROC 0.65 (95% CI 0.54–0.75), significantly better than the same prompt with images (v5 − v6 +0.14, CI +0.03 to +0.27). P(YES) follows PSA almost exactly (Spearman 0.85), so v5 is close to PSA alone (v5 − PSA −0.05, CI −0.11 to +0.01) and below PSA density (v5 − PSA density −0.08, CI −0.17 to +0.02); neither difference is significant. With images, the link to PSA drops to 0.41: the images add noise rather than information. v5 answers YES in 86/100 cases. (v5's saved config shows the image question, but the text-only question was sent; later runs save the texts actually sent.)
- T2W + ADC + HBV (blocked, cropped, same prompt as v6): with clinical v7 AUROC 0.53 (0.42–0.65; v7 − v6 +0.03, CI −0.05 to +0.12), without clinical v8 0.48 (0.37–0.60). Still significantly below clinical text only (v7 − v5 −0.11, CI −0.21 to −0.01). Fewer YES answers (55 against 85), but the ranking barely changes (Spearman v7–v6 0.75, v7–v8 0.91).
- 6 cases have 29–35 slices, so more than 85 images in one prompt with three sequences (11297 NO; 11361, 10233, 11357, 11299, 11032 YES). Four of the five positives got a high P(YES) (0.72–0.87), so without these 6 the AUROC drops: v7 0.51, v8 0.44 (94 cases).
- P(YES) follows prostate volume also without clinical text, in both uncropped (v1) and cropped (v8) runs
- Localization got worse with diffusion: predicted slice hits the lesion in 15/29 (v7) and 17/31 (v8) true positives, against 18/29 and 20/31 for always picking the slice with the most prostate on the same cases (32/50 on all positives). The box `[500, 500, 800, 800]` is the most common answer (13 times in v7, 16 in v8). Predicted slices are mostly 13, 10, 11 or 15 in every run.
- The signal is in the images: the 10th percentile of ADC inside the Guerbet23 gland alone gives AUROC 0.63 (CI 0.52–0.74), above every MedGemma image run (mask put on the ADC grid with nearest neighbour; low ADC = suspicious).
