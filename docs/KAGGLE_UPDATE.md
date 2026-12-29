# Kaggle pages to update (not edited by this pass)

Kaggle was not edited. Paste from `docs/KAGGLE_WRITEUP_READY.md` (same text as `docs/KAGGLE_WRITEUP.md`). Word count is about 1,483, under the 1,500-word limit.

## 1. Writeup

Page: the submitted Main Track writeup for PawPledge, "Sponsor the Shelter Pets Who Wait the Longest".

Replace the writeup body with `docs/KAGGLE_WRITEUP_READY.md`. Exact text changes versus the previous repo writeup:

1. In section 3, replace "In practice, 73.0% of the animals in the model's top risk decile really did wait more than 100 days" with the starter-data wording, and add the bootstrap 95% intervals (top-decile rate 70.6% to 75.3%; calibrated ROC AUC 0.796 to 0.811) and the isotonic tie range (71.8% to 74.1%).
2. Add the subsection **Starter profiles in the app**: deployed in-sample ROC AUC 0.993 and in-sample top-decile observed rate 99.7%, versus cross-validated ROC AUC 0.803. Say the app ranks starter profiles by the 5-fold out-of-fold score.
3. Add the subsection **Repeated descriptions**: 1,179 held-out rows share a description with training; description-grouped raw ROC AUC 0.792 versus 0.804; top-decile rate 69.6% versus 74.1%.
4. In section 4, replace the cold first-visit transfer **810 KB** (222 KB shell, 577 KB model, 11 KB profiles) with **823,993 bytes** (805 KiB, 824 KB), made up of a 215 KiB app shell, the 577 KiB model and 12 KiB of starter profiles. The monthly transfer figures stay about 0.83 GB per 1,000 MAU, and the free-tier range stays about 120,000 MAU.
5. In section 6, add that the model has not been tested on later shelter outcomes.

Headline CV numbers did not change: 14,652 profiles, 27.2% long-wait, calibrated ROC AUC 0.803, PR AUC 0.615, Brier 0.150, top-10% lift 2.68x, top-decile rate 73.0%.

## 2. Notebook

Page: https://www.kaggle.com/code/bambangbayuaji/pawpledge-modeling-validation-browser-parity

Upload the re-executed `notebooks/pawpledge_modeling_and_validation.ipynb`. Changes:

- Limitations no longer say the app-shell size is an assumption. They now record the rebuilt cold first visit of 823,993 gzip bytes (805 KiB).
- Limitations now state that deployed scores on starter profiles are in-sample (ROC AUC 0.993) versus cross-validated ROC AUC 0.803, and that a description-grouped check lowers raw ROC AUC from 0.804 to 0.792.
- The embedded `train_longwait.py` now writes `held_out_risk_calibrated` and `held_out_fold` into `sample_pets.json`.

## 3. Media gallery

The repo images were retaken on 29 December 2026 from the live app at https://pawpledge-two.vercel.app and now show the 5-fold held-out scores. They replace the earlier files under the same names:

- `docs/media/cover.png`
- `docs/media/screenshots/01_home.png` and `docs/media/screenshots/02_home_bm.png` (English and Bahasa Melayu home queue)
- `docs/media/screenshots/04_pledge_replay.png` and `docs/media/screenshots/05_pledge_bot.png`
- `docs/media/screenshots/07_dashboard.png` (full page, now 1440 × 1837 to include the held-out score explanation, all 20 rows and the simulated ledger)
- `docs/media/screenshots/08_benchmarks.png` and `docs/media/screenshots/09_mobile_home.png`

The top of the queue now shows Unnamed dog at 95.5%, We Are No.1 To 7 at 66.7% and Mummy at 62.6%. Puppies is 49.6% and ECRU is 49.4%. There are 21 high or critical profiles.

If the Kaggle gallery still shows the old queue percentages (for example Puppies at 80.2%), replace those gallery images with the files listed above. Images that were uploaded directly to Kaggle, including images inserted into the writeup body, also need to be uploaded again manually. Kaggle was not edited in this pass. The demo video was not re-recorded, so it still shows the previous in-sample queue scores.
