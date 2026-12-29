# PawPledge: Sponsor the Shelter Pets Who Wait the Longest

**Live app:** https://pawpledge-two.vercel.app · **Code:** https://github.com/profit44/pawpledge · **Notebook:** https://www.kaggle.com/code/bambangbayuaji/pawpledge-modeling-validation-browser-parity · **Demo video (2:30):** https://youtu.be/iHip_Bcs4j0

![PawPledge cover](media/cover.png)

## 1. Problem and product

About 27.2% of the 14,652 starter adoption profiles were not adopted within 100 days. Shelters have limited promotion budget, and donors cannot see which animals are likely to be overlooked. PawPledge is a static web app, in English and Bahasa Melayu, that turns this into fundraising through three connected loops:

1. **Sponsor a Long-Waiter (main track).** A calibrated LightGBM model scores each listing's probability of waiting more than 100 days, ranks the shelter queue, explains the main risk drivers in plain language, and suggests profile changes through a what-if simulator. Sponsors pledge RM 5, RM 15 or RM 30 to a specific animal.
2. **Pledge Paws (community engagement).** People log daily care for their own pet with a fresh photo. The browser checks the photo and runs anti-bot scoring. Each verified log triggers a simulated RM 2.00 sponsor match that goes to the highest-risk long-waiting shelter pet, and builds streaks and badges.
3. **Photo Coach and Adoption Page Builder (premium feature).** Any uploaded photo is checked on the device for sharpness, exposure, contrast and framing. Rescuers then build a shareable adoption card and a printable care card, with an optional simulated RM 9 Premium Rescue Pack.

All machine learning runs in the browser. There is no inference server, no paid API, and photos never leave the device.

![Sponsor a Long-Waiter queue ranked by predicted long-wait risk](media/screenshots/01_home.png)
![Pledge Paws rejects an exact photo replay](media/screenshots/04_pledge_replay.png)

## 2. Who pays and how money reaches shelters

- **Community sponsors** pay pledges for named long-waiters.
- **Corporate sponsors** (simulated partners with invented names: *KopiKucing Roasters*, *Selangor Vet Care Fund*, *Bintang Pet Foods*) match verified care logs.
- **Rescuers** can buy the optional Premium Rescue Pack.

Proposed flow: the payer pays through a licensed Malaysian payment gateway, and the funds are held for the named shelter or rescuer. They are released against care receipts (food, veterinary treatment, vaccination). Every movement appears in a transparent Rescuer Ledger that can be exported as CSV or JSON.

**Simulated hooks:** every checkout, pledge, sponsor match and premium upgrade in the demo is labelled **SIMULATED**. No real payment is processed, and the ledger is stored only in the visitor's browser. No real brand logos are used.

## 3. Data science and validation

**Long-wait model.** The target is P(AdoptionSpeed = 4), meaning not adopted within 100 days. The model is a 400-tree LightGBM (up to 63 leaves per tree) on 114 features: tabular fields, description statistics, and 48 TF-IDF plus truncated-SVD components from the description text, with the SVD stored at 8 bits. Isotonic calibration was selected over Platt scaling by out-of-fold Brier score. We used stratified 5-fold cross-validation and compared against a majority baseline, logistic regression and tabular-only LightGBM.

| Model | ROC AUC | PR AUC | Brier | Top-10% lift |
|---|---|---|---|---|
| Majority baseline | 0.500 | 0.272 | 0.198 | 0.99x |
| Logistic regression | 0.745 | 0.514 | 0.168 | 2.28x |
| LightGBM, tabular only | 0.770 | 0.560 | 0.161 | 2.45x |
| **PawPledge (text plus calibration)** | **0.803** | **0.615** | **0.150** | **2.68x** |

In the starter data, 73.0% of the animals in the model's top risk decile had AdoptionSpeed = 4 (not adopted within 100 days), compared with a 27.2% base rate. A bootstrap 95% interval for that top-decile rate is 70.6% to 75.3%, and for the calibrated ROC AUC it is 0.796 to 0.811. Isotonic calibration creates ties, so the top-decile rate can range from 71.8% to 74.1% depending on how ties at the cutoff are broken; 73.0% uses a stable sort. The text features carry 62.6% of the total split gain. The raw score before calibration reaches ROC AUC 0.804 and a 2.72x lift.

**Error analysis.** Dogs are ranked better than cats (AUC 0.830 vs 0.766). Calibration gaps stay within about 1.5 points across age groups. By state, Selangor (n = 8,522, gap +0.011) and Kuala Lumpur (n = 3,750, gap +0.008) are well calibrated. Johor is over-predicted by 4 points, and Pulau Pinang is under-predicted by 3 points. Sabah (n = 22), Sarawak (n = 13), Labuan (n = 3) and Kelantan (n = 14) are too small for reliable estimates.

**What-if simulator.** Each suggestion edits the profile and re-scores it with the same model, so the change shown is the exact model difference. These are associations, not proven causal effects.

**Starter profiles in the app.** The 50 profiles in the demo queue are rows from this training set. The deployed model, fitted on all 14,652 profiles, separates those same rows much more sharply than cross-validation: in-sample ROC AUC 0.993, and 99.7% of its in-sample top decile were long waits. The app therefore ranks the starter queue, the dashboard and the Pledge Paws priority by each profile's 5-fold out-of-fold score, and shows the deployed-model score only as a labelled in-sample comparison. A profile typed into "Test a fresh profile" is scored by the deployed model.

**Repeated descriptions.** 1,179 of the 14,652 held-out rows share an identical description with a row in their training fold. Keeping identical descriptions inside one fold lowers the raw-score ROC AUC from 0.804 to 0.792 and the top-decile long-wait rate from 74.1% to 69.6%. Some repeats are short boilerplate such as "for adoption", so this is a sensitivity check, not proof that every repeat is the same animal.

**Browser parity.** The TypeScript engine is a line-by-line port of a standard-library Python reference. It uses Python's Unicode rules for tokenisation, which are stored as a 6 KB table of differences. On all 500 reference rows, the largest absolute difference from LightGBM is 1.1e-9. The median inference time measured in headless Chrome is about 0.2 ms per profile, and a full recompute with what-ifs takes about 1 ms.

**Photo Coach.** A ridge model on the 12 Pawpularity attributes is honest about its limits: its 5-fold RMSE is about 20.6, no better than predicting the mean. Only the **Blur** flag is statistically significant. The coach therefore relies on measured pixel diagnostics, using Laplacian variance for blur, and uses the attribute model only for directional tips.

![Photo Coach flags a blurry photo and the Adoption Page Builder shows the care card](media/screenshots/06_photo_coach.png)

**Anti-bot validation.** The scorer combines six signals: exact dHash replay, near-duplicate replay (Hamming distance of 6 or less), bursts, timing regularity, a daily cap, and session anomalies. It was tuned on 2,000 synthetic device histories and tested on 2,000 different ones. The held-out results are F1 0.980, ROC AUC 0.988 and a 1.0% false-positive rate on humans. The synthetic near-replay bots were caught 94.7% of the time. At submission level the rule is stricter: the very first exact replay, whose 64-bit dHash is identical to an earlier photo from the same device, is rejected straight away, while device-level labelling still needs repeated duplicates so one honest re-share does not flag the logger. Judges can try exact, cropped near-duplicate and burst attacks live in the app. The TypeScript scorer matches the Python version exactly on 300 random histories and on 300 submission cases.

## 4. Operating cost and margin

The production build was measured in headless Chrome over gzip. A cold first visit to the home page transfers **823,993 bytes** (805 KiB, 824 KB), made up of a 215 KiB app shell including route prefetching, the 577 KiB model and 12 KiB of starter profiles. Later sessions only revalidate, which we assume costs about 1 KB.

| Scenario per 1,000 MAU | Net funds (assumed) | PawPledge hosting plus inference | API alternative (cheapest listed) |
|---|---|---|---|
| Low | $55.20 | **$0.00** (0.83 GB transfer) | $0.38 |
| Base | $277.50 | **$0.00** (0.83 GB transfer) | $1.13 |
| High | $866.00 | **$0.00** (0.84 GB transfer) | $2.25 |

![Rescuer Dashboard with the transparent simulated ledger](media/screenshots/07_dashboard.png)

At base usage, the free tier's 100 GB monthly transfer would last until roughly 120,000 MAU, so hosting costs $0 within that range. For comparison, the API option would need fewer than one paid pledge per 1,000 MAU to cover its cost. Browser inference removes that cost entirely and keeps photos private. Funding figures are scenario assumptions, not observed revenue.

## 5. Compliance and data

PawPledge never scrapes or queries PetFinder.my. The starter profiles come from the PetFinder.my Adoption Prediction dataset (Kaggle, 2019), and the photo attributes come from the Pawpularity dataset (Kaggle, 2021). No starter photos are shipped; the app uses illustrated SVG badges or photos the user uploads.

## 6. Limitations

- The model is trained on 2019 listings, so it needs re-validation on current data. It has not been tested on later shelter outcomes.
- What-if effects are associational.
- The anti-bot benchmark is synthetic.
- Payments are simulated.
- The dHash check can be evaded by heavily altered images, so production should add server-side rate limits.

## 7. AI disclosure

AI coding assistants were used to help write code, tests and documentation. All metrics come from executed notebooks and automated tests in the repository.
