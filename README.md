# Climate-sensitivity-case-ML
Machine learning classifier predicting climate-sensitive cases from age, year, weather and location data. Finding: age and year drive predictions, weather adds no measurable signal.

---

## Key finding

> Age and calendar year predict climate sensitivity (ROC-AUC about 0.82). Temperature, rainfall and location add no measurable signal in this dataset.

A model using only **weather** features scored ROC-AUC 0.502, which is random. A model using only **age, year and gender** matched the full 14-feature model.

---

## Project overview

| Item | Detail |
|---|---|
| Task | Binary classification |
| Target | `is_climate_sensitive` (65.1% positive, 34.9% negative) |
| Train data | 3,146 rows (80% train / 20% validation split) |
| Test data | 1,030 rows (no target column, predictions only) |
| Features (14) | `age`, `gender`, `zone`, `latitude`, `longitude`, `avg/max/min_temperature`, `precipitation`, year, month and day from `deathdate`, temperature range, and age group. `location` is used only for grouped cross-validation and the leakage check. |
| Final model | Tuned Hist Gradient Boosting, 14 features, threshold 0.45 |

---

## Workflow

1. **Problem definition:** target, features, and metrics chosen for an imbalanced problem
2. **Data understanding and EDA:** distributions, outliers, class balance, relationships with the target
3. **Cleaning:** parsed dates, dropped the `ID` column, and left missing values to the pipeline's imputers
4. **Feature engineering:** year, month and day from the date, temperature range, age groups
5. **Preprocessing pipeline:** median imputing and scaling for numbers, mode imputing and one-hot encoding for categories, all inside the pipeline so nothing leaks from validation or test
6. **Baselines and model comparison:** Dummy, Logistic Regression, Random Forest, Hist Gradient Boosting, compared with stratified 5-fold cross-validation
7. **Hyperparameter tuning:** `RandomizedSearchCV` scored on ROC-AUC
8. **Validation checks:** grouped cross-validation by location, leakage checks, bootstrap confidence interval
9. **Threshold selection** from cross-validated predictions
10. **Interpretation:** permutation importance and feature-set ablations
11. **Test predictions** after checking the test data against train

---

## Results

### Why F1 was misleading

The positive class is 65.1% of the data, so a rule that predicts "climate sensitive" for every row scores **F1 = 0.788**. My first models scored 0.77 to 0.80 on F1, which is no better than that rule. I switched to metrics that do not reward predicting the majority class: ROC-AUC, PR-AUC, balanced accuracy and MCC.

### Model performance

| Check | ROC-AUC | PR-AUC |
|---|---|---|
| Cross-validation, tuned Hist Gradient Boosting | 0.813 | 0.888 |
| Grouped cross-validation (unseen locations) | 0.819 | 0.895 |
| Validation set | 0.833 (95% CI 0.80 to 0.863) | 0.900 |
| PR-AUC of a random model | n/a | 0.651 |

Validation agrees with cross-validation, and the model holds up on locations it has not seen.

### Classification at threshold 0.45 (validation set)

| Class | Precision | Recall |
|---|---|---|
| Not sensitive | 0.60 | 0.82 |
| Sensitive | 0.88 | 0.71 |

Balanced accuracy 0.763, MCC 0.502.

I lowered the threshold from 0.58 to 0.45 to catch more climate-sensitive cases (recall 0.61 to 0.71) at the cost of more false alarms. Balanced accuracy and MCC are nearly unchanged, so this is a trade-off choice, not a gain in overall accuracy. A higher threshold suits cases where false alarms are costly.

### Which features matter

| Feature set (cross-validated) | ROC-AUC | PR-AUC |
|---|---|---|
| All features | 0.813 | 0.888 |
| **Age + year + gender** | **0.820** | **0.892** |
| Age only | 0.770 | 0.837 |
| **Weather only** | **0.502** | **0.651** |
| Everything except age | 0.582 | 0.711 |

Permutation importance agrees: `age` dominates (about 0.30 drop in ROC-AUC), `death_year` is second (about 0.08), and the temperature, rainfall, latitude, longitude and zone features contribute about zero.

### Patterns in the data

**Age.** Climate sensitivity falls steadily with age:

| Age group | Share climate sensitive | Cases |
|---|---|---|
| 0 to 18 | 81.6% | 1,890 |
| 19 to 35 | 51.7% | 265 |
| 36 to 50 | 52.4% | 246 |
| 51 to 65 | 39.8% | 191 |
| Above 65 | 29.2% | 554 |

**Year.** The rate falls over time, from about 0.77 in 2009 to about 0.46 to 0.54 in 2019 to 2021. It falls within every age group, so it is not an artefact of a changing age mix. In 2019 to 2022 children made up a larger share of cases (80%), which would push the overall rate up, yet it went down. The data cannot say why. Changes in how cases were recorded or classified are one possibility, and a real change in the underlying causes is another.

---

## Data leakage checks

- No rows shared between the training and validation sets
- No duplicate feature rows across the split; 13 location-and-date pairs (about 2%) shared, which is minor
- Grouped cross-validation by `location` gave scores equal to ordinary cross-validation, so the model is not memorising places
- Early in the project a validation score of 0.851 came out about 0.07 higher than cross-validation. This was traced to validation rows being used when they should not have been. After refitting on the training split only, validation was 0.833, consistent with cross-validation.
- Test text labels (`male`, `female`) did not match train (`Male`, `Female`), so the encoder would have treated every test row as unknown gender. The labels were aligned before predicting.

---

## Limitations

- **Moderate predictive power.** ROC-AUC of about 0.83 means good ranking, not certainty for individual cases. It suits screening or prioritising, not individual decisions.
- **Misses some sensitive cases.** At threshold 0.45 the model finds about 71% of climate-sensitive cases.
- **Weather data is coarse.** The data comes from one small region with little variation (average temperature standard deviation about 1.1 C), so weather may simply not separate cases at this level of detail.
- **Age is strongly tied to the label.** The model mostly reflects how the dataset is composed. The results do not show that age causes climate sensitivity.
- **The year effect is unexplained** and may reflect changes in recording rather than climate. The model is only valid for the period seen in training (2007 to 2022) and should not be used to predict later years.
- **Test performance is unmeasured.** The test file has no target. Validation results are the best estimate, and test coordinates were shifted slightly from train (about 1.4 standard deviations in latitude), although the model barely uses them.

---

## Next steps

- Use the simpler **age + year + gender** model, which scored as well as the full model
- Build exposure features: weather in the weeks before each event, and deviation from each location's seasonal norm
- Investigate the recorded decline in the sensitivity rate with the data owners
- Report Logistic Regression coefficients for interpretability, since it scored close to the tuned model

---

## Repository contents

| File | Description |
|---|---|
| `DSA_CLIMATE.ipynb` | Full notebook: EDA, cleaning, modelling, evaluation |
| `predictions.csv` | Test predictions (`ID`, `is_climate_sensitive`) |

## How to run

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
jupyter notebook DSA_CLIMATE_restored.ipynb
```

Set `TRAIN_PATH` and `TEST_PATH` at the top of the notebook to your own CSV locations.

## Tools

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, joblib
