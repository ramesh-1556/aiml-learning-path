# W1D4: Exploratory Data Analysis (Titanic)

## Five observations
1. The data has 891 rows and 12 columns (7 numeric, 5 text) and no duplicate rows.
2. Missing values: Cabin 687 (77.1%), Age 177 (19.9%), Embarked 2 (0.2%).
3. Only 38% of passengers in this data survived, so the target is moderately imbalanced.
4. Fare is highly right-skewed: median 14.45, mean 32.20, maximum 512.33.
5. Survival differs sharply by sex (female 74.2%, male 18.9%) and class (1st 63.0%, 2nd 47.3%, 3rd 24.2%).

## EDA narrative
The Titanic training data describes 891 passengers across 12 columns. The goal is to understand what relates to survival before building a model. Only 38% survived, so a model that always predicts death would already score about 62% accuracy. Any classifier must beat that baseline.

Sex and passenger class show the clearest differences. Women survived far more often than men, and survival fell steadily from first to third class. Fare is related to class, so these two features carry overlapping information.

Several things look suspicious. Fifteen passengers paid a fare of zero, which may mean free travel or unrecorded values. The maximum fare of 512.33 is far above the median of 14.45. Ticket values repeat, suggesting group bookings, so Fare may be a group total rather than a per-person price. PassengerId is only an identifier and was excluded from the numeric plots.

Before modelling, fill Age using the median by class and sex, fill the two missing Embarked values with the mode, and replace Cabin with a has-cabin flag. Apply a log transform to Fare and consider a family-size feature from SibSp and Parch. Imputation values must be learned from training data only, to avoid leakage.

## Self-review checklist
- [ ] Scripts run from a clean clone
- [ ] describe, info and isnull output captured
- [ ] Three plots saved in outputs/
- [ ] Narrative read and understood
- [ ] CIA code review done (at least 2 interactions logged)
- [ ] Pushed to the public repo
