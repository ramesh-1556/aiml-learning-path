# W2D2: Feature Engineering Notes (Titanic)

## Encoding trade-offs
| Encoder | Use for | Trade-off |
|---|---|---|
| LabelEncoder | Target labels | Assigns alphabetical integers; implies a false order if used on features |
| OneHotEncoder | Unordered categories (sex, embarked) | No false order; many columns when categories are many |
| OrdinalEncoder | Ordered categories (class: Third < Second < First) | Compact; assumes the order and equal spacing are meaningful |

## Scalers
- StandardScaler: mean 0, standard deviation 1.
- MinMaxScaler: range 0 to 1 on training data; one extreme value squeezes the rest.
- RobustScaler: uses median and IQR; suits skewed columns such as fare.
- Scaling changes the axis values, not the shape of the distribution.

## Top 5 features (ANOVA F-test, training data only)
| Feature | Why it likely matters |
|---|---|
| sex_male | Women survived at a much higher rate |
| class | Higher classes had better survival and access to lifeboats |
| fare | Related to class and cabin location |
| alone | Passengers travelling alone survived less often |
| embarked_C | Cherbourg passengers included many first-class travellers |

F-scores measure one feature at a time and only linear separation. They do not prove cause.

## Viva answers
1. **OneHot vs Ordinal:** OneHot for categories with no order; Ordinal when the order is real.
2. **StandardScaler and outliers:** mean and standard deviation are pulled by extreme values, so normal points get compressed. RobustScaler uses median and IQR.
3. **Feature leakage:** training uses information unavailable at prediction time (e.g. the `alive` column, which copies the target). Prevent it by dropping such columns, splitting first, fitting on training data only and using a Pipeline.

Note: the script imputes before splitting because the project task asks for a fully cleaned CSV. In a production model, put imputation inside the Pipeline.

## Self-review checklist
- [ ] Script runs without errors on my machine
- [ ] Zero missing values in cleaned_dataset.csv
- [ ] Plot and feature scores checked
- [ ] 2 or more commits pushed
- [ ] 2 or more CIA interactions completed
- [ ] I can answer the viva questions in my own words
