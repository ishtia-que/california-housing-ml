# California Housing Value Prediction

Predict median housing values for California census block groups and compare a linear baseline, a random forest, and a clustering-based baseline. This portfolio project began as a machine-learning course assignment.

[View the notebook](california_housing_ml.ipynb)

## Data and method

The starting dataset contains 20,640 block groups and is based on the 1990 census. Each row describes a block group. The CSV includes `ocean_proximity` and 207 missing bedroom counts. See the [dataset documentation](https://github.com/ageron/data/blob/main/housing/README.md) and [download the matching CSV](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv).

1. Examined correlations, geographic patterns, and differences by ocean proximity.
2. Excluded 965 observations at the recorded target ceiling of $500,001. Added an age-cap indicator and ratios for rooms, bedrooms, and population.
3. Split the remaining 19,675 rows into 15,740 training rows and 3,935 test rows. Fitted median imputation, scaling, and one-hot encoding inside each model pipeline.
4. Compared linear regression and a 300-tree random forest against a K-means baseline that assigns each test row its cluster’s mean training value.

## Held-out results

| Model | R² | RMSE | MAE |
| --- | ---: | ---: | ---: |
| Linear regression | 0.597 | $63,368 | $46,881 |
| Random forest | 0.790 | $45,727 | $30,334 |
| K-means with cluster means | 0.025 | $98,595 | — |

The random forest reduced RMSE by **27.8%** relative to linear regression. Its training R² was 0.971, so the train–test gap is worth investigating. K-means formed geographically distinct groups with a silhouette score of 0.314, but the groups explained little of the variation in price on the test set.

The results describe a single random split of historical, below-cap observations. A geographic holdout would test whether the model generalizes to regions it did not see during training.

## Run locally

1. Download `housing.csv` from the link above and place it beside the notebook.
2. From the repository directory, run:

   ```bash
   python -m pip install -r requirements.txt
   python -m jupyter lab california_housing_ml.ipynb
   ```

3. Run all cells from top to bottom. The random forest and clustering experiments take the longest.

All code cells were rerun against the linked dataset and reproduced the results above.

**Author** Ishtiaque Ahmed
