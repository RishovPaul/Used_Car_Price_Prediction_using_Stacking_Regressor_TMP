# Used_Car_Price_Prediction_using_Stacking_Regressor_TMP
Used car price prediction for the Indian market on 15,411 CarDekho listings using a Stacking Regressor that combines Random Forest, Gradient Boosting and XGBoost with a RidgeCV meta-model. Covers feature engineering, model comparison, tuning and a price prediction pipeline. Test R²: 0.921. Built with Python and scikit-learn.
# Used Car Price Prediction using a Stacking Regressor

A supervised regression project that estimates the fair selling price of a used car in India by combining Random Forest, Gradient Boosting and XGBoost in a stacked ensemble.

## Table of Contents

1. [Problem Statement](#problem-statement)
2. [Dataset](#dataset)
3. [Tech Stack](#tech-stack)
4. [Project Workflow](#project-workflow)
5. [Exploratory Data Analysis](#exploratory-data-analysis)
6. [Data Cleaning and Feature Engineering](#data-cleaning-and-feature-engineering)
7. [Data Preprocessing](#data-preprocessing)
8. [Base Model Selection](#base-model-selection)
9. [Stacking Regressor](#stacking-regressor)
10. [Price Prediction Pipeline](#price-prediction-pipeline)
11. [Key Insights and Outcome](#key-insights-and-outcome)
12. [Limitations and Next Steps](#limitations-and-next-steps)

## Problem Statement

The used car market in India is dynamic, fragmented and decentralized. Prices vary widely with factors such as brand, age, engine capacity, fuel efficiency and market conditions. Individual sellers and small dealerships lack a standardized, data-driven benchmark. Overpricing leads to long listing times and lost sales, while underpricing causes direct financial loss.

The objective is to build an end-to-end machine learning model that estimates the selling price of a used car. A Stacking Regressor is used to capture non-linear relationships and interactions between features.

## Dataset

The data is in `cardekho_imputated.csv`, with 15,411 listings. It covers 32 brands and 120 models and has no missing values.

| Feature | Description |
| --- | --- |
| `car_name` | Full name of the car |
| `brand` | Brand of the car |
| `model` | Model of the car |
| `vehicle_age` | Years since the car was bought |
| `km_driven` | Distance driven in kilometers |
| `seller_type` | Dealer, Individual or Trustmark Dealer |
| `fuel_type` | Petrol, Diesel, CNG, LPG or Electric |
| `transmission_type` | Manual or Automatic |
| `mileage` | Kilometers per litre |
| `engine` | Engine capacity in cc |
| `max_power` | Maximum power in BHP |
| `seats` | Number of seats |
| `selling_price` | Listed sale price in rupees (target) |

The file also contains an `Unnamed: 0` index column, which is removed before modeling.

## Tech Stack

- Language: Python
- Data analysis: pandas, NumPy
- Visualization: Matplotlib, Seaborn
- Modeling, stacking and tuning: scikit-learn, XGBoost
- Model saving: joblib

## Project Workflow

1. Import the libraries and dataset.
2. Check for duplicates and invalid values.
3. Create new features and explore the data.
4. Split, encode and scale the data.
5. Compare regression models and select the top three.
6. Tune the selected models.
7. Build and evaluate the Stacking Regressor.
8. Predict the price of a sample car.

## Exploratory Data Analysis

| Aspect | Observation |
| --- | --- |
| Selling price | Heavily right-skewed; median ₹5,56,000, with a few cars near ₹4 crore |
| Vehicle age | Median of 6 years |
| Kilometers driven | Median of 50,000 km |
| Fuel type | Petrol and Diesel dominate |
| Transmission | About 79% of cars are manual |
| Brands | Maruti and Hyundai have the most listings |

## Data Cleaning and Feature Engineering

- Duplicate rows are checked.
- Two rows with invalid seat counts are removed, leaving 15,409 listings.
- Selling price, kilometers driven and vehicle age are checked for invalid values; none are found.

Four features are created:

| Feature | Definition |
| --- | --- |
| `age_x_log_km` | Vehicle age multiplied by the log of kilometers driven |
| `power_to_engine` | Maximum power divided by engine capacity |
| `power_per_seat` | Maximum power divided by number of seats |
| `mileage_x_engine` | Mileage multiplied by engine capacity |

## Data Preprocessing

1. `car_name` and the index column are dropped.
2. The data is split 80:20 into training (12,327 rows) and test (3,082 rows) sets.
3. `brand` and `model` are target encoded using mean prices from the training data only.
4. `seller_type`, `fuel_type` and `transmission_type` are one-hot encoded.
5. Numerical features are standardized with `StandardScaler`, fitted on the training data.

The final data has 19 features.

## Base Model Selection

Eight models are compared with default settings.

| Model | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
| --- | --- | --- | --- | --- |
| XGBoost | 0.992 | 0.930 | 2,07,520 | 87,599 |
| Random Forest | 0.983 | 0.929 | 2,08,753 | 90,627 |
| Gradient Boosting | 0.968 | 0.928 | 2,10,585 | 1,02,384 |
| Decision Tree | 0.999 | 0.900 | 2,47,678 | 1,15,353 |
| K-Neighbors | 0.898 | 0.866 | 2,86,816 | 1,05,977 |
| Ridge | 0.841 | 0.755 | 3,87,895 | 1,86,795 |
| Linear Regression | 0.841 | 0.755 | 3,87,907 | 1,86,845 |
| Lasso | 0.841 | 0.755 | 3,87,913 | 1,86,853 |

XGBoost, Random Forest and Gradient Boosting are selected. They combine two different ensemble approaches, bagging and boosting.

## Stacking Regressor

### Tuning the base models

Each model is tuned with Randomized Search (20 combinations, 5-fold cross-validation, scored by R²).

| Model | Best settings |
| --- | --- |
| Random Forest | 500 trees, maximum depth 15, 7 features per split |
| Gradient Boosting | 100 trees, maximum depth 5, learning rate 0.1, subsample 0.8, minimum samples to split 20 |
| XGBoost | 200 trees, maximum depth 5, learning rate 0.2, subsample 0.8, column sample 0.5, L1 0.1, L2 1.5 |

### Ensemble design

| Part | Choice |
| --- | --- |
| Base models | Tuned Random Forest, Gradient Boosting and XGBoost |
| Meta-model | `RidgeCV`, which learns how to combine their predictions |
| Cross-validation | 5 folds |

### Results

| Metric | Training | Test |
| --- | --- | --- |
| R² | 0.961 | 0.921 |
| RMSE (₹) | 1,81,490 | 2,19,782 |

## Price Prediction Pipeline

The model, scaler, encoding maps and column list are saved with joblib. The function `predict_car_price` applies the same preprocessing to a new car and returns its estimated price.

| Input | Value |
| --- | --- |
| Brand and model | Maruti Swift |
| Age and distance | 5 years, 40,000 km |
| Fuel and transmission | Petrol, Manual |
| Engine, power, mileage | 1197 cc, 81.8 BHP, 20 kmpl |
| Seller and seats | Individual, 5 |
| Predicted price | ₹4,44,025 |

## Key Insights and Outcome

Outcome: a stacked price estimation model with a test R² of 0.921 and a reusable prediction pipeline.

Insights:

- Tree-based ensembles perform much better than the linear models, which indicates non-linear pricing patterns.
- The stacked model did not improve on the individual ensembles, which scored about 0.93 on the test set with default settings.
- A more complex model is not automatically a better one.

## Limitations and Next Steps

Limitations:

- Training performance is higher than test performance, so there is some overfitting.
- Prices are listed prices and may differ from final sale prices.
- The data does not include car condition, location or service history.
- The model's predictions are not explained with feature importance or SHAP.
- The prediction function does not handle brands or models absent from the training data.

Next steps:

- Compare each tuned base model with the stacked model on the test set.
- Try other meta-models and base model combinations.
- Add explainability and handle unseen brands and models.
