# F1 Finishing Position Predictor
**MGSC 401: Statistical Foundations of Data Analytics - Final Project**
*McGill University*

## Overview
This repository contains the code and methodology for predicting the exact finishing position of Formula 1 drivers using only pre-race observable information. The project leverages an Extreme Gradient Boosting (XGBoost) model trained on data from the 2018–2023 seasons. 

By framing the problem as a regression task and utilizing sequential learning architecture, the model accurately predicts a driver's finishing position within three places 80.3% of the time, significantly outperforming a naive baseline heuristic. The project also features a full simulation of the highly contested 2021 World Drivers' Championship to evaluate historical bias and model generalizability.

## Project Structure
The analysis is divided into four main R scripts that should be executed sequentially:

1. **`data_collection_clean.r`**
   - Fetches raw race, qualifying, and standings data via the Ergast API (`f1dataR` package).
   - Performs feature engineering: calculates rolling true overtakes, gap to pole, rolling driver form, and integrates circuit-specific characteristics (e.g., DRS zones, overtaking difficulty).
   - Generates summary statistics and Exploratory Data Analysis (EDA) visualizations.

2. **`xgboost_model.R`**
   - Implements the machine learning pipeline using the `tidymodels` framework.
   - Executes a strict temporal split (Train: 2018-2021, Test: 2022-2023) to prevent data leakage.
   - Tunes hyperparameters (trees, tree depth, learning rate) using 5-fold cross-validation.
   - Evaluates out-of-sample performance, achieving a Mean Absolute Error (MAE) of 2.27 and RMSE of 2.96.

3. **`predict_season2021.R`**
   - Retrains the optimal XGBoost model strictly on 2018-2020 data.
   - Simulates the entire 2021 season race-by-race, converting continuous predictions into standard FIA F1 points.
   - Outputs the simulated final drivers' standings for analysis of temporal biases (e.g., the model's overestimation of the Mercedes low-rake dominance).

4. **`visuals_for_report.R`**
   - Generates publication-ready `ggplot2` visuals used in the final report.
   - Includes the 2021 simulation dumbbell plot, predicted vs. actual scatter plots, and hyperparameter convergence charts.

## Data Source
All Formula 1 data is sourced dynamically using the `f1dataR` package, which queries the Ergast Developer API. The dataset covers 130 individual Grands Prix and approximately 2,500 driver-race observations after filtering out non-finishers.

## Methodology Highlights
- **Algorithm:** Extreme Gradient Boosting (XGBoost) configured for regression.
- **Hyperparameters:** Shallow trees (depth = 4), low learning rate (0.0127), and high volume of sequential trees (799) to capture non-linear racing dynamics without overfitting to stochastic motorsports noise.
- **Dimensionality:** Handled multicollinearity (e.g., qualifying vs. grid position) naturally via tree splits; confirmed feature overlaps using Principal Component Analysis (PCA).

## Authors
- Baptiste Fenon
- Antonin Beranger
