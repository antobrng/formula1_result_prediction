library(tidyverse)
library(tidymodels)
library(xgboost)
library(zoo)

# load clean data
load("Documents/MGSC401/final/data/f1_data_clean.RData")  # loads df_clean
f1_clean <- df_clean  # rename for consistency with original script


# split train and test sets temporally
train_data <- f1_clean %>% filter(season <= 2021)
test_data  <- f1_clean %>% filter(season >= 2022)

# create recipe
xgb_recipe <- recipe(position ~ ., data = train_data) %>%
  # set metadata as ids
  update_role(season, round, new_role = "ID") %>%
  # impute missing numeric values with median
  step_impute_median(all_numeric_predictors()) %>%
  # handle categorical variables
  step_novel(all_nominal_predictors()) %>% 
  step_dummy(all_nominal_predictors(), one_hot = TRUE)

# define model specification
xgb_spec <- boost_tree(
  trees = tune(),
  tree_depth = tune(),
  learn_rate = tune()
) %>%
  set_engine("xgboost") %>%
  set_mode("regression")

# create workflow
xgb_wf <- workflow() %>%
  add_recipe(xgb_recipe) %>%
  add_model(xgb_spec)

# cross validation setup
set.seed(123)
cv_folds <- vfold_cv(train_data, v = 5)

# create hyperparameter grid
xgb_grid <- grid_latin_hypercube(
  trees(range = c(200, 800)),
  tree_depth(range = c(3, 8)),
  learn_rate(range = c(-3, -1)), 
  size = 15
)

cat("Starting Cross-Validation Tuning...\n")

# tune model
tune_res <- tune_grid(
  xgb_wf,
  resamples = cv_folds,
  grid = xgb_grid,
  control = control_grid(save_pred = TRUE)
)

# finalize and fit best model
best_params <- select_best(tune_res, metric = "rmse")
cat("\nBest Hyperparameters Found:\n")
print(best_params)

final_wf <- finalize_workflow(xgb_wf, best_params)
final_model <- fit(final_wf, data = train_data)

#tests
test_preds <- predict(final_model, new_data = test_data) %>%
  bind_cols(test_data %>% select(position, grid, driver_id, constructor_id, season, round))

# convert to discrete finishing positions
test_preds <- test_preds %>%
  # Group by each specific race
  group_by(season, round) %>%
  # Sort drivers by their predicted continuous value (lowest number = fastest)
  arrange(.pred) %>%
  # Assign an integer rank 1 through N based on that sorting
  mutate(predicted_integer = row_number()) %>%
  ungroup()

# Calculate Baseline Metrics
cat("\n=== Baseline Metrics ===\n")
cat(sprintf("Baseline RMSE: %.3f\n", sqrt(mean((test_preds$grid - test_preds$position)^2))))
cat(sprintf("Baseline MAE: %.3f\n", mean(abs(test_preds$grid - test_preds$position))))

# output RMSE and MAE (Now comparing Integer to Integer!)
cat("\n=== XGBoost Model Metrics ===\n")
xgb_metrics <- metric_set(yardstick::rmse, yardstick::mae)
test_results <- xgb_metrics(test_preds, truth = position, estimate = predicted_integer)
print(test_results)

# calculate accuracy
test_preds <- test_preds %>%
  mutate(
    # Calculate error using the new discrete integer prediction
    error = predicted_integer - position,
    within_3 = ifelse(abs(error) <= 3, 1, 0)
  )

w3_accuracy <- mean(test_preds$within_3) * 100
cat(sprintf("\nAccuracy Within 3 Places: %.1f%%\n", w3_accuracy))


# save model and predictions
save(final_model, file = "Documents/MGSC401/final/data/xgb_final_model.RData")
save(test_preds, file = "Documents/MGSC401/final/data/xgb_test_predictions.RData")

# create a clean CSV of the predictions for easy viewing
write.csv(test_preds, "Documents/MGSC401/final/data/xgb_test_predictions.csv", row.names = FALSE)
