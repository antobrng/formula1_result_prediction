#simulating the 2021 formula 1 season
# ferrari overrated because of Vettel in the previous years
library(knitr) 

cat("\n=== Starting 2021 Championship Simulation ===\n")

# 1. Create the specific 2021 Time Split
# Train only on data BEFORE 2021 to prevent data leakage
load("~/Documents/MGSC401/final/data/f1_data_clean.RData")  # loads df_clean
f1_data_clean <- df_clean  # rename for consistency

sim_train <- f1_data_clean %>% filter(season <= 2020)
sim_test  <- f1_data_clean %>% filter(season == 2021)

# 2. Re-fit the model using our known best hyperparameters
# (We reuse the recipe and workflow we already built)
# NOTE: This script requires xgb_wf and best_params from xgboost_model.R
# Make sure to run xgboost_model.R first or load those objects
sim_wf <- finalize_workflow(xgb_wf, best_params)
sim_model <- fit(sim_wf, data = sim_train)

# 3. Generate Predictions for every 2021 race
sim_preds <- predict(sim_model, new_data = sim_test) %>%
  bind_cols(sim_test %>% select(season, round, driver_id, constructor_id, position))

# 4. Convert Continuous Predictions to F1 Points!
# We group by each race, rank the drivers based on the model's predicted finish, 
# and award standard F1 points (25 for 1st, 18 for 2nd, etc.)
simulated_season <- sim_preds %>%
  group_by(season, round) %>%
  # Sort drivers within this specific race by their predicted position
  arrange(.pred) %>%
  mutate(
    # Rank them 1 to 20
    predicted_rank = row_number(),
    
    # Award F1 Points based on predicted rank
    sim_points = case_when(
      predicted_rank == 1 ~ 25,
      predicted_rank == 2 ~ 18,
      predicted_rank == 3 ~ 15,
      predicted_rank == 4 ~ 12,
      predicted_rank == 5 ~ 10,
      predicted_rank == 6 ~ 8,
      predicted_rank == 7 ~ 6,
      predicted_rank == 8 ~ 4,
      predicted_rank == 9 ~ 2,
      predicted_rank == 10 ~ 1,
      TRUE ~ 0
    ),
    
    # Calculate what points they ACTUALLY got for comparison
    actual_points = case_when(
      position == 1 ~ 25,
      position == 2 ~ 18,
      position == 3 ~ 15,
      position == 4 ~ 12,
      position == 5 ~ 10,
      position == 6 ~ 8,
      position == 7 ~ 6,
      position == 8 ~ 4,
      position == 9 ~ 2,
      position == 10 ~ 1,
      TRUE ~ 0
    )
  ) %>%
  ungroup()

# 5. Aggregate the Final Championship Standings
predicted_championship <- simulated_season %>%
  group_by(driver_id, constructor_id) %>%
  summarise(
    Predicted_Points = sum(sim_points),
    Actual_Points = sum(actual_points),
    Races_Predicted_To_Win = sum(predicted_rank == 1),
    Actual_Wins = sum(position == 1),
    .groups = "drop"
  ) %>%
  arrange(desc(Predicted_Points)) %>%
  mutate(Predicted_Championship_Pos = row_number()) %>%
  arrange(desc(Actual_Points)) %>%
  mutate(Actual_Championship_Pos = row_number()) %>%
  # Reorder columns for readability
  select(driver_id, constructor_id, Predicted_Championship_Pos, Actual_Championship_Pos, 
         Predicted_Points, Actual_Points, Races_Predicted_To_Win)

# 6. Print the Results
cat("\n=== 2021 Simulated Final Standings (Top 10) ===\n")
print(head(predicted_championship %>% arrange(Predicted_Championship_Pos), 10))

write.csv(predicted_championship, "Documents/MGSC401/final/data/2021_simulation_results.csv", row.names = FALSE)