#visuals for the report 
library(tidyverse)
library(tidymodels)
library(ggplot2)

# Set a clean theme for all plots
theme_set(theme_minimal(base_size = 14))

#Dumbbell Plot (2021 Simulation Biases)

# Load the saved simulation results
cat("Generating Graph 1: 2021 Championship Dumbbell Plot...\n")

# Load the saved simulation results
sim_results <- read.csv("Documents/MGSC401/final/data/2021_simulation_results.csv")

# Filter to top 15 drivers and remove the first name/underscore
sim_results_top <- sim_results %>%
  arrange(Actual_Championship_Pos) %>%
  head(15) %>%
  mutate(driver_id = str_remove(driver_id, ".*_"))

# Create the Dumbbell Plot
p1 <- ggplot(sim_results_top) +
  # Draw the connecting line between predicted and actual
  geom_segment(aes(y = reorder(driver_id, Actual_Points), yend = reorder(driver_id, Actual_Points),
                   x = Predicted_Points, xend = Actual_Points), 
               color = "grey70", linewidth = 1.5) +
  # Add the Actual Points dots
  geom_point(aes(y = driver_id, x = Actual_Points, color = "Actual Points"), size = 4) +
  # Add the Predicted Points dots
  geom_point(aes(y = driver_id, x = Predicted_Points, color = "Predicted Points"), size = 4) +
  # Colors and formatting
  scale_color_manual(values = c("Actual Points" = "black", "Predicted Points" = "firebrick")) +
  labs(title = "Figure 9: 2021 Driver Championship Projection",
       subtitle = "Visualizing the model's training bias toward Mercedes and Ferrari",
       x = "Championship Points",
       y = "Driver",
       color = "Legend") +
  theme(legend.position = "bottom",
        panel.grid.major.y = element_blank())

print(p1)
ggsave("Documents/MGSC401/final/plots/graph_1_simulation_gap.png", plot = p1, width = 10, height = 6)


#Predicted vs. Actual Finish (Test Set)

# Load the test set predictions
load("Documents/MGSC401/final/data/xgb_test_predictions.RData")  # loads test_preds

# Create the Scatter Plot with 45-degree line
p2 <- ggplot(test_preds, aes(x = position, y = predicted_integer)) +
  # Use jitter to prevent dots from stacking perfectly on top of each other
  geom_jitter(alpha = 0.4, color = "dodgerblue4", width = 0.3, height = 0.3, size = 2) +
  # Add the 45-degree "Perfect Prediction" line
  geom_abline(slope = 1, intercept = 0, color = "red", linetype = "dashed", linewidth = 1.2) +
  scale_x_continuous(breaks = seq(1, 20, by = 2)) +
  scale_y_continuous(breaks = seq(1, 20, by = 2)) +
  labs(title = "Figure 8: Out-of-Sample Predictive Accuracy",
       subtitle = "Model predictions vs actual race classifications (2022-2023)",
       x = "Actual Finishing Position",
       y = "Predicted Finishing Position") +
  theme(panel.grid.minor = element_blank())

print(p2)
ggsave("Documents/MGSC401/final/plots/graph_2_predicted_vs_actual.png", plot = p2, width = 8, height = 6)

#Hyperparameter Convergence (RMSE vs Trees)

cat("Generating Graph 3: Tuning Convergence...\n")

# Extract the RMSE metrics from the tune_res object (which is already in your environment)
# NOTE: This script requires tune_res from xgboost_model.R
# Make sure to run xgboost_model.R first
tune_metrics <- collect_metrics(tune_res) %>%
  filter(.metric == "rmse")

# Create the convergence plot
p3 <- ggplot(tune_metrics, aes(x = trees, y = mean)) +
  geom_point(aes(color = as.factor(tree_depth)), size = 3, alpha = 0.7) +
  # Add a smoothing line to show the general trend of error dropping
  geom_smooth(method = "loess", se = FALSE, color = "black", linetype = "dashed") +
  labs(title = "Figure 7: Hyperparameter Tuning Convergence",
       subtitle = "Model error decreases as sequential trees are added (5-Fold CV)",
       x = "Number of Sequential Trees",
       y = "Root Mean Squared Error (RMSE)",
       color = "Tree Depth") 

print(p3)
ggsave("Documents/MGSC401/final/plots/graph_3_tuning_convergence.png", plot = p3, width = 8, height = 5)

cat("\nAll graphs generated and saved to your data folder!\n")