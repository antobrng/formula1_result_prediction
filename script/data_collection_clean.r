# F1 Finishing Position Predictor - Final Project MGSC 401

library(f1dataR)
library(tidyverse)
library(randomForest)
library(rpart)
library(rpart.plot)
library(corrplot)
library(zoo)

COL_FILL   = "#2C6FAC"
COL_ACCENT = "#D64045"
COL_GREY   = "#444444"


# --- data collection ---

seasons  = 2018:2023
all_data = list()

for (season in seasons) {
  schedule = load_schedule(season = season)
  n_rounds = nrow(schedule)
  
  for (round in 1:n_rounds) {
    cat("Season:", season, "| Round:", round, "\n")
    
    # race results
    results = tryCatch(
      load_results(season = season, round = round) %>%
        select(driver_id, constructor_id, grid, position, status, points),
      error = function(e) NULL
    )
    if (is.null(results)) next
    
    # qualifying
    quali = tryCatch(
      load_quali(season = season, round = round) %>%
        select(driver_id, position, q1, q2, q3) %>%
        rename(quali_position = position),
      error = function(e) NULL
    )
    
    # standings BEFORE this race (= standings after previous round)
    if (round > 1) {
      drv_std = tryCatch(
        load_driver_standings(season, round - 1) %>%
          select(driver_id, points, position) %>%
          rename(driver_points_before = points, driver_standing_before = position),
        error = function(e) NULL
      )
      con_std = tryCatch(
        load_constructor_standings(season, round - 1) %>%
          select(constructor_id, points, position) %>%
          rename(constructor_points_before = points, constructor_standing_before = position),
        error = function(e) NULL
      )
    } else {
      drv_std = NULL
      con_std = NULL
    }
    
    # merge everything for this race
    race_df = results
    if (!is.null(quali))   race_df = race_df %>% left_join(quali, by = "driver_id")
    if (!is.null(drv_std)) race_df = race_df %>% left_join(drv_std, by = "driver_id")
    if (!is.null(con_std)) race_df = race_df %>% left_join(con_std, by = "constructor_id")
    
    race_df = race_df %>%
      mutate(season = season, round = round, circuit_id = schedule$circuit_id[round])
    
    all_data[[paste(season, round, sep = "_")]] = race_df
  }
}

df_raw = bind_rows(all_data)
names(df_raw)
save(df_raw, file = "Documents/MGSC401/final/data/f1_raw.RData")

# --- compute rolling true overtake from RAW data (includes DNFs) ---

overtake_df <- df_raw %>%
  mutate(
    position = as.numeric(position),
    grid = as.numeric(grid),
    is_dnf = ifelse(status == "Finished" | grepl("Lap", status), 0, 1)
  ) %>%
  group_by(season, round) %>%
  arrange(grid) %>%
  mutate(
    dnfs_ahead = lag(cumsum(is_dnf), default = 0),
    effective_grid = grid - dnfs_ahead,
    true_places_gained = effective_grid - position
  ) %>%
  ungroup() %>%
  arrange(season, round) %>%
  group_by(driver_id) %>%
  mutate(
    rolling_true_overtake = lag(rollmeanr(true_places_gained, k = 5, fill = NA))
  ) %>%
  ungroup() %>%
  select(season, round, driver_id, rolling_true_overtake)


# --- feature engineering ---

time_to_sec = function(t) {
  if (is.na(t) || t == "" || t == "NA") return(NA)
  parts = strsplit(as.character(t), ":")[[1]]
  if (length(parts) == 2) return(as.numeric(parts[1]) * 60 + as.numeric(parts[2]))
  return(as.numeric(parts[1]))
}

circuit_info = tribble(
  ~circuit_id,       ~overtaking_score, ~street_circuit, ~drs_zones,
  "albert_park",     30, 1, 4,
  "bahrain",         45, 0, 3,
  "shanghai",        40, 0, 2,
  "baku",            40, 1, 2,
  "catalunya",       25, 0, 2,
  "monaco",          10, 1, 1,
  "villeneuve",      35, 0, 3,
  "ricard",          30, 0, 2,
  "silverstone",     35, 0, 2,
  "spielberg",       35, 0, 3,
  "red_bull_ring",   35, 0, 3,
  "hockenheimring",  35, 0, 2,
  "hungaroring",     15, 0, 1,
  "spa",             50, 0, 2,
  "monza",           55, 0, 2,
  "marina_bay",      20, 1, 3,
  "sochi",           35, 1, 2,
  "suzuka",          25, 0, 1,
  "americas",        35, 0, 2,
  "rodriguez",       40, 0, 3,
  "interlagos",      50, 0, 2,
  "yas_marina",      35, 0, 2,
  "mugello",         20, 0, 1,
  "nurburgring",     30, 0, 1,
  "portimao",        30, 0, 1,
  "imola",           20, 0, 1,
  "losail",          30, 0, 2,
  "jeddah",          45, 1, 3,
  "miami",           35, 1, 3,
  "zandvoort",       15, 0, 1,
  "istanbul",        35, 0, 2,
  "vegas",           45, 1, 3,
  "las_vegas",       45, 1, 3
)

df = df_raw %>%
  mutate(position = as.numeric(position),
         grid     = as.numeric(grid),
         points   = as.numeric(points)) %>%
  filter(status == "Finished" | grepl("Lap", status))


# compute standings from results (no need for standings API)
df = df %>%
  arrange(season, round) %>%
  group_by(season, driver_id) %>%
  mutate(driver_points_before = cumsum(lag(points, default = 0))) %>%
  ungroup()

# constructor points = sum of both drivers' cumulative points
con_pts = df %>%
  group_by(season, round, constructor_id) %>%
  summarise(constructor_points_before = sum(driver_points_before), .groups = "drop")

df = df %>% left_join(con_pts, by = c("season", "round", "constructor_id"))

# rank them
df = df %>%
  group_by(season, round) %>%
  mutate(
    driver_standing_before      = rank(-driver_points_before, ties.method = "min"),
    constructor_standing_before = dense_rank(-constructor_points_before)
  ) %>%
  ungroup()

# gap to pole
if ("q3" %in% names(df)) {
  df = df %>%
    rowwise() %>%
    mutate(best_time_sec = time_to_sec(
      case_when(!is.na(q3) & q3 != "" ~ q3,
                !is.na(q2) & q2 != "" ~ q2,
                TRUE ~ q1)
    )) %>%
    ungroup() %>%
    group_by(season, round) %>%
    mutate(gap_to_pole = best_time_sec - min(best_time_sec, na.rm = TRUE)) %>%
    ungroup()
} else {
  df$gap_to_pole = NA
}

df = df %>%
  mutate(quali_position = ifelse(is.na(as.numeric(quali_position)), grid, as.numeric(quali_position)))

# rolling avg finish last 3 races
df = df %>%
  arrange(season, round) %>%
  group_by(driver_id) %>%
  mutate(driver_avg_finish_l3 = lag(rollmeanr(position, k = 3, fill = NA))) %>%
  ungroup()

# races remaining
races_per_season = df %>% group_by(season) %>% summarise(max_round = max(round))
df = df %>%
  left_join(races_per_season, by = "season") %>%
  mutate(races_remaining = max_round - round) %>%
  select(-max_round)

# circuit info
df = df %>% left_join(circuit_info, by = "circuit_id")

# fill NAs
df = df %>%
  mutate(
    overtaking_score     = replace_na(overtaking_score, median(overtaking_score, na.rm = T)),
    street_circuit       = replace_na(street_circuit, 0),
    drs_zones            = replace_na(drs_zones, 2),
    gap_to_pole          = ifelse(is.na(gap_to_pole) | is.infinite(gap_to_pole),
                                  median(gap_to_pole, na.rm = T), gap_to_pole),
    driver_avg_finish_l3 = replace_na(driver_avg_finish_l3, median(position, na.rm = T))
  )

# merge rolling true overtake
df = df %>% left_join(overtake_df, by = c("season", "round", "driver_id"))

# fill NA for rolling_true_overtake (first 5 races per driver have no history)
df = df %>%
  mutate(rolling_true_overtake = replace_na(rolling_true_overtake, 0))

features = c("grid", "gap_to_pole", "quali_position",
             "constructor_points_before", "driver_points_before",
             "driver_avg_finish_l3", "rolling_true_overtake",
             "overtaking_score", "street_circuit", "drs_zones",
             "round", "races_remaining")

df_clean = df %>%
  select(all_of(c("position", features, "season", "driver_id",
                  "constructor_id", "circuit_id",
                  "constructor_standing_before"))) %>%
  drop_na(position, grid)

save(df_clean, file = "Documents/MGSC401/final/data/f1_data_clean.RData")
# load("f1_data_clean.RData")  # This loads df_clean into environment

# --- EDA ---

library(stargazer)

# clean label mapping for plots
label_map = c(
  "position" = "Finishing Position",
  "grid" = "Grid Position",
  "gap_to_pole" = "Gap to Pole (s)",
  "quali_position" = "Qualifying Position",
  "constructor_points_before" = "Constructor Points",
  "driver_points_before" = "Driver Points",
  "driver_avg_finish_l3" = "Avg Finish (Last 3)",
  "rolling_true_overtake" = "True Overtake (Rolling)",
  "overtaking_score" = "Overtaking Score",
  "street_circuit" = "Street Circuit",
  "drs_zones" = "DRS Zones",
  "round" = "Round",
  "races_remaining" = "Races Remaining"
)


# Table 1: summary statistics
summary_df = df_clean %>% select(all_of(c("position", features)))
names(summary_df) = label_map[names(summary_df)]

stargazer(as.data.frame(summary_df), type = "html", summary = TRUE,
          title = "Table 1: Summary Statistics",
          out = "table1_summary.html")


# fig 1 - finishing positions
ggplot(df_clean, aes(x = position)) +
  geom_histogram(binwidth = 1, fill = COL_FILL, color = "white", alpha = 0.88) +
  scale_x_continuous(breaks = 1:20) +
  labs(title = "Figure 1: Distribution of Finishing Positions",
       subtitle = paste0("n = ", nrow(df_clean), " (2018-2023, DNFs excluded)"),
       x = "Finishing Position", y = "Number of Races") +
  theme_minimal()
ggsave("Documents/MGSC401/final/fig1_position_dist.png", width = 8, height = 5)


# fig 2 - grid vs finish
ggplot(df_clean, aes(x = grid, y = position)) +
  geom_jitter(alpha = 0.15, width = 0.3, height = 0.3, color = COL_FILL) +
  geom_abline(slope = 1, intercept = 0, color = COL_ACCENT, linewidth = 1, linetype = "dashed") +
  labs(title = "Figure 2: Grid Position vs. Finishing Position",
       subtitle = "Below the line = positions gained",
       x = "Grid Position", y = "Finishing Position") +
  theme_minimal()
ggsave("Documents/MGSC401/final/fig2_grid_vs_finish.png", width = 7, height = 6)


# fig 3 - constructor tier boxplot
df_clean = df_clean %>%
  mutate(constructor_tier = factor(
    case_when(constructor_standing_before <= 3 ~ "Top 3",
              constructor_standing_before <= 7 ~ "Midfield",
              TRUE ~ "Backmarkers"),
    levels = c("Top 3", "Midfield", "Backmarkers")))

ggplot(df_clean %>% filter(!is.na(constructor_tier)),
       aes(x = constructor_tier, y = position, fill = constructor_tier)) +
  geom_boxplot(alpha = 0.8, outlier.alpha = 0.3) +
  scale_fill_manual(values = c(COL_ACCENT, COL_FILL, COL_GREY)) +
  labs(title = "Figure 3: Finishing Position by Constructor Tier",
       x = "Constructor Tier", y = "Finishing Position") +
  theme_minimal() + theme(legend.position = "none")
ggsave("Documents/MGSC401/final/fig3_constructor_tier.png", width = 7, height = 5)


# fig 4 - correlation heatmap with clean labels
cor_data = df_clean %>% select(all_of(c("position", features)))
names(cor_data) = label_map[names(cor_data)]
cor_mat = cor(cor_data, use = "complete.obs")

png("Documents/MGSC401/final/fig4_correlation.png", width = 900, height = 800)
corrplot(cor_mat, method = "color", type = "lower", tl.col = "black", tl.cex = 0.7,
         addCoef.col = "black", number.cex = 0.7,
         title = "Figure 4: Correlation Matrix", mar = c(0,0,2,0))
dev.off()

