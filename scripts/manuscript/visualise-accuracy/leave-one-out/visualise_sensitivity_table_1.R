library(tidyverse)
library(ggh4x)

##################################################
## Set working directory and load accuracy data ##
##################################################

# Helper function to find working directory
get_script_dir <- function() {
  # Case 1: RStudio
  if (interactive() && requireNamespace("rstudioapi", quietly = TRUE)) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) return(dirname(path))
  }
  # Case 2: Rscript / source()
  args <- commandArgs(trailingOnly = FALSE)
  file_arg <- grep("^--file=", args, value = TRUE)
  if (length(file_arg) > 0) {
    return(dirname(normalizePath(sub("^--file=", "", file_arg))))
  }
  # Fallback
  getwd()
}

script_dir <- get_script_dir()
df <- read_csv(file.path(script_dir, "results/table_1_sensitivity.csv"))

# Not included in Table 1
df <- df[!df$contrast == "ED visits Y/N | informed, immunity linking Y", ]

# (0, 1) --> only exclude 1 season + comment horizon line below
# (0, 2) --> exclude 2 seasons + uncomment horizon line below
# (0, 3) --> exclude 3 seasons + uncomment horizon line below
df <- df[df$N_excluded_seasons %in%  c(0, 5), ]
#df <- df[!df$N_excluded_seasons == 1, ]

# Comment this line to show the horizons panel
df <- df[df$included_horizon == "0,1,2,3", ]

# Remove helper column
df <- subset(df, select = -N_excluded_seasons)

#################
## Format data ##
#################

plot_data <- df %>%
  mutate(
    included_horizon = as.character(included_horizon),
    excluded_seasons = as.character(excluded_seasons),
    
    # Label the type of sensitivity analysis
    analysis_type = case_when(
      !is.na(excluded_seasons) & excluded_seasons != "none" ~
        "Season omitted",
      !is.na(included_horizon) & included_horizon != "0,1,2,3" ~
        "Forecast horizon included",
      TRUE ~ "Original"
    ),
    
    analysis_label = case_when(
      analysis_type == "Original" ~ "All seasons, all horizons",
      analysis_type == "Season omitted" ~
        excluded_seasons,
      included_horizon %in% c("0,1,2", "0, 1, 2") ~
        "Horizons 0–2",
      included_horizon == "0" ~ "Horizon 0",
      included_horizon == "1" ~ "Horizon 1",
      included_horizon == "2" ~ "Horizon 2",
      included_horizon == "3" ~ "Horizon 3",
      TRUE ~ paste("Horizons", included_horizon)
    ),
    
    # Shorter labels for plotting
    contrast_group = case_when(
      str_detect(contrast, "^informed vs") ~
        "Historical training",
      str_detect(contrast, "^immunity chaining") ~
        "Immunity linking",
      str_detect(contrast, "^ED visits") ~
        "ED visits",
      str_detect(contrast, "SIR-1S / SIR-2S") ~
        "1 vs 2 strains",
      str_detect(contrast, "SIR-1S / SIR-3S") ~
        "1 vs 3 strains",
      str_detect(contrast, "SIR-2S / SIR-3S") ~
        "2 vs 3 strains",
      TRUE ~ contrast
    )
  )

# Get the default-analysis reference value
reference_value <- plot_data %>%
  filter(
    included_horizon == "none",
    excluded_seasons == "none"
  ) %>%
  pull(diff_percent)

########################
## Make visualisation ##
########################

# Set the order of the main contrast panels
contrast_levels <- c(
  "Historical training",
  "Immunity linking",
  "ED visits",
  "1 vs 2 strains",
  "1 vs 3 strains",
  "2 vs 3 strains"
)

plot_data <- plot_data %>%
  mutate(
    contrast_group = factor(
      contrast_group,
      levels = contrast_levels
    ),
    analysis_type = factor(
      analysis_type,
      levels = c(
        "Original",
        "Season omitted",
        "Forecast horizon included"
      )
    )
  )

# Order season-omission labels chronologically
season_levels <- plot_data %>%
  filter(analysis_type == "Season omitted") %>%
  distinct(excluded_seasons) %>%
  arrange(excluded_seasons) %>%
  pull(excluded_seasons)

# Explicit ordering for horizon analyses.
# The first factor level appears at the bottom of the y-axis.
horizon_levels <- c(
  "Horizons 0–2",
  "Horizon 3",
  "Horizon 2",
  "Horizon 1",
  "Horizon 0"
)

plot_data <- plot_data %>%
  mutate(
    analysis_label = factor(
      analysis_label,
      levels = c(
        "All seasons, all horizons",
        season_levels,
        horizon_levels
      )
    )
  )


########################
## Custom x-axis ranges
########################

# Customize the limits independently for each contrast.
# Ensure the limits encompass all confidence intervals
# in the corresponding column.

x_scales <- list(
  contrast_group == "Historical training" ~
    scale_x_continuous(limits = c(-38, 2)),
  
  contrast_group == "Immunity linking" ~
    scale_x_continuous(limits = c(-15, 20)),
  
  contrast_group == "ED visits" ~
    scale_x_continuous(limits = c(-15, 20)),
  
  contrast_group == "1 vs 2 strains" ~
    scale_x_continuous(limits = c(-15, 20)),
  
  contrast_group == "1 vs 3 strains" ~
    scale_x_continuous(limits = c(-15, 20)),
  
  contrast_group == "2 vs 3 strains" ~
    scale_x_continuous(limits = c(-15, 20))
)

plot_data <- plot_data %>%
  mutate(
    marker_group = case_when(

      str_detect(contrast, "^SIR-1S / SIR-2S.*ED visits Y") ~
        "1 vs 2 strains, ED visits Y",
      str_detect(contrast, "^SIR-1S / SIR-2S.*ED visits N") ~
        "1 vs 2 strains, ED visits N",
      
      str_detect(contrast, "^SIR-1S / SIR-3S.*ED visits Y") ~
        "1 vs 3 strains, ED visits Y",
      str_detect(contrast, "^SIR-1S / SIR-3S.*ED visits N") ~
        "1 vs 3 strains, ED visits N",
      
      str_detect(contrast, "^SIR-2S / SIR-3S.*ED visits Y") ~
        "2 vs 3 strains, ED visits Y",
      str_detect(contrast, "^SIR-2S / SIR-3S.*ED visits N") ~
        "2 vs 3 strains, ED visits N",
      
      TRUE ~ contrast_group
    ),
    marker_shape = case_when(
      str_detect(marker_group, "ED visits Y$") ~ "ED visits Y",
      str_detect(marker_group, "ED visits N$") ~ "ED visits N",
      marker_group == "ED visits, no immunity linking" ~ "ED visits N",
      marker_group == "ED visits, with immunity linking" ~ "ED visits Y",
      TRUE ~ "Other"
    )
  )

#############################
## Function to create plot ##
#############################

make_sensitivity_plot <- function(data, ed_condition, ed_condition_alt) {
  
  # Keep all non-strain contrasts, but select only the
  # requested ED-visits condition for strain contrasts.
  plot_subset <- data %>%
    filter(
      !str_detect(contrast, "^SIR-"),
      !str_detect(contrast, "^ED visits") |
        contrast == paste0(
          "ED visits Y/N | informed, immunity linking ",
          ifelse(ed_condition == "Y", "N", "N")
        )
    )
  
  # Add strain comparisons for the selected condition.
  strain_data <- data %>%
    filter(
      str_detect(contrast, "^SIR-"),
      str_detect(contrast, paste0("ED visits ", ed_condition, "$"))
    )
  
  plot_subset <- bind_rows(plot_subset, strain_data)
  
  ggplot(plot_subset, aes(x = diff_percent, y = analysis_label)) +
    geom_vline(
      xintercept = 0,
      linetype = "dashed",
      colour = "grey50"
    ) +
    geom_errorbar(
      aes(xmin = lower, xmax = upper, colour = marker_group),
      orientation = "y",
      width = 0.2
    ) +
    geom_point(
      aes(colour = marker_group, shape = marker_shape),
      size = 2
    ) +
 
    facet_grid(
      analysis_type ~ contrast_group,
      scales = "free",
      space = "free_y",
      labeller = labeller(
        contrast_group = c(
          "Historical training" = "Historical training",
          "Immunity linking" = "Immunity linking",
          "ED visits" = "ED\nIL=False",
          "1 vs 2 strains" = paste0("1 vs. 2 strains\nIL=False, ED=", ed_condition_alt),
          "1 vs 3 strains" = paste0("1 vs. 3 strains\nIL=False, ED=", ed_condition_alt),
          "2 vs 3 strains" = paste0("2 vs. 3 strains\nIL=False, ED=", ed_condition_alt)
        ),
        analysis_type = c(
          "Original" = "Original",
          "Season omitted" = "Season(s) left out",
          "Forecast horizon" = "Alternative horizons"
        )
      )
    ) +
    
    facetted_pos_scales(x = x_scales) +
    scale_colour_manual(
      values = c(
        "1 vs 2 strains, ED visits Y" = "#0072B2",
        "1 vs 2 strains, ED visits N" = "#D55E00",
        "1 vs 3 strains, ED visits Y" = "#0072B2",
        "1 vs 3 strains, ED visits N" = "#D55E00",
        "2 vs 3 strains, ED visits Y" = "#0072B2",
        "2 vs 3 strains, ED visits N" = "#D55E00",
        "Historical training" = "black",
        "Immunity linking" = "black",
        "ED visits" = "black"
      ),
      drop = FALSE
    ) +
    scale_shape_manual(
      values = c(
        "ED visits Y" = 16,
        "ED visits N" = 17,
        "Other" = 16
      ),
      drop = FALSE
    ) +
    labs(
      x = "Change in relative WIS (%)",
      y = NULL,
      colour = NULL,
      shape = "Condition",
    ) +
    theme_bw(base_size = 10) +
    theme(
      strip.text = element_text(face = "bold"),
      axis.text.y = element_text(size = 7),
      axis.text.x = element_text(size = 8),
      panel.grid.minor = element_blank(),
      legend.position = "none",
      panel.grid.major = element_blank()
    ) +
    force_panelsizes(
      rows = unit(c(0.25, 1, 1), "null")
    )
}

#############################
## Create and save figures ##
#############################

p_ed_yes <- make_sensitivity_plot(plot_data, "Y", "True")
p_ed_no  <- make_sensitivity_plot(plot_data, "N", "False")

ggsave(
  "results/sensitivity_analysis_ED_visits_Y_A4.pdf",
  plot = p_ed_yes,
  width = 8.27,
  height = 11.69/2,
  units = "in"
)

ggsave(
  "results/sensitivity_analysis_ED_visits_N_A4.pdf",
  plot = p_ed_no,
  width = 8.27,
  height = 11.69/2,
  units = "in"
)