library(dplyr)
library(tidyr)
library(stringr)
library(purrr)
library(readr)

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
df <- read_csv(file.path(script_dir, "accuracy.csv"))

# exclude a season
df <- df[!df$season == "2014-2015", ]

# extract number of strains
data <- df %>%
  mutate(
    strains = as.integer(
      str_extract(model, "(?<=SIR-)\\d+(?=S)")
    ),
    informed = as.logical(informed),
    ED_visits = as.logical(ED_visits),
    immunity_linking = as.logical(immunity_linking)
  )

###################################################
## Define the four players & all 4! permutations ##
###################################################

players <- c(
  "informed",
  "ED_visits",
  "immunity_linking",
  "strains"
)

permutations <- expand.grid(
  p1 = players,
  p2 = players,
  p3 = players,
  p4 = players,
  stringsAsFactors = FALSE
) %>%
  filter(
    p1 != p2,
    p1 != p3,
    p1 != p4,
    p2 != p3,
    p2 != p4,
    p3 != p4
  )


####################################################################
## Build utility lookup table                                     ##
## Utility = -gmean(rel WIS), so positive values mean improvement ##
####################################################################

get_utility_table <- function(data) {
  
  data %>%
    group_by(
      informed,
      ED_visits,
      immunity_linking,
      strains
    ) %>%
    summarise(
      gmean_relative_WIS = exp(
        mean(log(relative_WIS_nonstationary), na.rm = TRUE)
      ),
      utility = -gmean_relative_WIS,
      .groups = "drop"
    )
}


#################################################################
## Compute all coalition values                                ##
##                                                             ##
## Start from the baseline:                                    ##
## informed = FALSE                                            ##
## ED_visits = FALSE                                           ##
## immunity_linking = FALSE                                    ##
## strains = 1                                                 ##
##                                                             ##
## For players included in the coalition, switch to the target ##
## configuration.                                              ##
#################################################################


coalition_value <- function(
    coalition,
    target,
    V
) {
  
  state <- list(
    informed = FALSE,
    ED_visits = FALSE,
    immunity_linking = FALSE,
    strains = 1
  )
  
  if (length(coalition) > 0) {
    for (p in coalition) {
      state[[p]] <- target[[p]]
    }
  }
  
  V %>%
    filter(
      informed == state$informed,
      ED_visits == state$ED_visits,
      immunity_linking == state$immunity_linking,
      strains == state$strains
    ) %>%
    pull(utility)
}


#######################################################################
## Function to calculate Shapley values for ONE target configuration ##
#######################################################################

calculate_shapley <- function(target, V) {
  
  phi <- setNames(numeric(length(players)), players)
  
  for (player in players) {
    
    marginal_contributions <- numeric(nrow(permutations))
    
    for (i in seq_len(nrow(permutations))) {
      
      order <- as.character(permutations[i, ])
      
      player_position <- match(player, order)
      
      # Players appearing before the player
      preceding_players <- if (player_position == 1) {
        character(0)
      } else {
        order[seq_len(player_position - 1)]
      }
      
      v_before <- coalition_value(
        preceding_players,
        target,
        V
      )
      
      v_after <- coalition_value(
        c(preceding_players, player),
        target,
        V
      )
      
      marginal_contributions[i] <-
        v_after - v_before
    }
    
    phi[player] <- mean(marginal_contributions)
  }
  
  # Baseline utility
  baseline_utility <- coalition_value(
    character(0),
    target,
    V
  )
  
  # Target utility
  target_utility <- coalition_value(
    players,
    target,
    V
  )
  
  total_improvement <- target_utility - baseline_utility
  
  tibble(
    phi_informed = phi["informed"],
    phi_ED_visits = phi["ED_visits"],
    phi_immunity_linking = phi["immunity_linking"],
    phi_strains = phi["strains"],
    utility = target_utility,
    total_improvement = total_improvement,
    shapley_sum = sum(phi)
  )
}

##############################################
## Calculate relative Shapley contributions ##
##############################################

add_relative_shapley <- function(results) {
  
  results %>%
    mutate(
      phi_informed_rel = if_else(
        total_improvement != 0,
        phi_informed / total_improvement,
        NA_real_
      ),
      
      phi_ED_visits_rel = if_else(
        total_improvement != 0,
        phi_ED_visits / total_improvement,
        NA_real_
      ),
      
      phi_immunity_linking_rel = if_else(
        total_improvement != 0,
        phi_immunity_linking / total_improvement,
        NA_real_
      ),
      
      phi_strains_rel = if_else(
        total_improvement != 0,
        phi_strains / total_improvement,
        NA_real_
      )
    )
}

#########################################
## Define the 24 target configurations ##
#########################################

targets <- expand.grid(
  informed = c(FALSE, TRUE),
  ED_visits = c(FALSE, TRUE),
  immunity_linking = c(FALSE, TRUE),
  strains = c(1, 2, 3)
) %>%
  as_tibble()


#####################################################
## Function to calculate the complete 24-row table ##
#####################################################

calculate_all_shapley <- function(data) {
  
  V <- get_utility_table(data)
  
  results <- targets %>%
    mutate(
      result = pmap(
        list(
          informed,
          ED_visits,
          immunity_linking,
          strains
        ),
        function(
    informed,
    ED_visits,
    immunity_linking,
    strains
        ) {
          
          target <- list(
            informed = informed,
            ED_visits = ED_visits,
            immunity_linking = immunity_linking,
            strains = strains
          )
          
          calculate_shapley(target, V)
        }
      )
    ) %>%
    unnest(result)
  
  # Check Shapley efficiency
  results <- results %>%
    mutate(
      check = total_improvement - shapley_sum
    )
  
  results
}

#####################
## Point estimates ##
#####################

shapley_point <- calculate_all_shapley(data) %>%
  add_relative_shapley()

###########################################################
## Function to run paired bootstrap over reference dates ##
###########################################################

set.seed(12345)

n_boot <- 500

reference_dates <- unique(data$reference_date)

n_dates <- length(reference_dates)

# One bootstrap replicate
bootstrap_one <- function(i) {
  
  # Sample reference dates WITH replacement
  sampled_dates <- sample(
    reference_dates,
    size = n_dates,
    replace = TRUE
  )
  
  # Give every sampled date a bootstrap copy.
  #
  # IMPORTANT:
  # We retain every row belonging to each date, meaning all
  # horizons and all model/configuration combinations remain
  # paired within that date.
  boot_data <- map_dfr(
    seq_along(sampled_dates),
    function(j) {
      
      data %>%
        filter(reference_date == sampled_dates[j])
    }
  )
  
  # Recalculate the entire Shapley decomposition
  result <- calculate_all_shapley(boot_data) %>%
    add_relative_shapley()
  
  result %>%
    mutate(bootstrap = i)
}


###################
## Run bootstrap ##
###################

bootstrap_results <- map_dfr(
  seq_len(n_boot),
  bootstrap_one
)

#################################
## Construct bootstrap 95% CIs ##
#################################

safe_quantile <- function(x, prob) {
  x <- x[is.finite(x)]
  
  if (length(x) == 0) {
    return(NA_real_)
  }
  
  unname(quantile(x, probs = prob, names = FALSE))
}

bootstrap_ci <- bootstrap_results %>%
  group_by(
    informed,
    ED_visits,
    immunity_linking,
    strains
  ) %>%
  summarise(
    phi_informed_lower =
      quantile(phi_informed, 0.025, na.rm = TRUE),
    
    phi_informed_upper =
      quantile(phi_informed, 0.975, na.rm = TRUE),
    
    phi_ED_visits_lower =
      quantile(phi_ED_visits, 0.025, na.rm = TRUE),
    
    phi_ED_visits_upper =
      quantile(phi_ED_visits, 0.975, na.rm = TRUE),
    
    phi_immunity_linking_lower =
      quantile(phi_immunity_linking, 0.025, na.rm = TRUE),
    
    phi_immunity_linking_upper =
      quantile(phi_immunity_linking, 0.975, na.rm = TRUE),
    
    phi_strains_lower =
      quantile(phi_strains, 0.025, na.rm = TRUE),
    
    phi_strains_upper =
      quantile(phi_strains, 0.975, na.rm = TRUE),
    
    total_improvement_lower =
      quantile(total_improvement, 0.025, na.rm = TRUE),
    
    total_improvement_upper =
      quantile(total_improvement, 0.975, na.rm = TRUE),
    
    utility_lower =
      quantile(utility, 0.025, na.rm = TRUE),
    
    utility_upper =
      quantile(utility, 0.975, na.rm = TRUE),
    
    phi_informed_rel_lower =
      safe_quantile(phi_informed_rel, 0.025),
    
    phi_informed_rel_upper =
      safe_quantile(phi_informed_rel, 0.975),
    
    phi_ED_visits_rel_lower =
      safe_quantile(phi_ED_visits_rel, 0.025),
    
    phi_ED_visits_rel_upper =
      safe_quantile(phi_ED_visits_rel, 0.975),
    
    phi_immunity_linking_rel_lower =
      safe_quantile(phi_immunity_linking_rel, 0.025),
    
    phi_immunity_linking_rel_upper =
      safe_quantile(phi_immunity_linking_rel, 0.975),
    
    phi_strains_rel_lower =
      safe_quantile(phi_strains_rel, 0.025),
    
    phi_strains_rel_upper =
      safe_quantile(phi_strains_rel, 0.975),
    
    .groups = "drop"
  )

###########################
## Construct final table ##
###########################

shapley_final <- shapley_point %>%
  left_join(
    bootstrap_ci,
    by = c(
      "informed",
      "strains",
      "immunity_linking",
      "ED_visits"
    )
  ) %>%
  arrange(
    informed,
    strains,
    immunity_linking,
    ED_visits
  ) %>%
  select(
    informed,
    strains,
    immunity_linking,
    ED_visits,
    
    phi_informed,
    phi_informed_lower,
    phi_informed_upper,

    phi_strains,
    phi_strains_lower,
    phi_strains_upper,
    
    phi_immunity_linking,
    phi_immunity_linking_lower,
    phi_immunity_linking_upper,
    
    phi_ED_visits,
    phi_ED_visits_lower,
    phi_ED_visits_upper,
    
    utility,
    utility_lower,
    utility_upper,
    
    total_improvement,
    total_improvement_lower,
    total_improvement_upper,
    
    phi_informed_rel,
    phi_informed_rel_lower,
    phi_informed_rel_upper,
  
    phi_strains_rel,
    phi_strains_rel_lower,
    phi_strains_rel_upper,
    
    phi_immunity_linking_rel,
    phi_immunity_linking_rel_lower,
    phi_immunity_linking_rel_upper,
    
    phi_ED_visits_rel,
    phi_ED_visits_rel_lower,
    phi_ED_visits_rel_upper,
    
    shapley_sum,
    check
  )

# reverse sign on utility
shapley_final <- shapley_final %>%
  mutate(
    utility_original_lower = utility_lower,
    utility_original_upper = utility_upper,
    utility = -utility,
    utility_lower = -utility_original_upper,
    utility_upper = -utility_original_lower
  ) %>%
  select(-utility_original_lower, -utility_original_upper)

shapley_final <- shapley_final %>%
  mutate(
    across(where(is.numeric), ~ round(.x, 2))
  )

write.csv(
  shapley_final,
  file = file.path(script_dir, "results/shapley_values_relative_WIS_nsGRW.csv"),
  row.names = FALSE
)