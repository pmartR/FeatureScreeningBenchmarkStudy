library(tidyverse)
library(tidymodels)

here::i_am("Code/create_screen_sets.R")

source(here::here("Code", "utils.R"))


screen_suite = function(X, Y, folds, screen_methods, methods, alpha, verbose = F){
  var_dat = c()
  for(j in seq_along(screen_methods)){
    tmp_dat = screen_vars(X = X, 
                          Y = Y, 
                          folds = folds, 
                          screen_method = screen_methods[j], 
                          method = methods[j], 
                          alpha = alpha,
                          verbose = verbose)
    var_dat = rbind(var_dat, tmp_dat)
  }
  return(var_dat)
}

datnames <- c("ri", "a5ss", "a3ss", "mxe", "se")

#add HPC code here
rr = as.numeric(Sys.getenv("SLURM_ARRAY_TASK_ID"))
args = commandArgs(trailingOnly = TRUE)
dat_id = as.numeric(args[1])


base_name = datnames[dat_id]

load(here::here('Data', paste0(base_name, '_full.rda')))


set.seed(rr * dat_id * 1000)

split = initial_split(full_dat, prop = 0.5, strata = Status)
temp_train = training(split)
temp_test = testing(split)
save(temp_test, temp_train, file = here::here("Data", "ML_dat", paste0(base_name, "_", rr, ".rda")))

rm(temp_test, split, full_dat)
gc()


reds_reps = 100
nFolds = 3
screen_methods = c("REDS", "REDS", 'wrs', 'wrs')
methods = c('concord', "MV", 'BH', 'none')
alpha_vec = c(0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1)



# Create Folds for REDS
screen_folds = vfold_cv(data = temp_train,
                        strata = Status, 
                        v = nFolds,
                        repeats = reds_reps)

X_train = temp_train %>% select(-Status)
Y_train = temp_train %>% pluck("Status")
Y_train = factor(ifelse(Y_train == 'Case', 1, 0), levels = c(1, 0))

# Perform screening suite
var_dat = screen_suite(X = X_train, 
                       Y = Y_train, 
                       folds = screen_folds, 
                       screen_methods = screen_methods, 
                       methods = methods, 
                       alpha = alpha_vec, 
                       verbose = T)

save(var_dat, file = here::here("Data", "ML_screen_dat", paste0(base_name, "_", rr, ".rda")))

