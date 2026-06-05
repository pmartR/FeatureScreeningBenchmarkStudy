pacman::p_load(tidyverse, 
               tidymodels,
               doRNG,
               parallel,
               doParallel,
               foreach)

here::i_am("Code/train_suite.R")

source(here::here("Code", "utils.R"))



screen_suite = function(X, Y, folds, screen_methods, methods, alpha){
  var_dat = c()
  for(j in seq_along(screen_methods)){
    tmp_dat = screen_vars(X = X, 
                          Y = Y, 
                          folds = folds, 
                          screen_method = screen_methods[j], 
                          method = methods[j], 
                          alpha = alpha)
    var_dat = rbind(var_dat, tmp_dat)
  }
  return(var_dat)
}


unregister_dopar <- function() {
  env <- foreach:::.foreachGlobals
  rm(list=ls(name=env), pos=env)
}


# Penalized Logistic Regression
mod_plr <- parsnip::logistic_reg(penalty = tune::tune(),
                                 mixture = tune::tune()) %>%
  parsnip::set_engine("glmnet", standardize = FALSE) %>%
  parsnip::set_mode("classification")
plr_grid <- dials::grid_regular(dials::penalty(),
                                dials::mixture(),
                                levels = 3)

# Random Forest
mod_rf <- parsnip::rand_forest(trees = tune::tune()) %>%
  parsnip::set_engine("ranger") %>%
  parsnip::set_mode("classification")
rf_grid <- dials::grid_regular(dials::trees(),
                               levels = 5)

# Linear SVM
mod_svml <- parsnip::svm_linear(cost = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svml_grid <- dials::grid_regular(dials::cost(),
                                 levels = 5)

# Polynomial SVM
mod_svmp <- parsnip::svm_poly(cost = tune::tune(),
                              degree = tune::tune(),
                              scale_factor = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svmp_grid <- dials::grid_regular(dials::cost(),
                                 dials::degree(),
                                 dials::scale_factor(),
                                 levels = 5)

# RBF SVM
mod_svmr <- parsnip::svm_rbf(cost = tune::tune(),
                             rbf_sigma = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svmr_grid <- dials::grid_regular(dials::cost(),
                                 dials::rbf_sigma(),
                                 levels = 5)

# Boosted Regression Trees
mod_btree <- parsnip::boost_tree(tree_depth = tune::tune(),
                                 trees = tune::tune(),
                                 learn_rate = tune::tune()) %>%
  parsnip::set_engine("xgboost") %>%
  parsnip::set_mode("classification")
btree_grid <- dials::grid_regular(dials::tree_depth(),
                                  dials::trees(),
                                  dials::learn_rate(),
                                  levels = 5)

# Performance metrics
test_metrics <- yardstick::metric_set(
  yardstick::accuracy,
  yardstick::roc_auc,
  yardstick::pr_auc,
  yardstick::f_meas,
  yardstick::recall,
  yardstick::precision,
  yardstick::sensitivity,
  yardstick::specificity
)

### Set Screening hyperparameters
reds_reps = 100
alpha_vec = c(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1)
nFolds = 3
screen_methods = c("REDS", "wrs", "wrs")
methods = c("concord", "none", "BH")

# parallel = TRUE
#ncores = parallel::detectCores() - 1
datnames <- c("medn_bdcd_nometa", "medn_cnmc_nometa", "medn_cnmc_r_nometa", "medn_bdcd_r_nometa", "medn_iusom_r_nometa", "medn_iusom_nometa")
set.seed(42)
rr = as.numeric(Sys.getenv("SLURM_ARRAY_TASK_ID"))
args = commandArgs(trailingOnly = TRUE)
i = as.numeric(args[1])
base_name = datnames[i]
cat("Dataset:", base_name, "\n")


if(grepl("bdcd", base_name)){
  train_cv_folds = 4
  train_cv_repeats = 15
} else if(grepl("cnmc", base_name)){
  ### Global ML Hyperparameters
  train_cv_folds = 4
  train_cv_repeats = 15
} else {
  train_cv_folds = 4
  train_cv_repeats = 15
}

ncores = train_cv_folds * train_cv_repeats

# Read Data
#load(paste0('./Data/ml_data/', base_name, ".rda"))
load(here::here("Data", "ml_data", paste0(base_name, '.rda')))
tmp_df = tmp_df %>% mutate(Status = factor(Status, levels = c("T1D", "Ctrl")))

#Hacky fix for some data having sibling pairing and some not
if(grepl("iusom", base_name)) tmp_df = tmp_df %>% mutate(SIBLINGS = 1)



# Create Data Partition
if(!grepl("iusom", base_name)){
  trtest_split = group_initial_split(tmp_df, prop = 1/2, group = SIBLINGS)
} else {
  trtest_split = initial_split(tmp_df, prop = 1/2)
}

temp_train = training(trtest_split)
temp_test = testing(trtest_split)

VI_out = here::here("Out", "ML_suite_VI", paste0(base_name, "_", rr, ".RDS"))
if(!file.exists(VI_out)){
  
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status, -SIBLINGS)
  
  if(!grepl("iusom", base_name)){
    
    # Create Folds for REDS
    screen_folds = group_vfold_cv(data = temp_train,
                                  # strata = Status, #Group by case control pairs
                                  v = train_cv_folds, #instead of nFolds
                                  repeats = reds_reps,
                                  group = SIBLINGS)
  } else {
    screen_folds = vfold_cv(data = temp_train,
                            strata = Status, v = nFolds, repeats = reds_reps)
  }
  
  var_dat = screen_suite(X = X_train, 
                         Y = Y_train, 
                         folds = screen_folds, 
                         screen_methods = screen_methods, 
                         methods = methods, 
                         alpha = alpha_vec)
  
  
  saveRDS(var_dat, VI_out)
  # Cleanup
  rm(Y_train, X_train, trtest_split, screen_folds)
  gc()
} else {
  var_dat = readRDS(VI_out)
}


for(kk in seq_along(screen_methods)){
  for(j in seq_along(alpha_vec)){
    res = c()
    out_file = paste0(base_name, "_", alpha_vec[j], "_", rr, '.RDS')
    #if(!file.exists(here::here("Out", "ML_suite_res", out_file))){
    ###  Select Features Based on REDS Results
    print(out_file)
    
    #if alpha = 1, just use all the variables
      
    tmp_var_dat = var_dat %>% filter(FDR == alpha_vec[j] & screen_method == screen_methods[kk] & method == methods[[kk]])
    included_probs = tmp_var_dat %>% pull(included_prob)
    vars_to_include = tmp_var_dat$Var[included_probs > ifelse(alpha_vec[j] == 1, 0, 0.5)]
    if(identical(vars_to_include, character(0))) next
    
    temp_train_sub = temp_train %>% select(all_of(c('Status', 'SIBLINGS', vars_to_include)))
    temp_test_sub = temp_test %>% select(all_of(c('Status', 'SIBLINGS', vars_to_include)))
    
    mod_rec = recipes::recipe(Status ~., data = temp_train_sub) %>% 
      update_role(SIBLINGS, new_role = 'ignore')
    
    if(!grepl("iusom", base_name)){
      
      # Create Folds for REDS
      train_folds = group_vfold_cv(data = temp_train_sub,
                                   # strata = Status, #Group by case control pairs
                                   v = nFolds,
                                   repeats = reds_reps,
                                   group = SIBLINGS)
    } else {
      train_folds = vfold_cv(data = temp_train_sub,
                             strata = Status, 
                             v = nFolds, 
                             repeats = reds_reps)
    }
    
    # Define workflow set
    modsel_wfs = workflowsets::workflow_set(
      preproc = list("varset" = mod_rec),
      models = list(
        # lda = mod_ld
        # nn = mod_nn,
        rf = mod_rf,
        plr = mod_plr,
        svml = mod_svml,
        #svmp = mod_svmp,
        #btree = mod_btree,
        svmr = mod_svmr
      )
    )
    
    wfid_names = modsel_wfs$wflow_id
    modsel_wfs <- modsel_wfs %>%
      # workflowsets::option_add(id = wfid_names[which(grepl("nn", wfid_names))], grid = nn_grid) %>%
      workflowsets::option_add(id = wfid_names[which(grepl("rf", wfid_names))], grid = rf_grid) %>%
      workflowsets::option_add(id = wfid_names[which(grepl("plr", wfid_names))], grid = plr_grid) %>%
      workflowsets::option_add(id = wfid_names[which(grepl("svml", wfid_names))], grid = svml_grid) %>%
      #workflowsets::option_add(id = wfid_names[which(grepl("svmp", wfid_names))], grid = svmp_grid)# %>%
      #workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
      workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) 
    
    
    cl <- parallel::makeCluster(ncores)
    doParallel::registerDoParallel(cl)
    #Train models
    seed = sample(seq_len(1e8), 1)
    modselwf_res <- modsel_wfs %>%
      workflowsets::workflow_map(resamples = train_folds,
                                 control = tune::control_grid(save_workflow = TRUE,
                                                              parallel_over = 'everything'),
                                 metrics = test_metrics,
                                 seed = seed)
    
    parallel::stopCluster(cl) 
    
    train_perf = modselwf_res %>%
      workflowsets::rank_results(rank_metric = 'roc_auc') %>%
      mutate(dataset = datnames[i],
             alpha = alpha_vec[j],
             screen_method = screen_methods[[kk]],
             method = methods[[kk]]) %>%
      group_by(dataset, alpha, model, .metric) %>%
      slice_max(mean) %>%
      rename(mean_train = mean) %>% 
      select(-.config, -rank) %>% 
      distinct
    
    test_perf = c()
    for(mm in seq_len(nrow(modselwf_res))){
      tmp_wf = modselwf_res[mm,]
      tmp_wflow_id = tmp_wf$wflow_id
      
      best_fit = tmp_wf %>% fit_best(metric = 'roc_auc')
      test_perf = predict(best_fit, temp_test_sub) %>%
        bind_cols(predict(best_fit, temp_test_sub, type = "prob")) %>%
        bind_cols(temp_test_sub %>% dplyr::select(Status)) %>%
        test_metrics(truth = Status, .pred_T1D, estimate = .pred_class) %>%
        select(-.estimator) %>%
        mutate(dataset = datnames[i],
               alpha = alpha_vec[j],
               screen_method = screen_methods[[kk]],
               method = methods[[kk]],
               wflow_id = tmp_wflow_id) %>%
        rename(test_perf = .estimate) %>%
        rbind(test_perf, .)
    }
    res = train_perf %>% 
      left_join(., test_perf) %>% 
      mutate(replicate = rr,
             seed = seed) %>% 
      select(-preprocessor, -wflow_id) %>%
      rbind(res, .)
    saveRDS(res, here::here("Out", "ML_suite_res", out_file))
  }
}
print(1)






