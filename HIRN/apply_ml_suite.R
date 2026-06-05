pacman::p_load(tidyverse, 
               tidymodels,
               doRNG,
               parallel,
               doParallel,
               foreach,
               vip)

here::i_am("Code/apply_ml_suite.R")

# Penalized Logistic Regression
mod_plr <- parsnip::logistic_reg(penalty = tune::tune(),
                                 mixture = tune::tune()) %>%
  parsnip::set_engine("glmnet", standardize = FALSE) %>%
  parsnip::set_mode("classification")
plr_grid <- dials::grid_regular(dials::penalty(),
                                dials::mixture(),
                                levels = 5)

# Random Forest
mod_rf <- parsnip::rand_forest(trees = tune::tune()) %>%
  parsnip::set_engine("ranger",
                      importance = 'impurity') %>%
  parsnip::set_mode("classification")
rf_grid <- dials::grid_regular(dials::trees(),
                               levels = 5)

# Linear SVM
mod_svml <- parsnip::svm_linear(cost = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svml_grid <- dials::grid_regular(dials::cost(),
                                 levels = 5)

# RBF SVM
mod_svmr <- parsnip::svm_rbf(cost = tune::tune(),
                             rbf_sigma = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svmr_grid <- dials::grid_regular(dials::cost(),
                                 dials::rbf_sigma(),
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

### Global ML Hyperparameters
train_cv_folds = 3
train_cv_repeats = 20
# alpha_vec = seq(0.05, 1, by = 0.05)
alpha_vec = c(0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1)
parallel = T
ncores = train_cv_folds * train_cv_repeats
screen_methods = c("REDS", "wrs", "wrs")
methods = c("concord", "none", "BH")


###  Train Suite
datnames <- c("ri", "a5ss", "a3ss", "mxe", "se")
full_out = vector("list", length = length(datnames))
names(full_out) = datnames


rr = as.numeric(Sys.getenv("SLURM_ARRAY_TASK_ID"))
args = commandArgs(trailingOnly = TRUE)
i = as.numeric(args[1])
base_name = datnames[i]
cat("Dataset:", base_name, "\n")

###################

#read train and test data
load(here::here('Data', "ML_dat", paste0(base_name, "_", rr, ".rda")))

#load screening data
load(here::here('Data', "ML_screen_dat", paste0(base_name, "_", rr, ".rda")))


res = c()


for(kk in seq_along(screen_methods)){
  for(j in seq_along(alpha_vec)){
    tryCatch(
      {
        res = c()
        
        out_file = paste0(base_name, "_", screen_methods[kk], '_', methods[kk], '_', alpha_vec[j], "_", rr, '.RDS')
        #placeholder for REDS screening variables
        
        tmp_var_dat = var_dat %>% filter(FDR == alpha_vec[j] & screen_method == screen_methods[kk] & method == methods[[kk]])
        included_probs = tmp_var_dat %>% pull(included_prob)
        vars_to_include = tmp_var_dat$Var[!is.na(included_probs) & (included_probs >= ifelse(alpha_vec[j] == 1, 0, 0.5))]
        if(identical(vars_to_include, character(0))) next
        
        temp_train_sub = temp_train %>% select(all_of(c('Status', vars_to_include)))
        temp_test_sub = temp_test %>% select(all_of(c('Status', vars_to_include)))
        
        # Define cv-folds of the training data
        train_folds = rsample::vfold_cv(data    = temp_train_sub,
                                        strata  = Status,
                                        v       = train_cv_folds,
                                        repeats = train_cv_repeats)
        
        mod_rec = recipes::recipe(Status ~ ., data = temp_train_sub)
        
        # Define workflow set
        modsel_wfs = workflowsets::workflow_set(
          preproc = list("varset" = mod_rec),
          models = list(
            rf = mod_rf, 
            plr = mod_plr,
            svml = mod_svml, 
            svmr = mod_svmr
          )
        )
        wfid_names = modsel_wfs$wflow_id
        
        modsel_wfs <- modsel_wfs %>%
          workflowsets::option_add(id = wfid_names[which(grepl("rf", wfid_names))], grid = rf_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("svml", wfid_names))], grid = svml_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("plr", wfid_names))], grid = plr_grid)
        
        
        if(parallel){
          cl <- parallel::makePSOCKcluster(ncores)
          doParallel::registerDoParallel(cl)
        }
        seed = sample(1e8, 1)
        modselwf_res <- modsel_wfs %>%
          workflowsets::workflow_map(resamples = train_folds,
                                     control = tune::control_grid(save_workflow = TRUE,
                                                                  parallel_over = 'everything'),
                                     seed = seed,
                                     verbose = TRUE,
                                     metrics = test_metrics)
        if(parallel){
          parallel::stopCluster(cl)
        }
        
        train_perf = modselwf_res %>%
          workflowsets::rank_results(rank_metric = 'roc_auc') %>%
          mutate(dataset = datnames[i],
                 alpha = alpha_vec[j],
                 method = methods[kk],
                 screen_method = screen_methods[kk]) %>%
          group_by(dataset, alpha, model, .metric) %>%
          slice_max(mean) %>%
          rename(mean_train = mean) %>% 
          select(-.config, -rank) %>% 
          distinct
        
        test_perf = c()
        vi_df = c()
        for(mm in seq_len(nrow(modselwf_res))){
          tmp_wf = modselwf_res[mm,]
          tmp_wflow_id = tmp_wf$wflow_id
          
          best_fit = tmp_wf %>% fit_best(metric = 'roc_auc')
          test_perf = predict(best_fit, temp_test_sub) %>%
            bind_cols(predict(best_fit, temp_test_sub, type = "prob")) %>%
            bind_cols(temp_test_sub %>% dplyr::select(Status)) %>%
            test_metrics(truth = Status, .pred_Case, estimate = .pred_class) %>%
            select(-.estimator) %>%
            mutate(dataset = datnames[i],
                   alpha = alpha_vec[j],
                   method = methods[kk],
                   screen_method = screen_methods[kk],
                   wflow_id = tmp_wflow_id) %>%
            rename(test_perf = .estimate) %>%
            rbind(test_perf, .)
          
          #extract feature importance if fitting random forest
          if(tmp_wflow_id == 'varset_rf'){
            vi_df = best_fit %>% 
              vi %>% 
              mutate(dataset = datnames[i],
                     alpha = alpha_vec[j],
                     method = methods[kk],
                     screen_method = screen_methods[kk],
                     replicate = rr) %>%
              rbind(vi_df, .)
          }
        }
        res = train_perf %>% 
          left_join(., test_perf) %>% 
          mutate(replicate = rr,
                 seed = seed) %>% 
          select(-preprocessor, -wflow_id) %>%
          rbind(res, .)
        saveRDS(res, here::here("Out", "ML_res", out_file))
        saveRDS(vi_df, here::here("Out", "ML_VI", out_file))
      }, error = function(e){
        message("Replicate failed with error:\n")
        message(e)
      }
    )
  }
}


