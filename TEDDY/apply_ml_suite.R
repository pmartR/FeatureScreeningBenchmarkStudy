library(parallel)
library(doParallel)
library(doRNG)
library(tidymodels)
library(tidyverse)

#source('../sure_screening/Code/k_fold_ss.R')
#source('../sure_screening/Code/screening_metrics.R')

here::i_am('./Code/apply_ml_suite.R')
source(here::here('Code', "utils.R"))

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

# Penalized Multinomial Regression
# mod_pmr <- parsnip::multinom_reg(penalty = tune::tune(),
#                                  mixture = tune::tune()) %>%
#   parsnip::set_engine("glmnet", standardize = FALSE) %>%
#   parsnip::set_mode("classification")
# pmr_grid <- dials::grid_regular(dials::penalty(),
#                                 dials::mixture(),
#                                 levels = 3)

# Multi-layer perceptron
# mod_nn <- parsnip::mlp(hidden_units = tune::tune(),
#                        penalty = tune::tune(),
#                        epochs = tune::tune()) %>%
#   parsnip::set_engine("nnet") %>%
#   parsnip::set_mode("classification")
# nn_grid <- dials::grid_regular(dials::hidden_units(),
#                                dials::penalty(),
#                                dials::epochs(),
#                                levels = 5)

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
# mod_svmp <- parsnip::svm_poly(cost = tune::tune(),
#                               degree = tune::tune(),
#                               scale_factor = tune::tune()) %>%
#   parsnip::set_engine("kernlab") %>%
#   parsnip::set_mode("classification")
# svmp_grid <- dials::grid_regular(dials::cost(),
#                                  dials::degree(),
#                                  dials::scale_factor(),
#                                  levels = 5)

# RBF SVM
mod_svmr <- parsnip::svm_rbf(cost = tune::tune(),
                             rbf_sigma = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svmr_grid <- dials::grid_regular(dials::cost(),
                                 dials::rbf_sigma(),
                                 levels = 5)


# # Boosted Regression Trees
# mod_btree <- parsnip::boost_tree(tree_depth = tune::tune(),
#                                  trees = tune::tune(),
#                                  learn_rate = tune::tune()) %>%
#   parsnip::set_engine("xgboost") %>%
#   parsnip::set_mode("classification")
# btree_grid <- dials::grid_regular(dials::tree_depth(),
#                                   dials::trees(),
#                                   dials::learn_rate(),
#                                   levels = 5)

#Naive Bayes Classifier
# mod_nb = parsnip::naive_Bayes(Laplace = tune::tune(),
#                               smoothness = tune::tune()) %>%
#   parsnip::set_engine('discrim') %>%
#   parsnip::set_mode('classification')
# nb_grid = dials::grid_regular(dials::Laplace(),
#                               dials::smoothness())


# Performance metrics
test_metrics <- yardstick::metric_set(
  yardstick::accuracy,
  yardstick::roc_auc,
  yardstick::pr_auc,
  yardstick::f_meas,
  yardstick::recall,
  # yardstick::precision,
  yardstick::sensitivity,
  yardstick::specificity
)






### Global ML Hyperparameters
train_cv_folds = 3
train_cv_repeats = 30
alpha_vec = c(0.001, 0.005, 0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1)
parallel = T
#ncores = parallel::detectCores() - 1
ncores = train_cv_folds * train_cv_repeats


### Set REDS hyperparameters
alpha = c(c(0.01, 0.025, 0.05), seq(0.1, 1, by = 0.1))
nFolds = 3
reds_reps = 100
screen_methods = c("REDS", "wrs", "wrs")
methods = c("concord", "none", "BH")

# Define relevant group comparisons
rel_comparisons = matrix(c(1, 2, 5, 6, 3, 4, 7, 8), ncol = 2)

#format data to enable ML
prot_dat = readRDS(here::here('Data', 'imputed_protdata.RDS'))
prots = prot_dat$e_data$Protein # Get proteins
samps = names(prot_dat$e_data)[-which(names(prot_dat$e_data) == 'Protein')]
full_dat = prot_dat$e_data %>% select(-Protein) %>% t
colnames(full_dat) = prots
full_dat = as.data.frame(full_dat)
full_dat$Set_SampleID = samps
grouped_dat = left_join(full_dat, prot_dat$f_data %>% select(Set_SampleID, Group_ID)) %>% 
  rename(Class = Group_ID)





# Pick relevant comparison
args = commandArgs(trailingOnly = TRUE)
comparison = as.numeric(args[1])
g1 = rel_comparisons[comparison, 1]
g2 = rel_comparisons[comparison, 2]
comp_str = paste(rel_comparisons[comparison,], collapse = 'vs')


rr = as.numeric(Sys.getenv("SLURM_ARRAY_TASK_ID"))


tmp_df = grouped_dat %>% 
  filter(Class == g1 | Class == g2) %>%
  mutate(Class = factor(ifelse(Class == g1, 1, 0), levels = c(0, 1))) %>%
  select(-Set_SampleID)


# Create Data Partition
trtest_split = initial_split(tmp_df, prop = 2/3, strata = Class)
temp_train = training(trtest_split)
temp_test = testing(trtest_split)

Y_train = temp_train$Class
X_train = temp_train %>% select(-Class)

# Create Folds for REDS
screen_folds = vfold_cv(data = temp_train,
                        strata = Class, 
                        v = nFolds,
                        repeats = reds_reps)

# Perform screening suite
var_dat = screen_suite(X = X_train, 
                       Y = Y_train, 
                       folds = screen_folds, 
                       screen_methods = screen_methods, 
                       methods = methods, 
                       alpha = alpha_vec,
                       verbose = T)

# Cleanup
rm(Y_train, X_train, trtest_split, screen_folds)
gc()



for(kk in seq_along(screen_methods)){
  for(j in seq_along(alpha_vec)){
    res = c()
    
    out_file = paste0(comp_str, "_", screen_methods[kk], '_', methods[kk], '_', alpha_vec[j], "_", rr, '.RDS')
    
    tmp_var_dat = var_dat %>% filter(FDR == alpha_vec[j] & screen_method == screen_methods[kk] & method == methods[[kk]])
    included_probs = tmp_var_dat %>% pull(included_prob)
    vars_to_include = tmp_var_dat$Var[included_probs >= ifelse(alpha_vec[j] == 1, 0, 0.5)]
    if(identical(vars_to_include, character(0))) next
    
    temp_train_sub = temp_train %>% select(all_of(c('Class', vars_to_include)))
    temp_test_sub = temp_test %>% select(all_of(c('Class', vars_to_include)))
    
    mod_rec = recipes::recipe(Class ~., data = temp_train_sub)
    
    ### Train and Test Model(s)
    
    cat("Alpha: ", alpha_vec[j], '\n')
    cat("Replicate: ", rr, '\n')
    
    seed = sample(seq_len(1e8), 1)
    res = tryCatch(
      {
        # Define cv-folds of the training data
        train_folds = rsample::vfold_cv(data    = temp_train_sub,
                                        strata  = Class,
                                        v       = train_cv_folds,
                                        repeats = train_cv_repeats)
        
        # Define workflow set
        modsel_wfs = workflowsets::workflow_set(
          preproc = list("varset" = mod_rec),
          models = list(
            # lda = mod_ld
            # nn = mod_nn,
            rf = mod_rf,
            plr = mod_plr,
            svml = mod_svml,
            # svmp = mod_svmp,
            svmr = mod_svmr#,
            # btree = mod_btree
          )
        )
        wfid_names = modsel_wfs$wflow_id
        
        modsel_wfs <- modsel_wfs %>%
          # workflowsets::option_add(id = wfid_names[which(grepl("nn", wfid_names))], grid = nn_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("rf", wfid_names))], grid = rf_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("svml", wfid_names))], grid = svml_grid) %>%
          # workflowsets::option_add(id = wfid_names[which(grepl("svmp", wfid_names))], grid = svmp_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
          workflowsets::option_add(id = wfid_names[which(grepl("plr", wfid_names))], grid = plr_grid)# %>%
        # workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid)
        
        seed = sample(seq_len(1e8), 1)
        if(parallel){
          cl <- parallel::makePSOCKcluster(ncores)
          doParallel::registerDoParallel(cl)
        }
        modselwf_res <- modsel_wfs %>%
          workflowsets::workflow_map(resamples = train_folds,
                                     control = tune::control_grid(parallel_over = "everything",
                                                                  save_workflow = TRUE),
                                     seed = seed,
                                     verbose = TRUE,
                                     metrics = test_metrics)
        if(parallel){
          parallel::stopCluster(cl)
          unregister_dopar()
        }
        
        train_perf = modselwf_res %>%
          workflowsets::rank_results(rank_metric = 'roc_auc') %>%
          mutate(comparison = comp_str,
                 alpha = alpha_vec[j],
                 screen_method = screen_methods[[kk]],
                 method = methods[[kk]]) %>%
          group_by(comparison, alpha, model, .metric) %>%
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
            bind_cols(temp_test_sub %>% dplyr::select(Class)) %>%
            test_metrics(truth = Class, .pred_0, estimate = .pred_class) %>%
            select(-.estimator) %>%
            mutate(comparison = comp_str,
                   alpha = alpha_vec[j],
                   screen_method = screen_methods[[kk]],
                   method = methods[[kk]],
                   wflow_id = tmp_wflow_id) %>%
            rename(test_perf = .estimate) %>%
            rbind(test_perf, .)
        }
        
        train_perf %>% 
          left_join(., test_perf) %>% 
          mutate(replicate = rr,
                 seed = seed) %>% 
          select(-preprocessor, -wflow_id) %>%
          # filter(.metric == 'roc_auc'| .metric == 'accuracy') %>%
          rbind(res, .)
      }, error = function(e){
        message("Replicate failed with error:\n")
        message(e)
        res
      }
    )
    saveRDS(res, here::here('Out', 'ML_suite_res', out_file))
  }
}

