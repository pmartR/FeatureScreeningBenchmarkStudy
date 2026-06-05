

#### Machine Learning -------------------------------------------------------------------------

### Models and Tuning Grids -------------------------------------------------------------------------

# Define models  of interest and their hyperparameter grids
# Random Forest
mod_rf <- parsnip::rand_forest(trees = tune::tune()) %>%
  parsnip::set_engine("ranger", importance = "impurity") %>%
  parsnip::set_mode("classification")
rf_grid <- dials::grid_regular(dials::trees(),
                               levels = 5)

# Support Vector Machine: Radial Basis Function
mod_svmr <- parsnip::svm_rbf(cost = tune::tune(),
                             rbf_sigma = tune::tune(),
                             margin = tune::tune()) %>%
  parsnip::set_engine("kernlab") %>%
  parsnip::set_mode("classification")
svmr_grid <- dials::grid_regular(dials::cost(),
                                 dials::rbf_sigma(),
                                 dials::svm_margin(),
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

# Multivariate Adaptive Regression Splines
mod_mars <- parsnip::mars(num_terms = tune::tune(),
                          prod_degree = tune::tune()) %>%
  parsnip::set_engine("earth") %>%
  parsnip::set_mode("classification")
mars_grid_noratio <- dials::grid_regular(dials::num_terms(range = c(1, 2*91+1)),
                                         dials::prod_degree(),
                                         levels = 5)
mars_grid_ratio <- dials::grid_regular(dials::num_terms(range = c(1, 201)),
                                       dials::prod_degree(),
                                       levels = 5)

### -------------------------------------------------------------------------

### Training  -------------------------------------------------------------------------

# Define performance metrics
test_metrics <- yardstick::metric_set(yardstick::accuracy,
                                      yardstick::roc_auc,
                                      yardstick::pr_auc,
                                      yardstick::f_meas,
                                      yardstick::recall,
                                      yardstick::precision,
                                      yardstick::sensitivity,
                                      yardstick::specificity)

## -------------------------------------------------------------------------

## BDCD (All:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_bdcd_nometa

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors())

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_all_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(bdcd_all_wf_res, select_best = TRUE)

saveRDS(bdcd_all_wf_res, file = here("Results", "bdcd_all_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, bdcd_all_wf_res)
gc()

## BDCD (Uni:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_bdcd_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(lmer_sel_uni))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors())

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_uni_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(bdcd_uni_wf_res, select_best = TRUE)

saveRDS(bdcd_uni_wf_res, file = here("Results", "bdcd_uni_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, bdcd_uni_wf_res)
gc()

## BDCD (site:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_bdcd_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(all_lmer %>% 
                                         dplyr::filter(apsig_pass_bdcd == 1) %>% 
                                         .$metabolite))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_site_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(bdcd_site_wf_res, select_best = TRUE)

saveRDS(bdcd_site_wf_res, file = here("Results", "bdcd_site_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, bdcd_site_wf_res)
gc()

## BDCD (All:Ratios) -------------------------------------------------------------------------

train_dat <- medn_bdcd_r_nometa

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_all_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(bdcd_all_r_wf_res, select_best = TRUE)

saveRDS(bdcd_all_r_wf_res, file = here("Results", "bdcd_all_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, bdcd_all_r_wf_res)
gc()

## BDCD (Uni:Ratios) -------------------------------------------------------------------------

train_dat <- medn_bdcd_r_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(lmer_r_sel_uni))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_uni_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(bdcd_uni_r_wf_res, select_best = TRUE)

saveRDS(bdcd_uni_r_wf_res, file = here("Results", "bdcd_uni_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, bdcd_uni_r_wf_res)
gc()

## BDCD (site:Ratios) -------------------------------------------------------------------------

train_dat <- medn_bdcd_r_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(all_r_lmer %>% 
                                         dplyr::filter(apsig_pass_bdcd_r == 1) %>% 
                                         .$metabolite))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_site_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(bdcd_site_r_wf_res, select_best = TRUE)

saveRDS(bdcd_site_r_wf_res, file = here("Results", "bdcd_site_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, bdcd_site_r_wf_res)
gc()

## -------------------------------------------------------------------------

## CNMC (All:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_cnmc_nometa

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_all_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(cnmc_all_wf_res, select_best = TRUE)

saveRDS(cnmc_all_wf_res, file = here("Results", "cnmc_all_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, cnmc_all_wf_res)
gc()

## CNMC (Uni:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_cnmc_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(lmer_sel_uni))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_uni_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(cnmc_uni_wf_res, select_best = TRUE)

saveRDS(cnmc_uni_wf_res, file = here("Results", "cnmc_uni_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, cnmc_uni_wf_res)
gc()

## CNMC (site:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_cnmc_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(all_lmer %>% 
                                         dplyr::filter(apsig_pass_cnmc == 1) %>% 
                                         .$metabolite))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_site_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(cnmc_site_wf_res, select_best = TRUE)

saveRDS(cnmc_site_wf_res, file = here("Results", "cnmc_site_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, cnmc_site_wf_res)
gc()

## CNMC (All:Ratios) -------------------------------------------------------------------------

train_dat <- medn_cnmc_r_nometa

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_all_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(cnmc_all_r_wf_res, select_best = TRUE)

saveRDS(cnmc_all_r_wf_res, file = here("Results", "cnmc_all_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, cnmc_all_r_wf_res)
gc()

## CNMC (Uni:Ratios) -------------------------------------------------------------------------

train_dat <- medn_cnmc_r_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(lmer_r_sel_uni))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_uni_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(cnmc_uni_r_wf_res, select_best = TRUE)

saveRDS(cnmc_uni_r_wf_res, file = here("Results", "cnmc_uni_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, cnmc_uni_r_wf_res)
gc()

## CNMC (site:Ratios) -------------------------------------------------------------------------

train_dat <- medn_cnmc_r_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(all_r_lmer %>% 
                                         dplyr::filter(apsig_pass_cnmc_r == 1) %>% 
                                         .$metabolite))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_site_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(cnmc_site_r_wf_res, select_best = TRUE)

saveRDS(cnmc_site_r_wf_res, file = here("Results", "cnmc_site_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, cnmc_site_r_wf_res)
gc()

## -------------------------------------------------------------------------

## IUSOM (All:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_iusom_nometa

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_all_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(iusom_all_wf_res, select_best = TRUE)

saveRDS(iusom_all_wf_res, file = here("Results", "iusom_all_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, iusom_all_wf_res)
gc()

## IUSOM (Uni:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_iusom_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(lmer_sel_uni))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_uni_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(iusom_uni_wf_res, select_best = TRUE)

saveRDS(iusom_uni_wf_res, file = here("Results", "iusom_uni_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, iusom_uni_wf_res)
gc()

## IUSOM (site:No Ratios) -------------------------------------------------------------------------

train_dat <- medn_iusom_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(all_lmer %>% 
                                         dplyr::filter(apsig_pass_iusom == 1) %>% 
                                         .$metabolite))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_noratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_site_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(iusom_site_wf_res, select_best = TRUE)

saveRDS(iusom_site_wf_res, file = here("Results", "iusom_site_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, iusom_site_wf_res)
gc()

## IUSOM (All:Ratios) -------------------------------------------------------------------------

train_dat <- medn_iusom_r_nometa

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_all_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(iusom_all_r_wf_res, select_best = TRUE)

saveRDS(iusom_all_r_wf_res, file = here("Results", "iusom_all_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, iusom_all_r_wf_res)
gc()

## IUSOM (Uni:Ratios) -------------------------------------------------------------------------

train_dat <- medn_iusom_r_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(lmer_r_sel_uni))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_uni_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(iusom_uni_r_wf_res, select_best = TRUE)

saveRDS(iusom_uni_r_wf_res, file = here("Results", "iusom_uni_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, iusom_uni_r_wf_res)
gc()

## IUSOM (site:Ratios) -------------------------------------------------------------------------

train_dat <- medn_iusom_r_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(all_r_lmer %>% 
                                         dplyr::filter(apsig_pass_iusom_r == 1) %>% 
                                         .$metabolite))

# Define model recipe and apply a near-zero variance filter
train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors()) 

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(randf = mod_rf, svmr = mod_svmr,
                btree = mod_btree, mars = mod_mars)
)
wfid_names <- train_wfs$wflow_id

train_wfs <- train_wfs %>%
  workflowsets::option_add(id = wfid_names[which(grepl("randf", wfid_names))], grid = rf_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("svmr", wfid_names))], grid = svmr_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("btree", wfid_names))], grid = btree_grid) %>%
  workflowsets::option_add(id = wfid_names[which(grepl("mars", wfid_names))], grid = mars_grid_ratio)

ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_site_r_wf_res <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

workflowsets::autoplot(iusom_site_r_wf_res, select_best = TRUE)

saveRDS(iusom_site_r_wf_res, file = here("Results", "iusom_site_r_wf_res_final.rds"))

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl, iusom_site_r_wf_res)
gc()



### -------------------------------------------------------------------------

save.image(here("Results", "MedNormalized_final_training_ws.RData"))

### Evaluation -------------------------------------------------------------------------

load(here("Results", "MedNormalized_final_training_ws.RData"))

set.seed(1)
## BDCD (All:No Ratios) -------------------------------------------------------------------------

bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))

workflowsets::autoplot(bdcd_all_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_all) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_svmr_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_bdcd_all) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_btree_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_bdcd_all) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_mars_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_bdcd_all) %>%
  parsnip::fit(data = medn_bdcd_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
bdcd_svmr_cnmc_all <- predict(fitted_svmr_bdcd_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_cnmc_all_mets <- bdcd_svmr_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_cnmc_all_mets

bdcd_randf_cnmc_all <- predict(fitted_randf_bdcd_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_cnmc_all_mets <- bdcd_randf_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_cnmc_all_mets

bdcd_mars_cnmc_all <- predict(fitted_mars_bdcd_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_cnmc_all_mets <- bdcd_mars_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_cnmc_all_mets

bdcd_btree_cnmc_all <- predict(fitted_btree_bdcd_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_cnmc_all_mets <- bdcd_btree_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_cnmc_all_mets

# IUSOM
bdcd_svmr_iusom_all <- predict(fitted_svmr_bdcd_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_iusom_all_mets <- bdcd_svmr_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_iusom_all_mets

bdcd_randf_iusom_all <- predict(fitted_randf_bdcd_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_iusom_all_mets <- bdcd_randf_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_iusom_all_mets

bdcd_mars_iusom_all <- predict(fitted_mars_bdcd_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_iusom_all_mets <- bdcd_mars_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_iusom_all_mets

bdcd_btree_iusom_all <- predict(fitted_btree_bdcd_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_iusom_all_mets <- bdcd_btree_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_iusom_all_mets

rm(best_randf_bdcd_all, best_svmr_bdcd_all, best_btree_bdcd_all, best_mars_bdcd_all,
   fitted_randf_bdcd_all, fitted_svmr_bdcd_all, fitted_btree_bdcd_all, fitted_mars_bdcd_all,
   bdcd_all_wf_res)
gc()


## BDCD (Uni:No Ratios) -------------------------------------------------------------------------

bdcd_uni_wf_res <- readRDS(file = here("Results", "bdcd_uni_wf_res_final.rds"))

workflowsets::autoplot(bdcd_uni_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_uni) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_svmr_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_bdcd_uni) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_btree_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_bdcd_uni) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_mars_bdcd_uni <- bdcd_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_bdcd_uni) %>%
  parsnip::fit(data = medn_bdcd_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
bdcd_svmr_cnmc_uni <- predict(fitted_svmr_bdcd_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_cnmc_uni_mets <- bdcd_svmr_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_cnmc_uni_mets

bdcd_randf_cnmc_uni <- predict(fitted_randf_bdcd_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_cnmc_uni_mets <- bdcd_randf_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_cnmc_uni_mets

bdcd_mars_cnmc_uni <- predict(fitted_mars_bdcd_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_cnmc_uni_mets <- bdcd_mars_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_cnmc_uni_mets

bdcd_btree_cnmc_uni <- predict(fitted_btree_bdcd_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_cnmc_uni_mets <- bdcd_btree_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_cnmc_uni_mets

# IUSOM
bdcd_svmr_iusom_uni <- predict(fitted_svmr_bdcd_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_iusom_uni_mets <- bdcd_svmr_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_iusom_uni_mets

bdcd_randf_iusom_uni <- predict(fitted_randf_bdcd_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_iusom_uni_mets <- bdcd_randf_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_iusom_uni_mets

bdcd_mars_iusom_uni <- predict(fitted_mars_bdcd_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_iusom_uni_mets <- bdcd_mars_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_iusom_uni_mets

bdcd_btree_iusom_uni <- predict(fitted_btree_bdcd_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_iusom_uni_mets <- bdcd_btree_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_iusom_uni_mets

rm(best_randf_bdcd_uni, best_svmr_bdcd_uni, best_btree_bdcd_uni, best_mars_bdcd_uni,
   fitted_randf_bdcd_uni, fitted_svmr_bdcd_uni, fitted_btree_bdcd_uni, fitted_mars_bdcd_uni,
   bdcd_uni_wf_res)
gc()


## BDCD (site:No Ratios) -------------------------------------------------------------------------

bdcd_site_wf_res <- readRDS(file = here("Results", "bdcd_site_wf_res_final.rds"))

workflowsets::autoplot(bdcd_site_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_site) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_svmr_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_bdcd_site) %>%
  parsnip::fit(data = medn_bdcd_nometa)

fitted_btree_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_bdcd_site) %>%
  parsnip::fit(data = medn_bdcd_nometa)

# fitted probabilities numerically 0 or 1
fitted_mars_bdcd_site <- bdcd_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_bdcd_site) %>%
  parsnip::fit(data = medn_bdcd_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
bdcd_svmr_cnmc_site <- predict(fitted_svmr_bdcd_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_cnmc_site_mets <- bdcd_svmr_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_cnmc_site_mets

bdcd_randf_cnmc_site <- predict(fitted_randf_bdcd_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_cnmc_site_mets <- bdcd_randf_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_cnmc_site_mets

bdcd_mars_cnmc_site <- predict(fitted_mars_bdcd_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_cnmc_site_mets <- bdcd_mars_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_cnmc_site_mets

bdcd_btree_cnmc_site <- predict(fitted_btree_bdcd_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_cnmc_site_mets <- bdcd_btree_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_cnmc_site_mets

# IUSOM
bdcd_svmr_iusom_site <- predict(fitted_svmr_bdcd_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_iusom_site_mets <- bdcd_svmr_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_iusom_site_mets

bdcd_randf_iusom_site <- predict(fitted_randf_bdcd_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_iusom_site_mets <- bdcd_randf_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_iusom_site_mets

bdcd_mars_iusom_site <- predict(fitted_mars_bdcd_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_iusom_site_mets <- bdcd_mars_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_iusom_site_mets

bdcd_btree_iusom_site <- predict(fitted_btree_bdcd_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_iusom_site_mets <- bdcd_btree_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_iusom_site_mets

rm(best_randf_bdcd_site, best_svmr_bdcd_site, best_btree_bdcd_site, best_mars_bdcd_site,
   fitted_randf_bdcd_site, fitted_svmr_bdcd_site, fitted_btree_bdcd_site, fitted_mars_bdcd_site,
   bdcd_site_wf_res)
gc()


## BDCD (All:Ratios) -------------------------------------------------------------------------

bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))

workflowsets::autoplot(bdcd_all_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_all_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

fitted_svmr_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_bdcd_all_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

fitted_btree_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_bdcd_all_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

# probabilities numerically 0 or 1
fitted_mars_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_bdcd_all_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
bdcd_svmr_cnmc_all_r <- predict(fitted_svmr_bdcd_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_cnmc_all_r_mets <- bdcd_svmr_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_cnmc_all_r_mets

bdcd_randf_cnmc_all_r <- predict(fitted_randf_bdcd_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_cnmc_all_r_mets <- bdcd_randf_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_cnmc_all_r_mets

bdcd_mars_cnmc_all_r <- predict(fitted_mars_bdcd_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_cnmc_all_r_mets <- bdcd_mars_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_cnmc_all_r_mets

bdcd_btree_cnmc_all_r <- predict(fitted_btree_bdcd_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_cnmc_all_r_mets <- bdcd_btree_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_cnmc_all_r_mets

# IUSOM
bdcd_svmr_iusom_all_r <- predict(fitted_svmr_bdcd_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_iusom_all_r_mets <- bdcd_svmr_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_iusom_all_r_mets

bdcd_randf_iusom_all_r <- predict(fitted_randf_bdcd_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_iusom_all_r_mets <- bdcd_randf_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_iusom_all_r_mets

bdcd_mars_iusom_all_r <- predict(fitted_mars_bdcd_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_iusom_all_r_mets <- bdcd_mars_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_iusom_all_r_mets

bdcd_btree_iusom_all_r <- predict(fitted_btree_bdcd_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_iusom_all_r_mets <- bdcd_btree_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_iusom_all_r_mets

rm(best_randf_bdcd_all_r, best_svmr_bdcd_all_r, best_btree_bdcd_all_r, best_mars_bdcd_all_r,
   fitted_randf_bdcd_all_r, fitted_svmr_bdcd_all_r, fitted_btree_bdcd_all_r, fitted_mars_bdcd_all_r,
   bdcd_all_r_wf_res)
gc()


## BDCD (Uni:Ratios) -------------------------------------------------------------------------

bdcd_uni_r_wf_res <- readRDS(file = here("Results", "bdcd_uni_r_wf_res_final.rds"))

workflowsets::autoplot(bdcd_uni_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_uni_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

fitted_svmr_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_bdcd_uni_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

fitted_btree_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_bdcd_uni_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

# fitted probs numerically 0 or 1
fitted_mars_bdcd_uni_r <- bdcd_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_bdcd_uni_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
bdcd_svmr_cnmc_uni_r <- predict(fitted_svmr_bdcd_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_cnmc_uni_r_mets <- bdcd_svmr_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_cnmc_uni_r_mets

bdcd_randf_cnmc_uni_r <- predict(fitted_randf_bdcd_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_cnmc_uni_r_mets <- bdcd_randf_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_cnmc_uni_r_mets

bdcd_mars_cnmc_uni_r <- predict(fitted_mars_bdcd_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_cnmc_uni_r_mets <- bdcd_mars_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_cnmc_uni_r_mets

bdcd_btree_cnmc_uni_r <- predict(fitted_btree_bdcd_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_cnmc_uni_r_mets <- bdcd_btree_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_cnmc_uni_r_mets

# IUSOM
bdcd_svmr_iusom_uni_r <- predict(fitted_svmr_bdcd_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_iusom_uni_r_mets <- bdcd_svmr_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_iusom_uni_r_mets

bdcd_randf_iusom_uni_r <- predict(fitted_randf_bdcd_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_iusom_uni_r_mets <- bdcd_randf_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_iusom_uni_r_mets

bdcd_mars_iusom_uni_r <- predict(fitted_mars_bdcd_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_iusom_uni_r_mets <- bdcd_mars_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_iusom_uni_r_mets

bdcd_btree_iusom_uni_r <- predict(fitted_btree_bdcd_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_iusom_uni_r_mets <- bdcd_btree_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_iusom_uni_r_mets

rm(best_randf_bdcd_uni_r, best_svmr_bdcd_uni_r, best_btree_bdcd_uni_r, best_mars_bdcd_uni_r,
   fitted_randf_bdcd_uni_r, fitted_svmr_bdcd_uni_r, fitted_btree_bdcd_uni_r, fitted_mars_bdcd_uni_r,
   bdcd_uni_r_wf_res)
gc()


## BDCD (site:Ratios) -------------------------------------------------------------------------

bdcd_site_r_wf_res <- readRDS(file = here("Results", "bdcd_site_r_wf_res_final.rds"))

workflowsets::autoplot(bdcd_site_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_site_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

fitted_svmr_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_bdcd_site_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

fitted_btree_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_bdcd_site_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

# algo did not converge for response "ctrl"
# fitted probs numerically 0 or 1
fitted_mars_bdcd_site_r <- bdcd_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_bdcd_site_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
bdcd_svmr_cnmc_site_r <- predict(fitted_svmr_bdcd_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_cnmc_site_r_mets <- bdcd_svmr_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_cnmc_site_r_mets

bdcd_randf_cnmc_site_r <- predict(fitted_randf_bdcd_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_cnmc_site_r_mets <- bdcd_randf_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_cnmc_site_r_mets

bdcd_mars_cnmc_site_r <- predict(fitted_mars_bdcd_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_cnmc_site_r_mets <- bdcd_mars_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_cnmc_site_r_mets

bdcd_btree_cnmc_site_r <- predict(fitted_btree_bdcd_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_cnmc_site_r_mets <- bdcd_btree_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_cnmc_site_r_mets

# IUSOM
bdcd_svmr_iusom_site_r <- predict(fitted_svmr_bdcd_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_bdcd_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_svmr_iusom_site_r_mets <- bdcd_svmr_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_svmr_iusom_site_r_mets

bdcd_randf_iusom_site_r <- predict(fitted_randf_bdcd_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_randf_iusom_site_r_mets <- bdcd_randf_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_randf_iusom_site_r_mets

bdcd_mars_iusom_site_r <- predict(fitted_mars_bdcd_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_bdcd_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_mars_iusom_site_r_mets <- bdcd_mars_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_mars_iusom_site_r_mets

bdcd_btree_iusom_site_r <- predict(fitted_btree_bdcd_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_bdcd_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_btree_iusom_site_r_mets <- bdcd_btree_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_btree_iusom_site_r_mets

rm(best_randf_bdcd_site_r, best_svmr_bdcd_site_r, best_btree_bdcd_site_r, best_mars_bdcd_site_r,
   fitted_randf_bdcd_site_r, fitted_svmr_bdcd_site_r, fitted_btree_bdcd_site_r, fitted_mars_bdcd_site_r,
   bdcd_site_r_wf_res)
gc()


## -------------------------------------------------------------------------

## CNMC (All:No Ratios) -------------------------------------------------------------------------

cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))

workflowsets::autoplot(cnmc_all_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_all) %>%
  parsnip::fit(data = medn_cnmc_nometa)

fitted_svmr_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_cnmc_all) %>%
  parsnip::fit(data = medn_cnmc_nometa)

fitted_btree_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_cnmc_all) %>%
  parsnip::fit(data = medn_cnmc_nometa)

# algo did not converge for response "ctrl"
# fitted probs numerically 0 or 1
fitted_mars_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_cnmc_all) %>%
  parsnip::fit(data = medn_cnmc_nometa)

## Predict test data and evaluate performance

# BDCD (non-paired)
cnmc_svmr_bdcd_all <- predict(fitted_svmr_cnmc_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_bdcd_all_mets <- cnmc_svmr_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_bdcd_all_mets

cnmc_randf_bdcd_all <- predict(fitted_randf_cnmc_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_bdcd_all_mets <- cnmc_randf_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_bdcd_all_mets

cnmc_mars_bdcd_all <- predict(fitted_mars_cnmc_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_bdcd_all_mets <- cnmc_mars_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_bdcd_all_mets

cnmc_btree_bdcd_all <- predict(fitted_btree_cnmc_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_bdcd_all_mets <- cnmc_btree_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_bdcd_all_mets

# IUSOM
cnmc_svmr_iusom_all <- predict(fitted_svmr_cnmc_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_iusom_all_mets <- cnmc_svmr_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_iusom_all_mets

cnmc_randf_iusom_all <- predict(fitted_randf_cnmc_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_iusom_all_mets <- cnmc_randf_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_iusom_all_mets

cnmc_mars_iusom_all <- predict(fitted_mars_cnmc_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_iusom_all_mets <- cnmc_mars_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_iusom_all_mets

cnmc_btree_iusom_all <- predict(fitted_btree_cnmc_all, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_all, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_iusom_all_mets <- cnmc_btree_iusom_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_iusom_all_mets

rm(best_randf_cnmc_all, best_svmr_cnmc_all, best_btree_cnmc_all, best_mars_cnmc_all,
   fitted_randf_cnmc_all, fitted_svmr_cnmc_all, fitted_btree_cnmc_all, fitted_mars_cnmc_all,
   cnmc_all_wf_res)
gc()


## CNMC (Uni:No Ratios) -------------------------------------------------------------------------

cnmc_uni_wf_res <- readRDS(file = here("Results", "cnmc_uni_wf_res_final.rds"))

workflowsets::autoplot(cnmc_uni_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_uni) %>%
  parsnip::fit(data = medn_cnmc_nometa)

fitted_svmr_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_cnmc_uni) %>%
  parsnip::fit(data = medn_cnmc_nometa)

fitted_btree_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_cnmc_uni) %>%
  parsnip::fit(data = medn_cnmc_nometa)

# fitted probs numerically 0 or 1
fitted_mars_cnmc_uni <- cnmc_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_cnmc_uni) %>%
  parsnip::fit(data = medn_cnmc_nometa)

## Predict test data and evaluate performance

# BDCD (non-paired)
cnmc_svmr_bdcd_uni <- predict(fitted_svmr_cnmc_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_bdcd_uni_mets <- cnmc_svmr_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_bdcd_uni_mets

cnmc_randf_bdcd_uni <- predict(fitted_randf_cnmc_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_bdcd_uni_mets <- cnmc_randf_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_bdcd_uni_mets

cnmc_mars_bdcd_uni <- predict(fitted_mars_cnmc_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_bdcd_uni_mets <- cnmc_mars_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_bdcd_uni_mets

cnmc_btree_bdcd_uni <- predict(fitted_btree_cnmc_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_bdcd_uni_mets <- cnmc_btree_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_bdcd_uni_mets

# IUSOM
cnmc_svmr_iusom_uni <- predict(fitted_svmr_cnmc_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_iusom_uni_mets <- cnmc_svmr_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_iusom_uni_mets

cnmc_randf_iusom_uni <- predict(fitted_randf_cnmc_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_iusom_uni_mets <- cnmc_randf_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_iusom_uni_mets

cnmc_mars_iusom_uni <- predict(fitted_mars_cnmc_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_iusom_uni_mets <- cnmc_mars_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_iusom_uni_mets

cnmc_btree_iusom_uni <- predict(fitted_btree_cnmc_uni, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_uni, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_iusom_uni_mets <- cnmc_btree_iusom_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_iusom_uni_mets

rm(best_randf_cnmc_uni, best_svmr_cnmc_uni, best_btree_cnmc_uni, best_mars_cnmc_uni,
   fitted_randf_cnmc_uni, fitted_svmr_cnmc_uni, fitted_btree_cnmc_uni, fitted_mars_cnmc_uni,
   cnmc_uni_wf_res)
gc()


## CNMC (site:No Ratios) -------------------------------------------------------------------------

cnmc_site_wf_res <- readRDS(file = here("Results", "cnmc_site_wf_res_final.rds"))

workflowsets::autoplot(cnmc_site_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_site) %>%
  parsnip::fit(data = medn_cnmc_nometa)

fitted_svmr_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_cnmc_site) %>%
  parsnip::fit(data = medn_cnmc_nometa)

fitted_btree_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_cnmc_site) %>%
  parsnip::fit(data = medn_cnmc_nometa)

# fitted probs numerically 0 or 1
fitted_mars_cnmc_site <- cnmc_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_cnmc_site) %>%
  parsnip::fit(data = medn_cnmc_nometa)

## Predict test data and evaluate performance

# BDCD (non-paired)
cnmc_svmr_bdcd_site <- predict(fitted_svmr_cnmc_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_bdcd_site_mets <- cnmc_svmr_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_bdcd_site_mets

cnmc_randf_bdcd_site <- predict(fitted_randf_cnmc_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_bdcd_site_mets <- cnmc_randf_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_bdcd_site_mets

cnmc_mars_bdcd_site <- predict(fitted_mars_cnmc_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_bdcd_site_mets <- cnmc_mars_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_bdcd_site_mets

cnmc_btree_bdcd_site <- predict(fitted_btree_cnmc_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_bdcd_site_mets <- cnmc_btree_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_bdcd_site_mets

# IUSOM
cnmc_svmr_iusom_site <- predict(fitted_svmr_cnmc_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_iusom_site_mets <- cnmc_svmr_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_iusom_site_mets

cnmc_randf_iusom_site <- predict(fitted_randf_cnmc_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_iusom_site_mets <- cnmc_randf_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_iusom_site_mets

cnmc_mars_iusom_site <- predict(fitted_mars_cnmc_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_iusom_site_mets <- cnmc_mars_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_iusom_site_mets

cnmc_btree_iusom_site <- predict(fitted_btree_cnmc_site, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_site, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_iusom_site_mets <- cnmc_btree_iusom_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_iusom_site_mets

rm(best_randf_cnmc_site, best_svmr_cnmc_site, best_btree_cnmc_site, best_mars_cnmc_site,
   fitted_randf_cnmc_site, fitted_svmr_cnmc_site, fitted_btree_cnmc_site, fitted_mars_cnmc_site,
   cnmc_site_wf_res)
gc()


## CNMC (All:Ratios) -------------------------------------------------------------------------

cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))

workflowsets::autoplot(cnmc_all_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_all_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

fitted_svmr_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_cnmc_all_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

fitted_btree_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_cnmc_all_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

# algo did not converge for response "ctrl"
# fitted probs numerically 0 or 1
fitted_mars_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_cnmc_all_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

## Predict test data and evaluate performance

# BDCD (non-paired)
cnmc_svmr_bdcd_all_r <- predict(fitted_svmr_cnmc_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_bdcd_all_r_mets <- cnmc_svmr_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_bdcd_all_r_mets

cnmc_randf_bdcd_all_r <- predict(fitted_randf_cnmc_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_bdcd_all_r_mets <- cnmc_randf_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_bdcd_all_r_mets

cnmc_mars_bdcd_all_r <- predict(fitted_mars_cnmc_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_bdcd_all_r_mets <- cnmc_mars_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_bdcd_all_r_mets

cnmc_btree_bdcd_all_r <- predict(fitted_btree_cnmc_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_bdcd_all_r_mets <- cnmc_btree_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_bdcd_all_r_mets

# IUSOM
cnmc_svmr_iusom_all_r <- predict(fitted_svmr_cnmc_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_iusom_all_r_mets <- cnmc_svmr_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_iusom_all_r_mets

cnmc_randf_iusom_all_r <- predict(fitted_randf_cnmc_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_iusom_all_r_mets <- cnmc_randf_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_iusom_all_r_mets

cnmc_mars_iusom_all_r <- predict(fitted_mars_cnmc_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_iusom_all_r_mets <- cnmc_mars_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_iusom_all_r_mets

cnmc_btree_iusom_all_r <- predict(fitted_btree_cnmc_all_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_all_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_iusom_all_r_mets <- cnmc_btree_iusom_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_iusom_all_r_mets

rm(best_randf_cnmc_all_r, best_svmr_cnmc_all_r, best_btree_cnmc_all_r, best_mars_cnmc_all_r,
   fitted_randf_cnmc_all_r, fitted_svmr_cnmc_all_r, fitted_btree_cnmc_all_r, fitted_mars_cnmc_all_r,
   cnmc_all_r_wf_res)
gc()


## CNMC (Uni:Ratios) -------------------------------------------------------------------------

cnmc_uni_r_wf_res <- readRDS(file = here("Results", "cnmc_uni_r_wf_res_final.rds"))

workflowsets::autoplot(cnmc_uni_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_uni_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

fitted_svmr_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_cnmc_uni_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

fitted_btree_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_cnmc_uni_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

# algo did not converge for response "ctrl"
# fitted probs numerically 0 or 1
fitted_mars_cnmc_uni_r <- cnmc_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_cnmc_uni_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

## Predict test data and evaluate performance

# BDCD (non-paired)
cnmc_svmr_bdcd_uni_r <- predict(fitted_svmr_cnmc_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_bdcd_uni_r_mets <- cnmc_svmr_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_bdcd_uni_r_mets

cnmc_randf_bdcd_uni_r <- predict(fitted_randf_cnmc_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_bdcd_uni_r_mets <- cnmc_randf_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_bdcd_uni_r_mets

cnmc_mars_bdcd_uni_r <- predict(fitted_mars_cnmc_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_bdcd_uni_r_mets <- cnmc_mars_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_bdcd_uni_r_mets

cnmc_btree_bdcd_uni_r <- predict(fitted_btree_cnmc_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_bdcd_uni_r_mets <- cnmc_btree_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_bdcd_uni_r_mets

# IUSOM
cnmc_svmr_iusom_uni_r <- predict(fitted_svmr_cnmc_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_iusom_uni_r_mets <- cnmc_svmr_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_iusom_uni_r_mets

cnmc_randf_iusom_uni_r <- predict(fitted_randf_cnmc_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_iusom_uni_r_mets <- cnmc_randf_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_iusom_uni_r_mets

cnmc_mars_iusom_uni_r <- predict(fitted_mars_cnmc_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_iusom_uni_r_mets <- cnmc_mars_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_iusom_uni_r_mets

cnmc_btree_iusom_uni_r <- predict(fitted_btree_cnmc_uni_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_uni_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_iusom_uni_r_mets <- cnmc_btree_iusom_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_iusom_uni_r_mets

rm(best_randf_cnmc_uni_r, best_svmr_cnmc_uni_r, best_btree_cnmc_uni_r, best_mars_cnmc_uni_r,
   fitted_randf_cnmc_uni_r, fitted_svmr_cnmc_uni_r, fitted_btree_cnmc_uni_r, fitted_mars_cnmc_uni_r,
   cnmc_uni_r_wf_res)
gc()


## CNMC (site:Ratios) -------------------------------------------------------------------------

cnmc_site_r_wf_res <- readRDS(file = here("Results", "cnmc_site_r_wf_res_final.rds"))

workflowsets::autoplot(cnmc_site_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_site_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

fitted_svmr_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_cnmc_site_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

fitted_btree_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_cnmc_site_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

# algo did not converge for response "ctrl"
# fitted probs numerically 0 or 1
fitted_mars_cnmc_site_r <- cnmc_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_cnmc_site_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

## Predict test data and evaluate performance

# BDCD (non-paired)
cnmc_svmr_bdcd_site_r <- predict(fitted_svmr_cnmc_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_bdcd_site_r_mets <- cnmc_svmr_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_bdcd_site_r_mets

cnmc_randf_bdcd_site_r <- predict(fitted_randf_cnmc_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_bdcd_site_r_mets <- cnmc_randf_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_bdcd_site_r_mets

cnmc_mars_bdcd_site_r <- predict(fitted_mars_cnmc_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_bdcd_site_r_mets <- cnmc_mars_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_bdcd_site_r_mets

cnmc_btree_bdcd_site_r <- predict(fitted_btree_cnmc_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_bdcd_site_r_mets <- cnmc_btree_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_bdcd_site_r_mets


# IUSOM
cnmc_svmr_iusom_site_r <- predict(fitted_svmr_cnmc_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_cnmc_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_svmr_iusom_site_r_mets <- cnmc_svmr_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_svmr_iusom_site_r_mets

cnmc_randf_iusom_site_r <- predict(fitted_randf_cnmc_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_randf_iusom_site_r_mets <- cnmc_randf_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_randf_iusom_site_r_mets

cnmc_mars_iusom_site_r <- predict(fitted_mars_cnmc_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_cnmc_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_mars_iusom_site_r_mets <- cnmc_mars_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_mars_iusom_site_r_mets

cnmc_btree_iusom_site_r <- predict(fitted_btree_cnmc_site_r, medn_iusom_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_cnmc_site_r, medn_iusom_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_btree_iusom_site_r_mets <- cnmc_btree_iusom_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_btree_iusom_site_r_mets


rm(best_randf_cnmc_site_r, best_svmr_cnmc_site_r, best_btree_cnmc_site_r, best_mars_cnmc_site_r,
   fitted_randf_cnmc_site_r, fitted_svmr_cnmc_site_r, fitted_btree_cnmc_site_r, fitted_mars_cnmc_site_r,
   cnmc_site_r_wf_res)
gc()


## -------------------------------------------------------------------------

## IUSOM (All:No Ratios) -------------------------------------------------------------------------

iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))

workflowsets::autoplot(iusom_all_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_all) %>%
  parsnip::fit(data = medn_iusom_nometa)

fitted_svmr_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_iusom_all) %>%
  parsnip::fit(data = medn_iusom_nometa)

fitted_btree_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_iusom_all) %>%
  parsnip::fit(data = medn_iusom_nometa)

# fitted probs numerically 0 or 1
fitted_mars_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_iusom_all) %>%
  parsnip::fit(data = medn_iusom_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
iusom_svmr_cnmc_all <- predict(fitted_svmr_iusom_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_cnmc_all_mets <- iusom_svmr_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_cnmc_all_mets

iusom_randf_cnmc_all <- predict(fitted_randf_iusom_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_cnmc_all_mets <- iusom_randf_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_cnmc_all_mets

iusom_mars_cnmc_all <- predict(fitted_mars_iusom_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_cnmc_all_mets <- iusom_mars_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_cnmc_all_mets

iusom_btree_cnmc_all <- predict(fitted_btree_iusom_all, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_all, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_cnmc_all_mets <- iusom_btree_cnmc_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_cnmc_all_mets

# BDCD
iusom_svmr_bdcd_all <- predict(fitted_svmr_iusom_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_bdcd_all_mets <- iusom_svmr_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_bdcd_all_mets

iusom_randf_bdcd_all <- predict(fitted_randf_iusom_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_bdcd_all_mets <- iusom_randf_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_bdcd_all_mets

iusom_mars_bdcd_all <- predict(fitted_mars_iusom_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_bdcd_all_mets <- iusom_mars_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_bdcd_all_mets

iusom_btree_bdcd_all <- predict(fitted_btree_iusom_all, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_all, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_bdcd_all_mets <- iusom_btree_bdcd_all %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_bdcd_all_mets

rm(best_randf_iusom_all, best_svmr_iusom_all, best_btree_iusom_all, best_mars_iusom_all,
   fitted_randf_iusom_all, fitted_svmr_iusom_all, fitted_btree_iusom_all, fitted_mars_iusom_all,
   iusom_all_wf_res)
gc()


## IUSOM (Uni:No Ratios) -------------------------------------------------------------------------

iusom_uni_wf_res <- readRDS(file = here("Results", "iusom_uni_wf_res_final.rds"))

workflowsets::autoplot(iusom_uni_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_uni) %>%
  parsnip::fit(data = medn_iusom_nometa)

fitted_svmr_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_iusom_uni) %>%
  parsnip::fit(data = medn_iusom_nometa)

fitted_btree_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_iusom_uni) %>%
  parsnip::fit(data = medn_iusom_nometa)

# fitted probs numerically 0 or 1
fitted_mars_iusom_uni <- iusom_uni_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_iusom_uni) %>%
  parsnip::fit(data = medn_iusom_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_svmr_cnmc_uni <- predict(fitted_svmr_iusom_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_cnmc_uni_mets <- iusom_svmr_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_cnmc_uni_mets

iusom_randf_cnmc_uni <- predict(fitted_randf_iusom_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_cnmc_uni_mets <- iusom_randf_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_cnmc_uni_mets

# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_mars_cnmc_uni <- predict(fitted_mars_iusom_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_cnmc_uni_mets <- iusom_mars_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_cnmc_uni_mets

iusom_btree_cnmc_uni <- predict(fitted_btree_iusom_uni, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_uni, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_cnmc_uni_mets <- iusom_btree_cnmc_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_cnmc_uni_mets

# BDCD
# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_svmr_bdcd_uni <- predict(fitted_svmr_iusom_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_bdcd_uni_mets <- iusom_svmr_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_bdcd_uni_mets

iusom_randf_bdcd_uni <- predict(fitted_randf_iusom_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_bdcd_uni_mets <- iusom_randf_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_bdcd_uni_mets

# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_mars_bdcd_uni <- predict(fitted_mars_iusom_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_bdcd_uni_mets <- iusom_mars_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_bdcd_uni_mets

iusom_btree_bdcd_uni <- predict(fitted_btree_iusom_uni, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_uni, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_bdcd_uni_mets <- iusom_btree_bdcd_uni %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_bdcd_uni_mets

rm(best_randf_iusom_uni, best_svmr_iusom_uni, best_btree_iusom_uni, best_mars_iusom_uni,
   fitted_randf_iusom_uni, fitted_svmr_iusom_uni, fitted_btree_iusom_uni, fitted_mars_iusom_uni,
   iusom_uni_wf_res)
gc()


## IUSOM (site:No Ratios) -------------------------------------------------------------------------

iusom_site_wf_res <- readRDS(file = here("Results", "iusom_site_wf_res_final.rds"))

workflowsets::autoplot(iusom_site_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_site) %>%
  parsnip::fit(data = medn_iusom_nometa)

fitted_svmr_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_iusom_site) %>%
  parsnip::fit(data = medn_iusom_nometa)

fitted_btree_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_iusom_site) %>%
  parsnip::fit(data = medn_iusom_nometa)

# fitted probs numerically 0 or 1
fitted_mars_iusom_site <- iusom_site_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_iusom_site) %>%
  parsnip::fit(data = medn_iusom_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
iusom_svmr_cnmc_site <- predict(fitted_svmr_iusom_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_cnmc_site_mets <- iusom_svmr_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_cnmc_site_mets

iusom_randf_cnmc_site <- predict(fitted_randf_iusom_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_cnmc_site_mets <- iusom_randf_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_cnmc_site_mets

iusom_mars_cnmc_site <- predict(fitted_mars_iusom_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_cnmc_site_mets <- iusom_mars_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_cnmc_site_mets

iusom_btree_cnmc_site <- predict(fitted_btree_iusom_site, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_site, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_cnmc_site_mets <- iusom_btree_cnmc_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_cnmc_site_mets

# BDCD
iusom_svmr_bdcd_site <- predict(fitted_svmr_iusom_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_bdcd_site_mets <- iusom_svmr_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_bdcd_site_mets

iusom_randf_bdcd_site <- predict(fitted_randf_iusom_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_bdcd_site_mets <- iusom_randf_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_bdcd_site_mets

iusom_mars_bdcd_site <- predict(fitted_mars_iusom_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_bdcd_site_mets <- iusom_mars_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_bdcd_site_mets

iusom_btree_bdcd_site <- predict(fitted_btree_iusom_site, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_site, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_bdcd_site_mets <- iusom_btree_bdcd_site %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_bdcd_site_mets

rm(best_randf_iusom_site, best_svmr_iusom_site, best_btree_iusom_site, best_mars_iusom_site,
   fitted_randf_iusom_site, fitted_svmr_iusom_site, fitted_btree_iusom_site, fitted_mars_iusom_site,
   iusom_site_wf_res)
gc()


## IUSOM (All:Ratios) -------------------------------------------------------------------------

iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))

workflowsets::autoplot(iusom_all_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_all_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_svmr_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_iusom_all_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_btree_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_iusom_all_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_mars_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_iusom_all_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
iusom_svmr_cnmc_all_r <- predict(fitted_svmr_iusom_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_cnmc_all_r_mets <- iusom_svmr_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_cnmc_all_r_mets

iusom_randf_cnmc_all_r <- predict(fitted_randf_iusom_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_cnmc_all_r_mets <- iusom_randf_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_cnmc_all_r_mets

iusom_mars_cnmc_all_r <- predict(fitted_mars_iusom_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_cnmc_all_r_mets <- iusom_mars_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_cnmc_all_r_mets

iusom_btree_cnmc_all_r <- predict(fitted_btree_iusom_all_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_all_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_cnmc_all_r_mets <- iusom_btree_cnmc_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_cnmc_all_r_mets

# BDCD
iusom_svmr_bdcd_all_r <- predict(fitted_svmr_iusom_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_bdcd_all_r_mets <- iusom_svmr_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_bdcd_all_r_mets

iusom_randf_bdcd_all_r <- predict(fitted_randf_iusom_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_bdcd_all_r_mets <- iusom_randf_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_bdcd_all_r_mets

iusom_mars_bdcd_all_r <- predict(fitted_mars_iusom_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_bdcd_all_r_mets <- iusom_mars_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_bdcd_all_r_mets

iusom_btree_bdcd_all_r <- predict(fitted_btree_iusom_all_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_all_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_bdcd_all_r_mets <- iusom_btree_bdcd_all_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_bdcd_all_r_mets

rm(best_randf_iusom_all_r, best_svmr_iusom_all_r, best_btree_iusom_all_r, best_mars_iusom_all_r,
   fitted_randf_iusom_all_r, fitted_svmr_iusom_all_r, fitted_btree_iusom_all_r, fitted_mars_iusom_all_r,
   iusom_all_r_wf_res)
gc()


## IUSOM (Uni:Ratios) -------------------------------------------------------------------------

iusom_uni_r_wf_res <- readRDS(file = here("Results", "iusom_uni_r_wf_res_final.rds"))

workflowsets::autoplot(iusom_uni_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_uni_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_svmr_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_iusom_uni_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_btree_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_iusom_uni_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_mars_iusom_uni_r <- iusom_uni_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_iusom_uni_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_svmr_cnmc_uni_r <- predict(fitted_svmr_iusom_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_cnmc_uni_r_mets <- iusom_svmr_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_cnmc_uni_r_mets

iusom_randf_cnmc_uni_r <- predict(fitted_randf_iusom_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_cnmc_uni_r_mets <- iusom_randf_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_cnmc_uni_r_mets

# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_mars_cnmc_uni_r <- predict(fitted_mars_iusom_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_cnmc_uni_r_mets <- iusom_mars_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_cnmc_uni_r_mets

iusom_btree_cnmc_uni_r <- predict(fitted_btree_iusom_uni_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_uni_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_cnmc_uni_r_mets <- iusom_btree_cnmc_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_cnmc_uni_r_mets

# BDCD
# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_svmr_bdcd_uni_r <- predict(fitted_svmr_iusom_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_bdcd_uni_r_mets <- iusom_svmr_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_bdcd_uni_r_mets

iusom_randf_bdcd_uni_r <- predict(fitted_randf_iusom_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_bdcd_uni_r_mets <- iusom_randf_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_bdcd_uni_r_mets

# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_mars_bdcd_uni_r <- predict(fitted_mars_iusom_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_bdcd_uni_r_mets <- iusom_mars_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_bdcd_uni_r_mets

iusom_btree_bdcd_uni_r <- predict(fitted_btree_iusom_uni_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_uni_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_bdcd_uni_r_mets <- iusom_btree_bdcd_uni_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_bdcd_uni_r_mets

rm(best_randf_iusom_uni_r, best_svmr_iusom_uni_r, best_btree_iusom_uni_r, best_mars_iusom_uni_r,
   fitted_randf_iusom_uni_r, fitted_svmr_iusom_uni_r, fitted_btree_iusom_uni_r, fitted_mars_iusom_uni_r,
   iusom_uni_r_wf_res) 
gc()


## IUSOM (site:Ratios) -------------------------------------------------------------------------

iusom_uni_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))

workflowsets::autoplot(iusom_site_r_wf_res, select_best = TRUE)

# Extract best of each model
best_randf_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

best_svmr_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_svmr") %>%
  tune::select_best(metric = "roc_auc")

best_btree_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_btree") %>%
  tune::select_best(metric = "roc_auc")

best_mars_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_mars") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_site_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_svmr_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_svmr") %>%
  tune::finalize_workflow(best_svmr_iusom_site_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_btree_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_btree") %>%
  tune::finalize_workflow(best_btree_iusom_site_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

fitted_mars_iusom_site_r <- iusom_site_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_mars") %>%
  tune::finalize_workflow(best_mars_iusom_site_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

## Predict test data and evaluate performance

# CNMC (non-paired)
# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_svmr_cnmc_site_r <- predict(fitted_svmr_iusom_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_cnmc_site_r_mets <- iusom_svmr_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_cnmc_site_r_mets

iusom_randf_cnmc_site_r <- predict(fitted_randf_iusom_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_cnmc_site_r_mets <- iusom_randf_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_cnmc_site_r_mets

# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_mars_cnmc_site_r <- predict(fitted_mars_iusom_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_cnmc_site_r_mets <- iusom_mars_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_cnmc_site_r_mets

iusom_btree_cnmc_site_r <- predict(fitted_btree_iusom_site_r, medn_cnmc_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_site_r, medn_cnmc_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_cnmc_site_r_mets <- iusom_btree_cnmc_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_cnmc_site_r_mets

# BDCD
# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_svmr_bdcd_site_r <- predict(fitted_svmr_iusom_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_svmr_iusom_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_svmr_bdcd_site_r_mets <- iusom_svmr_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_svmr_bdcd_site_r_mets

iusom_randf_bdcd_site_r <- predict(fitted_randf_iusom_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_randf_bdcd_site_r_mets <- iusom_randf_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_randf_bdcd_site_r_mets

# While computing binary `precision()`, no predicted events were detected (i.e. `true_positive + false_positive = 0`).
iusom_mars_bdcd_site_r <- predict(fitted_mars_iusom_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_mars_iusom_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_mars_bdcd_site_r_mets <- iusom_mars_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_mars_bdcd_site_r_mets

iusom_btree_bdcd_site_r <- predict(fitted_btree_iusom_site_r, medn_bdcd_r_nometa) %>%
  dplyr::bind_cols(predict(fitted_btree_iusom_site_r, medn_bdcd_r_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_r_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_btree_bdcd_site_r_mets <- iusom_btree_bdcd_site_r %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_btree_bdcd_site_r_mets

rm(best_randf_iusom_site_r, best_svmr_iusom_site_r, best_btree_iusom_site_r, best_mars_iusom_site_r,
   fitted_randf_iusom_site_r, fitted_svmr_iusom_site_r, fitted_btree_iusom_site_r, fitted_mars_iusom_site_r,
   iusom_site_r_wf_res)
gc()


## -------------------------------------------------------------------------


### -------------------------------------------------------------------------


## Figure 3A ---------------------------------------------------------------

# "Cross-validation" data for ROC AUC figure
bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))

# Extract best of each model
best_randf_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# split bdcd dat into train/test set
dat_split <- rsample::initial_split(data = medn_bdcd_nometa, prop = 3/4)
train_dat <- rsample::training(dat_split)
test_dat  <- rsample::testing(dat_split)

# Fit the extracted best models
fitted_randf_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_all) %>%
  parsnip::fit(data = train_dat)

## Predict test data and evaluate performance
bdcd_randf_bdcd_all <- predict(fitted_randf_bdcd_all, test_dat) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_all, test_dat, type = "prob")) %>%
  dplyr::bind_cols(test_dat %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
rm(bdcd_all_wf_res, best_randf_bdcd_all, dat_split, 
   train_dat, test_dat, fitted_randf_bdcd_all)


cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))

# Extract best of each model
best_randf_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# split cnmc dat into train/test set
dat_split <- rsample::initial_split(data = medn_cnmc_nometa, prop = 3/4)
train_dat <- rsample::training(dat_split)
test_dat  <- rsample::testing(dat_split)

# Fit the extracted best models
fitted_randf_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_all) %>%
  parsnip::fit(data = train_dat)

## Predict test data and evaluate performance
cnmc_randf_cnmc_all <- predict(fitted_randf_cnmc_all, test_dat) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_all, test_dat, type = "prob")) %>%
  dplyr::bind_cols(test_dat %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
rm(cnmc_all_wf_res, best_randf_cnmc_all, dat_split, 
   train_dat, test_dat, fitted_randf_cnmc_all)


iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))

# Extract best of each model
best_randf_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# split iusom dat into train/test set
dat_split <- rsample::initial_split(data = medn_iusom_nometa, prop = 3/4)
train_dat <- rsample::training(dat_split)
test_dat  <- rsample::testing(dat_split)

# Fit the extracted best models
fitted_randf_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_all) %>%
  parsnip::fit(data = train_dat)

## Predict test data and evaluate performance
iusom_randf_iusom_all <- predict(fitted_randf_iusom_all, test_dat) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_all, test_dat, type = "prob")) %>%
  dplyr::bind_cols(test_dat %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
rm(iusom_all_wf_res, best_randf_iusom_all, dat_split, 
   train_dat, test_dat, fitted_randf_iusom_all)


bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))

# Extract best of each model
best_randf_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# split bdcd dat into train/test set
dat_split <- rsample::initial_split(data = medn_bdcd_r_nometa, prop = 3/4)
train_dat <- rsample::training(dat_split)
test_dat  <- rsample::testing(dat_split)

# Fit the extracted best models
fitted_randf_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_all_r) %>%
  parsnip::fit(data = train_dat)

## Predict test data and evaluate performance
bdcd_randf_bdcd_all_r <- predict(fitted_randf_bdcd_all_r, test_dat) %>%
  dplyr::bind_cols(predict(fitted_randf_bdcd_all_r, test_dat, type = "prob")) %>%
  dplyr::bind_cols(test_dat %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
rm(bdcd_all_r_wf_res, best_randf_bdcd_all_r, dat_split, 
   train_dat, test_dat, fitted_randf_bdcd_all_r)


cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))

# Extract best of each model
best_randf_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# split cnmc dat into train/test set
dat_split <- rsample::initial_split(data = medn_cnmc_r_nometa, prop = 3/4)
train_dat <- rsample::training(dat_split)
test_dat  <- rsample::testing(dat_split)

# Fit the extracted best models
fitted_randf_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_all_r) %>%
  parsnip::fit(data = train_dat)

## Predict test data and evaluate performance
cnmc_randf_cnmc_all_r <- predict(fitted_randf_cnmc_all_r, test_dat) %>%
  dplyr::bind_cols(predict(fitted_randf_cnmc_all_r, test_dat, type = "prob")) %>%
  dplyr::bind_cols(test_dat %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
rm(cnmc_all_r_wf_res, best_randf_cnmc_all_r, dat_split, 
   train_dat, test_dat, fitted_randf_cnmc_all_r)


iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))

# Extract best of each model
best_randf_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# split iusom dat into train/test set
dat_split <- rsample::initial_split(data = medn_iusom_r_nometa, prop = 3/4)
train_dat <- rsample::training(dat_split)
test_dat  <- rsample::testing(dat_split)

# Fit the extracted best models
fitted_randf_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_all_r) %>%
  parsnip::fit(data = train_dat)

## Predict test data and evaluate performance
iusom_randf_iusom_all_r <- predict(fitted_randf_iusom_all_r, test_dat) %>%
  dplyr::bind_cols(predict(fitted_randf_iusom_all_r, test_dat, type = "prob")) %>%
  dplyr::bind_cols(test_dat %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
rm(iusom_all_r_wf_res, best_randf_iusom_all_r, dat_split, 
   train_dat, test_dat, fitted_randf_iusom_all_r)

par(mfrow = c(1,3))
pROC::roc(response = ifelse(bdcd_randf_cnmc_all$OUTCOME == "T1D", 1, 0),
          predictor = bdcd_randf_cnmc_all$pred_Case,
          direction = "<",
          plot = TRUE,
          col = "blue",
          lty = 2)
pROC::roc(response = ifelse(bdcd_randf_cnmc_all_r$OUTCOME == "T1D", 1, 0),
          predictor = bdcd_randf_cnmc_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "blue",
          lty = 1)
pROC::roc(response = ifelse(bdcd_randf_iusom_all$OUTCOME == "T1D", 1, 0),
          predictor = bdcd_randf_iusom_all$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "red",
          lty = 2)
pROC::roc(response = ifelse(bdcd_randf_iusom_all_r$OUTCOME == "T1D", 1, 0),
          predictor = bdcd_randf_iusom_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "red",
          lty = 1)
pROC::roc(response = ifelse(bdcd_randf_bdcd_all$OUTCOME == "T1D", 1, 0),
          predictor = bdcd_randf_bdcd_all$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "forestgreen",
          lty = 2)
pROC::roc(response = ifelse(bdcd_randf_bdcd_all_r$OUTCOME == "T1D", 1, 0),
          predictor = bdcd_randf_bdcd_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "forestgreen",
          lty = 1)
legend("bottomright",
       legend = c("BDCD -> CNMC (All Metabolites)", "BDCD -> IUSOM (All Metabolites)",
                  "BDCD Cross Validation (All Metabolites)",
                  "BDCD -> CNMC (All Metabolite Ratios)", "BDCD -> IUSOM (All Metabolite Ratios)",
                  "BDCD Cross Validation (All Metabolite Ratios)"),
       col = c("blue", "red", "forestgreen", "blue", "red", "forestgreen"),
       lty = c(2,2,2,1,1,1),
       lwd = 2,
       cex = 0.8)



pROC::roc(response = ifelse(cnmc_randf_bdcd_all$OUTCOME == "T1D", 1, 0),
          predictor = cnmc_randf_bdcd_all$pred_Case,
          direction = "<",
          plot = TRUE,
          col = "blue",
          lty = 2)
pROC::roc(response = ifelse(cnmc_randf_bdcd_all_r$OUTCOME == "T1D", 1, 0),
          predictor = cnmc_randf_bdcd_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "blue",
          lty = 1)
pROC::roc(response = ifelse(cnmc_randf_iusom_all$OUTCOME == "T1D", 1, 0),
          predictor = cnmc_randf_iusom_all$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "red",
          lty = 2)
pROC::roc(response = ifelse(cnmc_randf_iusom_all_r$OUTCOME == "T1D", 1, 0),
          predictor = cnmc_randf_iusom_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "red",
          lty = 1)
pROC::roc(response = ifelse(cnmc_randf_cnmc_all$OUTCOME == "T1D", 1, 0),
          predictor = cnmc_randf_cnmc_all$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "forestgreen",
          lty = 2)
pROC::roc(response = ifelse(cnmc_randf_cnmc_all_r$OUTCOME == "T1D", 1, 0),
          predictor = cnmc_randf_cnmc_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "forestgreen",
          lty = 1)
legend("bottomright",
       legend = c("CNMC -> BDCD (All Metabolites)", "CNMC -> IUSOM (All Metabolites)",
                  "CNMC Cross Validation (All Metabolites)",
                  "CNMC -> BDCD (All Metabolite Ratios)", "CNMC -> IUSOM (All Metabolite Ratios)",
                  "CNMC Cross Validation (All Metabolite Ratios)"),
       col = c("blue", "red", "forestgreen", "blue", "red", "forestgreen"),
       lty = c(2,2,2,1,1,1),
       lwd = 2,
       cex = 0.8)


pROC::roc(response = ifelse(iusom_randf_bdcd_all$OUTCOME == "T1D", 1, 0),
          predictor = iusom_randf_bdcd_all$pred_Case,
          direction = "<",
          plot = TRUE,
          col = "blue",
          lty = 2)
pROC::roc(response = ifelse(iusom_randf_bdcd_all_r$OUTCOME == "T1D", 1, 0),
          predictor = iusom_randf_bdcd_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "blue",
          lty = 1)
pROC::roc(response = ifelse(iusom_randf_cnmc_all$OUTCOME == "T1D", 1, 0),
          predictor = iusom_randf_cnmc_all$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "red",
          lty = 2)
pROC::roc(response = ifelse(iusom_randf_cnmc_all_r$OUTCOME == "T1D", 1, 0),
          predictor = iusom_randf_cnmc_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "red",
          lty = 1)
pROC::roc(response = ifelse(iusom_randf_iusom_all$OUTCOME == "T1D", 1, 0),
          predictor = iusom_randf_iusom_all$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "forestgreen",
          lty = 2)
pROC::roc(response = ifelse(iusom_randf_iusom_all_r$OUTCOME == "T1D", 1, 0),
          predictor = iusom_randf_iusom_all_r$pred_Case,
          direction = "<",
          plot = TRUE,
          add = TRUE,
          col = "forestgreen",
          lty = 1)
legend("bottomright",
       legend = c("IUSOM -> BDCD (All Metabolites)", "IUSOM -> CNMC (All Metabolites)",
                  "IUSOM Cross Validation (All Metabolites)",
                  "IUSOM -> BDCD (All Metabolite Ratios)", "IUSOM -> CNMC (All Metabolite Ratios)",
                  "IUSOM Cross Validation (All Metabolite Ratios)"),
       col = c("blue", "red", "forestgreen", "blue", "red", "forestgreen"),
       lty = c(2,2,2,1,1,1),
       lwd = 2,
       cex = 0.8)


## Figure 3B-3G (Randf) -------------------------------------------------------------------------

# B
randf_matrix_all <- matrix(NA, nrow = 3, ncol = 3)
colnames(randf_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
rownames(randf_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))
randf_matrix_all[1,1] <- workflowsets::rank_results(cnmc_all_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_randf"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_wf_res)
gc()

bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))
randf_matrix_all[2,2] <- workflowsets::rank_results(bdcd_all_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_randf"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_wf_res)
gc()

iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))
randf_matrix_all[3,3] <- workflowsets::rank_results(iusom_all_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_randf"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_wf_res)
gc()

randf_matrix_all[1,2] <- cnmc_randf_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_all[2,1] <- bdcd_randf_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_all[1,3] <- cnmc_randf_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_all[3,1] <- iusom_randf_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_all[2,3] <- bdcd_randf_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_all[3,2] <- iusom_randf_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_randf_matrix_all <- reshape2::melt(randf_matrix_all) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3b <- ggplot(data = melted_randf_matrix_all, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# C
randf_matrix_all_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(randf_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(randf_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))
randf_matrix_all_r[1,1] <- workflowsets::rank_results(cnmc_all_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_randf"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_r_wf_res)
gc()

bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))
randf_matrix_all_r[2,2] <- workflowsets::rank_results(bdcd_all_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_randf"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_r_wf_res)
gc()

iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))
randf_matrix_all_r[3,3] <- workflowsets::rank_results(iusom_all_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_randf"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_r_wf_res)
gc()

randf_matrix_all_r[1,2] <- cnmc_randf_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_all_r[2,1] <- bdcd_randf_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_all_r[1,3] <- cnmc_randf_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_all_r[3,1] <- iusom_randf_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_all_r[2,3] <- bdcd_randf_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_all_r[3,2] <- iusom_randf_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_randf_matrix_all_r <- reshape2::melt(randf_matrix_all_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3c <- ggplot(data = melted_randf_matrix_all_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()





# D
randf_matrix_uni <- matrix(NA, nrow = 3, ncol = 3)
colnames(randf_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
rownames(randf_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_wf_res <- readRDS(file = here("Results", "cnmc_uni_wf_res_final.rds"))
randf_matrix_uni[1,1] <- workflowsets::rank_results(cnmc_uni_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_randf"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_wf_res)
gc()

bdcd_uni_wf_res <- readRDS(file = here("Results", "bdcd_uni_wf_res_final.rds"))
randf_matrix_uni[2,2] <- workflowsets::rank_results(bdcd_uni_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_randf"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_wf_res)
gc()

iusom_uni_wf_res <- readRDS(file = here("Results", "iusom_uni_wf_res_final.rds"))
randf_matrix_uni[3,3] <- workflowsets::rank_results(iusom_uni_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_randf"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_wf_res)
gc()

randf_matrix_uni[1,2] <- cnmc_randf_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_uni[2,1] <- bdcd_randf_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_uni[1,3] <- cnmc_randf_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_uni[3,1] <- iusom_randf_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_uni[2,3] <- bdcd_randf_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_uni[3,2] <- iusom_randf_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_randf_matrix_uni <- reshape2::melt(randf_matrix_uni) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3d <- ggplot(data = melted_randf_matrix_uni, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()




# E
randf_matrix_uni_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(randf_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(randf_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_r_wf_res <- readRDS(file = here("Results", "cnmc_uni_r_wf_res_final.rds"))
randf_matrix_uni_r[1,1] <- workflowsets::rank_results(cnmc_uni_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_randf"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_r_wf_res)
gc()

bdcd_uni_r_wf_res <- readRDS(file = here("Results", "bdcd_uni_r_wf_res_final.rds"))
randf_matrix_uni_r[2,2] <- workflowsets::rank_results(bdcd_uni_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_randf"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_r_wf_res)
gc()

iusom_uni_r_wf_res <- readRDS(file = here("Results", "iusom_uni_r_wf_res_final.rds"))
randf_matrix_uni_r[3,3] <- workflowsets::rank_results(iusom_uni_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_randf"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_r_wf_res)
gc()

randf_matrix_uni_r[1,2] <- cnmc_randf_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_uni_r[2,1] <- bdcd_randf_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_uni_r[1,3] <- cnmc_randf_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_uni_r[3,1] <- iusom_randf_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_uni_r[2,3] <- bdcd_randf_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_uni_r[3,2] <- iusom_randf_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_randf_matrix_uni_r <- reshape2::melt(randf_matrix_uni_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3e <- ggplot(data = melted_randf_matrix_uni_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()








# F
randf_matrix_site <- matrix(NA, nrow = 3, ncol = 3)
colnames(randf_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
rownames(randf_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_wf_res <- readRDS(file = here("Results", "cnmc_site_wf_res_final.rds"))
randf_matrix_site[1,1] <- workflowsets::rank_results(cnmc_site_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_randf"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_wf_res)
gc()

bdcd_site_wf_res <- readRDS(file = here("Results", "bdcd_site_wf_res_final.rds"))
randf_matrix_site[2,2] <- workflowsets::rank_results(bdcd_site_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_randf"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_wf_res)
gc()

iusom_site_wf_res <- readRDS(file = here("Results", "iusom_site_wf_res_final.rds"))
randf_matrix_site[3,3] <- workflowsets::rank_results(iusom_site_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_randf"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_wf_res)
gc()

randf_matrix_site[1,2] <- cnmc_randf_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_site[2,1] <- bdcd_randf_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_site[1,3] <- cnmc_randf_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_site[3,1] <- iusom_randf_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_site[2,3] <- bdcd_randf_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_site[3,2] <- iusom_randf_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_randf_matrix_site <- reshape2::melt(randf_matrix_site) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3f <- ggplot(data = melted_randf_matrix_site, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# G
randf_matrix_site_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(randf_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(randf_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_r_wf_res <- readRDS(file = here("Results", "cnmc_site_r_wf_res_final.rds"))
randf_matrix_site_r[1,1] <- workflowsets::rank_results(cnmc_site_r_wf_res %>% 
                                                         dplyr::filter(wflow_id == "all_randf"),
                                                       rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_r_wf_res)
gc()

bdcd_site_r_wf_res <- readRDS(file = here("Results", "bdcd_site_r_wf_res_final.rds"))
randf_matrix_site_r[2,2] <- workflowsets::rank_results(bdcd_site_r_wf_res %>% 
                                                         dplyr::filter(wflow_id == "all_randf"),
                                                       rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_r_wf_res)
gc()

iusom_site_r_wf_res <- readRDS(file = here("Results", "iusom_site_r_wf_res_final.rds"))
randf_matrix_site_r[3,3] <- workflowsets::rank_results(iusom_site_r_wf_res %>% 
                                                         dplyr::filter(wflow_id == "all_randf"),
                                                       rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_r_wf_res)
gc()

randf_matrix_site_r[1,2] <- cnmc_randf_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_site_r[2,1] <- bdcd_randf_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_site_r[1,3] <- cnmc_randf_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_site_r[3,1] <- iusom_randf_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

randf_matrix_site_r[2,3] <- bdcd_randf_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
randf_matrix_site_r[3,2] <- iusom_randf_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_randf_matrix_site_r <- reshape2::melt(randf_matrix_site_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3g <- ggplot(data = melted_randf_matrix_site_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()

ggpubr::ggarrange(fig3b, fig3c, fig3d, fig3e, fig3f, fig3g, 
                  #labels = c("B", "C", "D", "E", "F", "G"),
                  ncol = 2, nrow = 3, common.legend = TRUE, legend = "right")

## Supplemental Figure (SVM: RBF) -------------------------------------------------------------------------

# B
svmr_matrix_all <- matrix(NA, nrow = 3, ncol = 3)
colnames(svmr_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
rownames(svmr_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))
svmr_matrix_all[1,1] <- workflowsets::rank_results(cnmc_all_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_svmr"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_wf_res)
gc()

bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))
svmr_matrix_all[2,2] <- workflowsets::rank_results(bdcd_all_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_svmr"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_wf_res)
gc()

iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))
svmr_matrix_all[3,3] <- workflowsets::rank_results(iusom_all_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_svmr"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_wf_res)
gc()

svmr_matrix_all[1,2] <- cnmc_svmr_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_all[2,1] <- bdcd_svmr_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_all[1,3] <- cnmc_svmr_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_all[3,1] <- iusom_svmr_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_all[2,3] <- bdcd_svmr_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_all[3,2] <- iusom_svmr_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_svmr_matrix_all <- reshape2::melt(svmr_matrix_all) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3b <- ggplot(data = melted_svmr_matrix_all, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# C
svmr_matrix_all_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(svmr_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(svmr_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))
svmr_matrix_all_r[1,1] <- workflowsets::rank_results(cnmc_all_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_svmr"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_r_wf_res)
gc()

bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))
svmr_matrix_all_r[2,2] <- workflowsets::rank_results(bdcd_all_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_svmr"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_r_wf_res)
gc()

iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))
svmr_matrix_all_r[3,3] <- workflowsets::rank_results(iusom_all_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_svmr"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_r_wf_res)
gc()

svmr_matrix_all_r[1,2] <- cnmc_svmr_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_all_r[2,1] <- bdcd_svmr_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_all_r[1,3] <- cnmc_svmr_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_all_r[3,1] <- iusom_svmr_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_all_r[2,3] <- bdcd_svmr_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_all_r[3,2] <- iusom_svmr_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_svmr_matrix_all_r <- reshape2::melt(svmr_matrix_all_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3c <- ggplot(data = melted_svmr_matrix_all_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()





# D
svmr_matrix_uni <- matrix(NA, nrow = 3, ncol = 3)
colnames(svmr_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
rownames(svmr_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_wf_res <- readRDS(file = here("Results", "cnmc_uni_wf_res_final.rds"))
svmr_matrix_uni[1,1] <- workflowsets::rank_results(cnmc_uni_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_svmr"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_wf_res)
gc()

bdcd_uni_wf_res <- readRDS(file = here("Results", "bdcd_uni_wf_res_final.rds"))
svmr_matrix_uni[2,2] <- workflowsets::rank_results(bdcd_uni_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_svmr"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_wf_res)
gc()

iusom_uni_wf_res <- readRDS(file = here("Results", "iusom_uni_wf_res_final.rds"))
svmr_matrix_uni[3,3] <- workflowsets::rank_results(iusom_uni_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_svmr"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_wf_res)
gc()

svmr_matrix_uni[1,2] <- cnmc_svmr_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_uni[2,1] <- bdcd_svmr_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_uni[1,3] <- cnmc_svmr_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_uni[3,1] <- iusom_svmr_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_uni[2,3] <- bdcd_svmr_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_uni[3,2] <- iusom_svmr_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_svmr_matrix_uni <- reshape2::melt(svmr_matrix_uni) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3d <- ggplot(data = melted_svmr_matrix_uni, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# E
svmr_matrix_uni_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(svmr_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(svmr_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_r_wf_res <- readRDS(file = here("Results", "cnmc_uni_r_wf_res_final.rds"))
svmr_matrix_uni_r[1,1] <- workflowsets::rank_results(cnmc_uni_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_svmr"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_r_wf_res)
gc()

bdcd_uni_r_wf_res <- readRDS(file = here("Results", "bdcd_uni_r_wf_res_final.rds"))
svmr_matrix_uni_r[2,2] <- workflowsets::rank_results(bdcd_uni_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_svmr"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_r_wf_res)
gc()

iusom_uni_r_wf_res <- readRDS(file = here("Results", "iusom_uni_r_wf_res_final.rds"))
svmr_matrix_uni_r[3,3] <- workflowsets::rank_results(iusom_uni_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_svmr"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_r_wf_res)
gc()

svmr_matrix_uni_r[1,2] <- cnmc_svmr_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_uni_r[2,1] <- bdcd_svmr_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_uni_r[1,3] <- cnmc_svmr_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_uni_r[3,1] <- iusom_svmr_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_uni_r[2,3] <- bdcd_svmr_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_uni_r[3,2] <- iusom_svmr_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_svmr_matrix_uni_r <- reshape2::melt(svmr_matrix_uni_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3e <- ggplot(data = melted_svmr_matrix_uni_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()








# F
svmr_matrix_site <- matrix(NA, nrow = 3, ncol = 3)
colnames(svmr_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
rownames(svmr_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_wf_res <- readRDS(file = here("Results", "cnmc_site_wf_res_final.rds"))
svmr_matrix_site[1,1] <- workflowsets::rank_results(cnmc_site_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_svmr"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_wf_res)
gc()

bdcd_site_wf_res <- readRDS(file = here("Results", "bdcd_site_wf_res_final.rds"))
svmr_matrix_site[2,2] <- workflowsets::rank_results(bdcd_site_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_svmr"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_wf_res)
gc()

iusom_site_wf_res <- readRDS(file = here("Results", "iusom_site_wf_res_final.rds"))
svmr_matrix_site[3,3] <- workflowsets::rank_results(iusom_site_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_svmr"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_wf_res)
gc()

svmr_matrix_site[1,2] <- cnmc_svmr_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_site[2,1] <- bdcd_svmr_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_site[1,3] <- cnmc_svmr_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_site[3,1] <- iusom_svmr_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_site[2,3] <- bdcd_svmr_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_site[3,2] <- iusom_svmr_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_svmr_matrix_site <- reshape2::melt(svmr_matrix_site) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3f <- ggplot(data = melted_svmr_matrix_site, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# G
svmr_matrix_site_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(svmr_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(svmr_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_r_wf_res <- readRDS(file = here("Results", "cnmc_site_r_wf_res_final.rds"))
svmr_matrix_site_r[1,1] <- workflowsets::rank_results(cnmc_site_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_svmr"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_r_wf_res)
gc()

bdcd_site_r_wf_res <- readRDS(file = here("Results", "bdcd_site_r_wf_res_final.rds"))
svmr_matrix_site_r[2,2] <- workflowsets::rank_results(bdcd_site_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_svmr"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_r_wf_res)
gc()

iusom_site_r_wf_res <- readRDS(file = here("Results", "iusom_site_r_wf_res_final.rds"))
svmr_matrix_site_r[3,3] <- workflowsets::rank_results(iusom_site_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_svmr"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_r_wf_res)
gc()

svmr_matrix_site_r[1,2] <- cnmc_svmr_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_site_r[2,1] <- bdcd_svmr_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_site_r[1,3] <- cnmc_svmr_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_site_r[3,1] <- iusom_svmr_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

svmr_matrix_site_r[2,3] <- bdcd_svmr_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
svmr_matrix_site_r[3,2] <- iusom_svmr_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_svmr_matrix_site_r <- reshape2::melt(svmr_matrix_site_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3g <- ggplot(data = melted_svmr_matrix_site_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()

ggpubr::ggarrange(fig3b, fig3c, fig3d, fig3e, fig3f, fig3g, 
                  # labels = c("B", "C", "D", "E", "F", "G"),
                  ncol = 2, nrow = 3, common.legend = TRUE, legend = "right")


## Supplemental Figure (btree) -------------------------------------------------------------------------

# B
btree_matrix_all <- matrix(NA, nrow = 3, ncol = 3)
colnames(btree_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
rownames(btree_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))
btree_matrix_all[1,1] <- workflowsets::rank_results(cnmc_all_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_btree"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_wf_res)
gc()

bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))
btree_matrix_all[2,2] <- workflowsets::rank_results(bdcd_all_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_btree"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_wf_res)
gc()

iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))
btree_matrix_all[3,3] <- workflowsets::rank_results(iusom_all_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_btree"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_wf_res)
gc()

btree_matrix_all[1,2] <- cnmc_btree_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_all[2,1] <- bdcd_btree_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_all[1,3] <- cnmc_btree_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_all[3,1] <- iusom_btree_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_all[2,3] <- bdcd_btree_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_all[3,2] <- iusom_btree_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_btree_matrix_all <- reshape2::melt(btree_matrix_all) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3b <- ggplot(data = melted_btree_matrix_all, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# C
btree_matrix_all_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(btree_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(btree_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))
btree_matrix_all_r[1,1] <- workflowsets::rank_results(cnmc_all_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_btree"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_r_wf_res)
gc()

bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))
btree_matrix_all_r[2,2] <- workflowsets::rank_results(bdcd_all_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_btree"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_r_wf_res)
gc()

iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))
btree_matrix_all_r[3,3] <- workflowsets::rank_results(iusom_all_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_btree"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_r_wf_res)
gc()

btree_matrix_all_r[1,2] <- cnmc_btree_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_all_r[2,1] <- bdcd_btree_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_all_r[1,3] <- cnmc_btree_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_all_r[3,1] <- iusom_btree_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_all_r[2,3] <- bdcd_btree_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_all_r[3,2] <- iusom_btree_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_btree_matrix_all_r <- reshape2::melt(btree_matrix_all_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3c <- ggplot(data = melted_btree_matrix_all_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()





# D
btree_matrix_uni <- matrix(NA, nrow = 3, ncol = 3)
colnames(btree_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
rownames(btree_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_wf_res <- readRDS(file = here("Results", "cnmc_uni_wf_res_final.rds"))
btree_matrix_uni[1,1] <- workflowsets::rank_results(cnmc_uni_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_btree"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_wf_res)
gc()

bdcd_uni_wf_res <- readRDS(file = here("Results", "bdcd_uni_wf_res_final.rds"))
btree_matrix_uni[2,2] <- workflowsets::rank_results(bdcd_uni_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_btree"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_wf_res)
gc()

iusom_uni_wf_res <- readRDS(file = here("Results", "iusom_uni_wf_res_final.rds"))
btree_matrix_uni[3,3] <- workflowsets::rank_results(iusom_uni_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_btree"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_wf_res)
gc()

btree_matrix_uni[1,2] <- cnmc_btree_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_uni[2,1] <- bdcd_btree_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_uni[1,3] <- cnmc_btree_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_uni[3,1] <- iusom_btree_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_uni[2,3] <- bdcd_btree_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_uni[3,2] <- iusom_btree_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_btree_matrix_uni <- reshape2::melt(btree_matrix_uni) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3d <- ggplot(data = melted_btree_matrix_uni, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# E
btree_matrix_uni_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(btree_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(btree_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_r_wf_res <- readRDS(file = here("Results", "cnmc_uni_r_wf_res_final.rds"))
btree_matrix_uni_r[1,1] <- workflowsets::rank_results(cnmc_uni_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_btree"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_r_wf_res)
gc()

bdcd_uni_r_wf_res <- readRDS(file = here("Results", "bdcd_uni_r_wf_res_final.rds"))
btree_matrix_uni_r[2,2] <- workflowsets::rank_results(bdcd_uni_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_btree"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_r_wf_res)
gc()

iusom_uni_r_wf_res <- readRDS(file = here("Results", "iusom_uni_r_wf_res_final.rds"))
btree_matrix_uni_r[3,3] <- workflowsets::rank_results(iusom_uni_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_btree"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_r_wf_res)
gc()

btree_matrix_uni_r[1,2] <- cnmc_btree_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_uni_r[2,1] <- bdcd_btree_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_uni_r[1,3] <- cnmc_btree_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_uni_r[3,1] <- iusom_btree_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_uni_r[2,3] <- bdcd_btree_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_uni_r[3,2] <- iusom_btree_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_btree_matrix_uni_r <- reshape2::melt(btree_matrix_uni_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3e <- ggplot(data = melted_btree_matrix_uni_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()








# F
btree_matrix_site <- matrix(NA, nrow = 3, ncol = 3)
colnames(btree_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
rownames(btree_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_wf_res <- readRDS(file = here("Results", "cnmc_site_wf_res_final.rds"))
btree_matrix_site[1,1] <- workflowsets::rank_results(cnmc_site_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_btree"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_wf_res)
gc()

bdcd_site_wf_res <- readRDS(file = here("Results", "bdcd_site_wf_res_final.rds"))
btree_matrix_site[2,2] <- workflowsets::rank_results(bdcd_site_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_btree"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_wf_res)
gc()

iusom_site_wf_res <- readRDS(file = here("Results", "iusom_site_wf_res_final.rds"))
btree_matrix_site[3,3] <- workflowsets::rank_results(iusom_site_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_btree"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_wf_res)
gc()

btree_matrix_site[1,2] <- cnmc_btree_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_site[2,1] <- bdcd_btree_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_site[1,3] <- cnmc_btree_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_site[3,1] <- iusom_btree_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_site[2,3] <- bdcd_btree_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_site[3,2] <- iusom_btree_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_btree_matrix_site <- reshape2::melt(btree_matrix_site) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3f <- ggplot(data = melted_btree_matrix_site, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# G
btree_matrix_site_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(btree_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(btree_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_r_wf_res <- readRDS(file = here("Results", "cnmc_site_r_wf_res_final.rds"))
btree_matrix_site_r[1,1] <- workflowsets::rank_results(cnmc_site_r_wf_res %>% 
                                                         dplyr::filter(wflow_id == "all_btree"),
                                                       rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_r_wf_res)
gc()

bdcd_site_r_wf_res <- readRDS(file = here("Results", "bdcd_site_r_wf_res_final.rds"))
btree_matrix_site_r[2,2] <- workflowsets::rank_results(bdcd_site_r_wf_res %>% 
                                                         dplyr::filter(wflow_id == "all_btree"),
                                                       rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_r_wf_res)
gc()

iusom_site_r_wf_res <- readRDS(file = here("Results", "iusom_site_r_wf_res_final.rds"))
btree_matrix_site_r[3,3] <- workflowsets::rank_results(iusom_site_r_wf_res %>% 
                                                         dplyr::filter(wflow_id == "all_btree"),
                                                       rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_r_wf_res)
gc()

btree_matrix_site_r[1,2] <- cnmc_btree_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_site_r[2,1] <- bdcd_btree_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_site_r[1,3] <- cnmc_btree_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_site_r[3,1] <- iusom_btree_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

btree_matrix_site_r[2,3] <- bdcd_btree_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
btree_matrix_site_r[3,2] <- iusom_btree_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_btree_matrix_site_r <- reshape2::melt(btree_matrix_site_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3g <- ggplot(data = melted_btree_matrix_site_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()

ggpubr::ggarrange(fig3b, fig3c, fig3d, fig3e, fig3f, fig3g, 
                  #labels = c("B", "C", "D", "E", "F", "G"),
                  ncol = 2, nrow = 3, common.legend = TRUE, legend = "right")

## Supplemental Figure (mars) -------------------------------------------------------------------------

# B
mars_matrix_all <- matrix(NA, nrow = 3, ncol = 3)
colnames(mars_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
rownames(mars_matrix_all) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))
mars_matrix_all[1,1] <- workflowsets::rank_results(cnmc_all_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_mars"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_wf_res)
gc()

bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))
mars_matrix_all[2,2] <- workflowsets::rank_results(bdcd_all_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_mars"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_wf_res)
gc()

iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))
mars_matrix_all[3,3] <- workflowsets::rank_results(iusom_all_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_mars"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_wf_res)
gc()

mars_matrix_all[1,2] <- cnmc_mars_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_all[2,1] <- bdcd_mars_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_all[1,3] <- cnmc_mars_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_all[3,1] <- iusom_mars_cnmc_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_all[2,3] <- bdcd_mars_iusom_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_all[3,2] <- iusom_mars_bdcd_all_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_mars_matrix_all <- reshape2::melt(mars_matrix_all) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3b <- ggplot(data = melted_mars_matrix_all, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# C
mars_matrix_all_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(mars_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(mars_matrix_all_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))
mars_matrix_all_r[1,1] <- workflowsets::rank_results(cnmc_all_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_mars"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_all_r_wf_res)
gc()

bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))
mars_matrix_all_r[2,2] <- workflowsets::rank_results(bdcd_all_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_mars"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_all_r_wf_res)
gc()

iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))
mars_matrix_all_r[3,3] <- workflowsets::rank_results(iusom_all_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_mars"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_all_r_wf_res)
gc()

mars_matrix_all_r[1,2] <- cnmc_mars_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_all_r[2,1] <- bdcd_mars_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_all_r[1,3] <- cnmc_mars_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_all_r[3,1] <- iusom_mars_cnmc_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_all_r[2,3] <- bdcd_mars_iusom_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_all_r[3,2] <- iusom_mars_bdcd_all_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_mars_matrix_all_r <- reshape2::melt(mars_matrix_all_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3c <- ggplot(data = melted_mars_matrix_all_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()





# D
mars_matrix_uni <- matrix(NA, nrow = 3, ncol = 3)
colnames(mars_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
rownames(mars_matrix_uni) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_wf_res <- readRDS(file = here("Results", "cnmc_uni_wf_res_final.rds"))
mars_matrix_uni[1,1] <- workflowsets::rank_results(cnmc_uni_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_mars"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_wf_res)
gc()

bdcd_uni_wf_res <- readRDS(file = here("Results", "bdcd_uni_wf_res_final.rds"))
mars_matrix_uni[2,2] <- workflowsets::rank_results(bdcd_uni_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_mars"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_wf_res)
gc()

iusom_uni_wf_res <- readRDS(file = here("Results", "iusom_uni_wf_res_final.rds"))
mars_matrix_uni[3,3] <- workflowsets::rank_results(iusom_uni_wf_res %>% 
                                                     dplyr::filter(wflow_id == "all_mars"),
                                                   rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_wf_res)
gc()

mars_matrix_uni[1,2] <- cnmc_mars_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_uni[2,1] <- bdcd_mars_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_uni[1,3] <- cnmc_mars_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_uni[3,1] <- iusom_mars_cnmc_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_uni[2,3] <- bdcd_mars_iusom_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_uni[3,2] <- iusom_mars_bdcd_uni_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_mars_matrix_uni <- reshape2::melt(mars_matrix_uni) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3d <- ggplot(data = melted_mars_matrix_uni, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# E
mars_matrix_uni_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(mars_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(mars_matrix_uni_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_uni_r_wf_res <- readRDS(file = here("Results", "cnmc_uni_r_wf_res_final.rds"))
mars_matrix_uni_r[1,1] <- workflowsets::rank_results(cnmc_uni_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_mars"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_uni_r_wf_res)
gc()

bdcd_uni_r_wf_res <- readRDS(file = here("Results", "bdcd_uni_r_wf_res_final.rds"))
mars_matrix_uni_r[2,2] <- workflowsets::rank_results(bdcd_uni_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_mars"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_uni_r_wf_res)
gc()

iusom_uni_r_wf_res <- readRDS(file = here("Results", "iusom_uni_r_wf_res_final.rds"))
mars_matrix_uni_r[3,3] <- workflowsets::rank_results(iusom_uni_r_wf_res %>% 
                                                       dplyr::filter(wflow_id == "all_mars"),
                                                     rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_uni_r_wf_res)
gc()

mars_matrix_uni_r[1,2] <- cnmc_mars_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_uni_r[2,1] <- bdcd_mars_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_uni_r[1,3] <- cnmc_mars_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_uni_r[3,1] <- iusom_mars_cnmc_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_uni_r[2,3] <- bdcd_mars_iusom_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_uni_r[3,2] <- iusom_mars_bdcd_uni_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_mars_matrix_uni_r <- reshape2::melt(mars_matrix_uni_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3e <- ggplot(data = melted_mars_matrix_uni_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()








# F
mars_matrix_site <- matrix(NA, nrow = 3, ncol = 3)
colnames(mars_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
rownames(mars_matrix_site) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_wf_res <- readRDS(file = here("Results", "cnmc_site_wf_res_final.rds"))
mars_matrix_site[1,1] <- workflowsets::rank_results(cnmc_site_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_mars"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_wf_res)
gc()

bdcd_site_wf_res <- readRDS(file = here("Results", "bdcd_site_wf_res_final.rds"))
mars_matrix_site[2,2] <- workflowsets::rank_results(bdcd_site_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_mars"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_wf_res)
gc()

iusom_site_wf_res <- readRDS(file = here("Results", "iusom_site_wf_res_final.rds"))
mars_matrix_site[3,3] <- workflowsets::rank_results(iusom_site_wf_res %>% 
                                                      dplyr::filter(wflow_id == "all_mars"),
                                                    rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_wf_res)
gc()

mars_matrix_site[1,2] <- cnmc_mars_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_site[2,1] <- bdcd_mars_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_site[1,3] <- cnmc_mars_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_site[3,1] <- iusom_mars_cnmc_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_site[2,3] <- bdcd_mars_iusom_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_site[3,2] <- iusom_mars_bdcd_site_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_mars_matrix_site <- reshape2::melt(mars_matrix_site) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3f <- ggplot(data = melted_mars_matrix_site, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()



# G
mars_matrix_site_r <- matrix(NA, nrow = 3, ncol = 3)
colnames(mars_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
rownames(mars_matrix_site_r) <- c("CNMC", "BDCD", "IUSOM")
cnmc_site_r_wf_res <- readRDS(file = here("Results", "cnmc_site_r_wf_res_final.rds"))
mars_matrix_site_r[1,1] <- workflowsets::rank_results(cnmc_site_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_mars"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(cnmc_site_r_wf_res)
gc()

bdcd_site_r_wf_res <- readRDS(file = here("Results", "bdcd_site_r_wf_res_final.rds"))
mars_matrix_site_r[2,2] <- workflowsets::rank_results(bdcd_site_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_mars"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(bdcd_site_r_wf_res)
gc()

iusom_site_r_wf_res <- readRDS(file = here("Results", "iusom_site_r_wf_res_final.rds"))
mars_matrix_site_r[3,3] <- workflowsets::rank_results(iusom_site_r_wf_res %>% 
                                                        dplyr::filter(wflow_id == "all_mars"),
                                                      rank_metric = "roc_auc") %>% 
  dplyr::filter(.metric == "roc_auc") %>%
  dplyr::slice_head(n = 1) %>%
  .$mean
rm(iusom_site_r_wf_res)
gc()

mars_matrix_site_r[1,2] <- cnmc_mars_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_site_r[2,1] <- bdcd_mars_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_site_r[1,3] <- cnmc_mars_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_site_r[3,1] <- iusom_mars_cnmc_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

mars_matrix_site_r[2,3] <- bdcd_mars_iusom_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
mars_matrix_site_r[3,2] <- iusom_mars_bdcd_site_r_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


melted_mars_matrix_site_r <- reshape2::melt(mars_matrix_site_r) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = c("CNMC", "BDCD",  "IUSOM")),
                Var2 = factor(Var2, levels = c("CNMC", "BDCD",  "IUSOM"))) %>%
  dplyr::rename(AUC = value)

fig3g <- ggplot(data = melted_mars_matrix_site_r, aes(x = Var2, y = Var1, fill = AUC)) + geom_tile() +
  geom_text(aes(Var2, Var1, label = round(AUC,3)), color = "white", size = 6) + xlab("Testing Set") +
  ylab("Training Set") + theme_bw()

ggpubr::ggarrange(fig3b, fig3c, fig3d, fig3e, fig3f, fig3g, 
                  # labels = c("B", "C", "D", "E", "F", "G"),
                  ncol = 2, nrow = 3, common.legend = TRUE, legend = "right")


# Figure 3H  ------------------------------------------------------------

bdcd_all_wf_res <- readRDS(file = here("Results", "bdcd_all_wf_res_final.rds"))

# Extract best of each model
best_randf_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_all <- bdcd_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_all) %>%
  parsnip::fit(data = medn_bdcd_nometa)

randf_bdcd_all_vip <- fitted_randf_bdcd_all %>%
  workflows::extract_fit_parsnip() %>%
  vip::vi(scale = TRUE) %>% 
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::mutate(Dataset = "BDCD")
randf_bdcd_all_vip_t10 <- randf_bdcd_all_vip %>%
  dplyr::slice_head(n = 10) %>%
  .$Variable

rm(bdcd_all_wf_res, best_randf_bdcd_all, fitted_randf_bdcd_all)

cnmc_all_wf_res <- readRDS(file = here("Results", "cnmc_all_wf_res_final.rds"))

# Extract best of each model
best_randf_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_all <- cnmc_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_all) %>%
  parsnip::fit(data = medn_cnmc_nometa)

randf_cnmc_all_vip <- fitted_randf_cnmc_all %>%
  workflows::extract_fit_parsnip() %>%
  vip::vi(scale = TRUE) %>% 
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::mutate(Dataset = "CNMC")
randf_cnmc_all_vip_t10 <- randf_cnmc_all_vip %>%
  dplyr::slice_head(n = 10) %>%
  .$Variable

rm(cnmc_all_wf_res, best_randf_cnmc_all, fitted_randf_cnmc_all)

iusom_all_wf_res <- readRDS(file = here("Results", "iusom_all_wf_res_final.rds"))

# Extract best of each model
best_randf_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_all <- iusom_all_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_all) %>%
  parsnip::fit(data = medn_iusom_nometa)

randf_iusom_all_vip <- fitted_randf_iusom_all %>%
  workflows::extract_fit_parsnip() %>%
  vip::vi(scale = TRUE) %>% 
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::mutate(Dataset = "IUSOM")
randf_iusom_all_vip_t10 <- randf_iusom_all_vip %>%
  dplyr::slice_head(n = 10) %>%
  .$Variable

rm(iusom_all_wf_res, best_randf_iusom_all, fitted_randf_iusom_all)

uni_t10 <- unique(c(randf_bdcd_all_vip_t10, 
                    randf_cnmc_all_vip_t10, 
                    randf_iusom_all_vip_t10))
temp <- readxl::read_excel(path = "//PNL/Projects/BetaMarker/AIML_Supplement/Urine_metabolomics/T1D_Urine_MedNormalized.xlsx",
                           col_names = FALSE,
                           sheet = "BDCD")
temp <- temp %>%
  t() %>%
  data.frame() %>%
  setNames(.[1,]) %>%
  dplyr::slice(-1) %>%
  dplyr::mutate(dplyr::across(`2,3-dihydroxybutanoic acid*`:`xylitol`, as.numeric))
tempnames <- data.frame(mol = colnames(temp)) %>%
  dplyr::mutate(Variable = make.names(mol)) %>%
  dplyr::filter(Variable %in% uni_t10) %>%
  dplyr::arrange(mol)
rm(temp)


fig3f_mat <- matrix(NA, nrow = 3, ncol = length(uni_t10))
colnames(fig3f_mat) <- tempnames$mol
rownames(fig3f_mat) <- c("IUSOM", "CNMC", "BDCD")
fig3f_mat[1,] <- randf_iusom_all_vip %>% 
  dplyr::filter(Variable %in% uni_t10) %>%
  dplyr::left_join(tempnames, by = "Variable") %>%
  dplyr::arrange(mol) %>% .$Importance 
fig3f_mat[2,] <- randf_cnmc_all_vip %>% 
  dplyr::filter(Variable %in% uni_t10) %>% 
  dplyr::left_join(tempnames, by = "Variable") %>%
  dplyr::arrange(mol) %>% .$Importance 
fig3f_mat[3,] <- randf_bdcd_all_vip %>% 
  dplyr::filter(Variable %in% uni_t10) %>% 
  dplyr::left_join(tempnames, by = "Variable") %>%
  dplyr::arrange(mol) %>% .$Importance 

fig3f_mat <- reshape2::melt(fig3f_mat) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = rev(c("IUSOM", "CNMC", "BDCD"))),
                Var2 = factor(Var2, levels = tempnames$mol),
                value = value/100) %>%
  dplyr::rename(Importance = value) %>%
  dplyr::group_by(Var1) %>%
  dplyr::arrange(Importance) %>%
  dplyr::mutate(Var2 = factor(Var2, levels = unique(.$Var2)))

selmols <- lmer_sel_intp
outcol <- ifelse(make.names(unique(fig3f_mat$Var2)) %in% selmols,"red", "black")

ggplot(data = fig3f_mat, aes(x = Var2, y = Var1, fill = Importance)) + geom_tile() + coord_flip() +
  geom_text(aes(Var2, Var1, label = round(Importance,3)), color = "white", size = 3) + xlab("") +
  ylab("") + theme_bw() + theme(axis.text.y = element_text(color = outcol))



# Figure 3I  -------------------------------------------------------------------------

bdcd_all_r_wf_res <- readRDS(file = here("Results", "bdcd_all_r_wf_res_final.rds"))

# Extract best of each model
best_randf_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_bdcd_all_r <- bdcd_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_bdcd_all_r) %>%
  parsnip::fit(data = medn_bdcd_r_nometa)

randf_bdcd_all_r_vip <- fitted_randf_bdcd_all_r %>%
  workflows::extract_fit_parsnip() %>%
  vip::vi(scale = TRUE) %>% 
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::mutate(Dataset = "BDCD")
randf_bdcd_all_r_vip_t10 <- randf_bdcd_all_r_vip %>%
  dplyr::slice_head(n = 10) %>%
  .$Variable

rm(bdcd_all_r_wf_res, best_randf_bdcd_all_r, fitted_randf_bdcd_all_r)

cnmc_all_r_wf_res <- readRDS(file = here("Results", "cnmc_all_r_wf_res_final.rds"))

# Extract best of each model
best_randf_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_cnmc_all_r <- cnmc_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_cnmc_all_r) %>%
  parsnip::fit(data = medn_cnmc_r_nometa)

randf_cnmc_all_r_vip <- fitted_randf_cnmc_all_r %>%
  workflows::extract_fit_parsnip() %>%
  vip::vi(scale = TRUE) %>% 
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::mutate(Dataset = "CNMC")
randf_cnmc_all_r_vip_t10 <- randf_cnmc_all_r_vip %>%
  dplyr::slice_head(n = 10) %>%
  .$Variable

rm(cnmc_all_r_wf_res, best_randf_cnmc_all_r, fitted_randf_cnmc_all_r)

iusom_all_r_wf_res <- readRDS(file = here("Results", "iusom_all_r_wf_res_final.rds"))

# Extract best of each model
best_randf_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow_set_result(id = "all_randf") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_randf_iusom_all_r <- iusom_all_r_wf_res %>%
  workflowsets::extract_workflow(id = "all_randf") %>%
  tune::finalize_workflow(best_randf_iusom_all_r) %>%
  parsnip::fit(data = medn_iusom_r_nometa)

randf_iusom_all_r_vip <- fitted_randf_iusom_all_r %>%
  workflows::extract_fit_parsnip() %>%
  vip::vi(scale = TRUE) %>% 
  dplyr::arrange(dplyr::desc(Importance)) %>%
  dplyr::mutate(Dataset = "IUSOM")
randf_iusom_all_r_vip_t10 <- randf_iusom_all_r_vip %>%
  dplyr::slice_head(n = 10) %>%
  .$Variable

rm(iusom_all_r_wf_res, best_randf_iusom_all_r, fitted_randf_iusom_all_r)

uni_t10 <- unique(c(randf_bdcd_all_r_vip_t10, 
                    randf_cnmc_all_r_vip_t10, 
                    randf_iusom_all_r_vip_t10))
temp <- readxl::read_excel(path = "//PNL/Projects/BetaMarker/AIML_Supplement/Urine_metabolomics/T1D_Urine_MedNormalized.xlsx",
                           col_names = FALSE,
                           sheet = "BDCD")
temp <- temp %>%
  t() %>%
  data.frame() %>%
  setNames(.[1,]) %>%
  dplyr::slice(-1) %>%
  dplyr::mutate(dplyr::across(`2,3-dihydroxybutanoic acid*`:`xylitol`, as.numeric))

temp_r <- temp
tempnames <- names(temp_r)
ogcolnum  <- ncol(temp_r)
for(i in 6:(ogcolnum - 1)){
  for(j in (i+1):ogcolnum){
    temp_r[[paste0(tempnames[i], "_", tempnames[j])]] <- 
      temp_r[[tempnames[i]]] - temp_r[[tempnames[j]]]
  }
}
temp_r <- temp_r %>% dplyr::select(-(`2,3-dihydroxybutanoic acid*`:`xylitol`))
rm(i, j, ogcolnum, tempnames, temp)

tempnames <- data.frame(mol = colnames(temp_r)) %>%
  dplyr::mutate(Variable = make.names(mol)) %>%
  dplyr::filter(Variable %in% uni_t10) %>%
  dplyr::mutate(mol = gsub("\\*", "", mol)) %>%
  dplyr::arrange(mol)



fig3g_mat <- matrix(NA, nrow = 3, ncol = length(uni_t10))
colnames(fig3g_mat) <- tempnames$mol
rownames(fig3g_mat) <- c("IUSOM", "CNMC", "BDCD")
fig3g_mat[1,] <- randf_iusom_all_r_vip %>% 
  dplyr::filter(Variable %in% uni_t10) %>%
  dplyr::left_join(tempnames, by = "Variable") %>%
  dplyr::arrange(mol) %>% .$Importance 
fig3g_mat[2,] <- randf_cnmc_all_r_vip %>% 
  dplyr::filter(Variable %in% uni_t10) %>% 
  dplyr::left_join(tempnames, by = "Variable") %>%
  dplyr::arrange(mol) %>% .$Importance 
fig3g_mat[3,] <- randf_bdcd_all_r_vip %>% 
  dplyr::filter(Variable %in% uni_t10) %>% 
  dplyr::left_join(tempnames, by = "Variable") %>%
  dplyr::arrange(mol) %>% .$Importance 

fig3g_mat <- reshape2::melt(fig3g_mat) %>%
  dplyr::mutate(Var1 = factor(Var1, levels = rev(c("IUSOM", "CNMC", "BDCD"))),
                Var2 = factor(Var2, levels = tempnames$mol),
                value = value/100) %>%
  dplyr::rename(Importance = value) %>%
  dplyr::group_by(Var1) %>%
  dplyr::arrange(Importance) %>%
  dplyr::mutate(Var2 = factor(Var2, levels = unique(.$Var2)))




outcol <- ifelse(make.names(unique(fig3g_mat$Var2)) %in% lmer_r_sel_intp,"red", "black")

ggplot(data = fig3g_mat, aes(x = Var2, y = Var1, fill = Importance)) + geom_tile() + coord_flip() +
  geom_text(aes(Var2, Var1, label = round(Importance,3)), color = "white", size = 3) + xlab("") +
  ylab("") + theme_bw() + theme(axis.text.y = element_text(color = outcol))

### -------------------------------------------------------------------------



## AUC Comparisons (Ratio vs Not; randf) ------------------------------------------

# Kolmogorov-Smirnov test and shapiro-wilks test?
temp <- as.vector(randf_matrix_all_r - randf_matrix_all)
shapiro.test(temp) # pvalue = 0.4319
ks.test(temp, "pnorm", mean(temp), sd(temp)) # pvalue = 0.9218
# Both tests fail to reject normality null. 
# However, sample sizes are very small and tests are known to be underpowered. 
# So lets  apply a wilcoxon signed rank test and check for robustness
# of results based on a paired t-test.
wilcox.test(as.vector(randf_matrix_all_r), as.vector(randf_matrix_all), paired = TRUE) # pvalue = 0.08006
t.test(as.vector(randf_matrix_all_r), as.vector(randf_matrix_all), paired = TRUE) # pvalue = 0.0726

# Ratio vs not (Uni)
wilcox.test(as.vector(randf_matrix_uni_r), as.vector(randf_matrix_uni), paired = TRUE) # pvalue = 0.07593
t.test(as.vector(randf_matrix_uni_r), as.vector(randf_matrix_uni), paired = TRUE) # pvalue = 0.09559

# Ratio vs not (Site)
wilcox.test(as.vector(randf_matrix_site_r), as.vector(randf_matrix_site), paired = TRUE) # pvalue = 0.07593
t.test(as.vector(randf_matrix_site_r), as.vector(randf_matrix_site), paired = TRUE) # pvalue = 0.09321

rm(temp)

## AUC Comparisons (Ratio vs Not; svmr) ------------------------------------------

# Kolmogorov-Smirnov test and shapiro-wilks test?
temp <- as.vector(svmr_matrix_all_r - svmr_matrix_all)
shapiro.test(temp) # pvalue = 0.4319
ks.test(temp, "pnorm", mean(temp), sd(temp)) # pvalue = 0.9218
# Both tests fail to reject normality null. 
# However, sample sizes are very small and tests are known to be underpowered. 
# So lets  apply a wilcoxon signed rank test and check for robustness
# of results based on a paired t-test.
wilcox.test(as.vector(svmr_matrix_all_r), as.vector(svmr_matrix_all), paired = TRUE) # p = 0.07422
t.test(as.vector(svmr_matrix_all_r), as.vector(svmr_matrix_all), paired = TRUE) # p = 0.03803

# Ratio vs not (Uni)
wilcox.test(as.vector(svmr_matrix_uni_r), as.vector(svmr_matrix_uni), paired = TRUE) # p = 0.3135
t.test(as.vector(svmr_matrix_uni_r), as.vector(svmr_matrix_uni), paired = TRUE) # p = 0.38

# Ratio vs not (Site)
wilcox.test(as.vector(svmr_matrix_site_r), as.vector(svmr_matrix_site), paired = TRUE) # p = 0.09766
t.test(as.vector(svmr_matrix_site_r), as.vector(svmr_matrix_site), paired = TRUE) # p = 0.07425

rm(temp)



## AUC Comparisons (Ratio vs Not; btree) ------------------------------------------

# Kolmogorov-Smirnov test and shapiro-wilks test?
temp <- as.vector(btree_matrix_all_r - btree_matrix_all)
shapiro.test(temp) # pvalue = 0.4319
ks.test(temp, "pnorm", mean(temp), sd(temp)) # pvalue = 0.9218
# Both tests fail to reject normality null. 
# However, sample sizes are very small and tests are known to be underpowered. 
# So lets  apply a wilcoxon signed rank test and check for robustness
# of results based on a paired t-test.
wilcox.test(as.vector(btree_matrix_all_r), as.vector(btree_matrix_all), paired = TRUE) # pvalue = 0.3525
t.test(as.vector(btree_matrix_all_r), as.vector(btree_matrix_all), paired = TRUE) # pvalue = 0.279

# Ratio vs not (Uni)
wilcox.test(as.vector(btree_matrix_uni_r), as.vector(btree_matrix_uni), paired = TRUE) # pvalue = 0.3525
t.test(as.vector(btree_matrix_uni_r), as.vector(btree_matrix_uni), paired = TRUE) # pvalue = 0.3184

# Ratio vs not (Site)
wilcox.test(as.vector(btree_matrix_site_r), as.vector(btree_matrix_site), paired = TRUE) # pvalue = 0.3525
t.test(as.vector(btree_matrix_site_r), as.vector(btree_matrix_site), paired = TRUE) # pvalue = 0.3671

rm(temp)

## AUC Comparisons (Ratio vs Not; mars) ------------------------------------------

# Kolmogorov-Smirnov test and shapiro-wilks test?
temp <- as.vector(mars_matrix_all_r - mars_matrix_all)
shapiro.test(temp) # pvalue = 0.4319
ks.test(temp, "pnorm", mean(temp), sd(temp)) # pvalue = 0.9218
# Both tests fail to reject normality null. 
# However, sample sizes are very small and tests are known to be underpowered. 
# So lets  apply a wilcoxon signed rank test and check for robustness
# of results based on a paired t-test.
wilcox.test(as.vector(mars_matrix_all_r), as.vector(mars_matrix_all), paired = TRUE) # p = 0.8336
t.test(as.vector(mars_matrix_all_r), as.vector(mars_matrix_all), paired = TRUE) # p = 0.9809

# Ratio vs not (Uni)
wilcox.test(as.vector(mars_matrix_uni_r), as.vector(mars_matrix_uni), paired = TRUE) # p = 1
t.test(as.vector(mars_matrix_uni_r), as.vector(mars_matrix_uni), paired = TRUE) # p = 0.7978

# Ratio vs not (Site)
wilcox.test(as.vector(mars_matrix_site_r), as.vector(mars_matrix_site), paired = TRUE) # p = 0.2031
t.test(as.vector(mars_matrix_site_r), as.vector(mars_matrix_site), paired = TRUE) # p = 0.1716

rm(temp)


## AUC Comparisons (All v Uni v Site; randf) -------------------------------

# Omnibus test for any differences all vs uni, all vs site, uni vs site (no ratios)
tempdat <- data.frame(auc = c(as.vector(randf_matrix_all), as.vector(randf_matrix_uni),
                              as.vector(randf_matrix_site)),
                      comparison = rep(1:length(as.vector(randf_matrix_all)), times = 3),
                      dataset = c(rep("All", length(as.vector(randf_matrix_all))),
                                  rep("Uni", length(as.vector(randf_matrix_uni))),
                                  rep("Site", length(as.vector(randf_matrix_site))))) %>%
  dplyr::mutate(dataset = factor(dataset, levels = c("All", "Uni", "Site")))
tempdat %>% rstatix::friedman_test(auc ~ dataset | comparison) # p-value = 0.291
kruskal.test(auc~dataset, data = tempdat) # p-value = 0.8558
anova(lm(auc~dataset, data = tempdat)) # p-value = 0.9475

rm(tempdat)

# Omnibus test for any differences all vs uni, all vs site, uni vs site (ratios)
tempdat <- data.frame(auc = c(as.vector(randf_matrix_all_r), as.vector(randf_matrix_uni_r),
                              as.vector(randf_matrix_site_r)),
                      comparison = rep(1:length(as.vector(randf_matrix_all_r)), times = 3),
                      dataset = c(rep("All", length(as.vector(randf_matrix_all_r))),
                                  rep("Uni", length(as.vector(randf_matrix_uni_r))),
                                  rep("Site", length(as.vector(randf_matrix_site_r))))) %>%
  dplyr::mutate(dataset = factor(dataset, levels = c("All", "Uni", "Site")))
tempdat %>% rstatix::friedman_test(auc ~ dataset | comparison) # p-value = 0.115
kruskal.test(auc~dataset, data = tempdat) # p-value = 0.7839
anova(lm(auc~dataset, data = tempdat)) # p-value = 0.8812

rm(tempdat)

# Pairwise tests
# All vs Uni (no ratio)
wilcox.test(as.vector(randf_matrix_all), as.vector(randf_matrix_uni), paired = TRUE) # p = 0.2719
t.test(as.vector(randf_matrix_all), as.vector(randf_matrix_uni), paired = TRUE) # p = 0.2494

# All vs Site (no ratio)
wilcox.test(as.vector(randf_matrix_all), as.vector(randf_matrix_site), paired = TRUE) # p = 0.4412
t.test(as.vector(randf_matrix_all), as.vector(randf_matrix_site), paired = TRUE) # p = 0.9755

# Uni vs Site (no ratio)
wilcox.test(as.vector(randf_matrix_uni), as.vector(randf_matrix_site), paired = TRUE) # p = 0.4469
t.test(as.vector(randf_matrix_uni), as.vector(randf_matrix_site), paired = TRUE) # p = 0.4227

# All vs Uni (ratio)
wilcox.test(as.vector(randf_matrix_all_r), as.vector(randf_matrix_uni_r), paired = TRUE) # p = 0.2476
t.test(as.vector(randf_matrix_all_r), as.vector(randf_matrix_uni_r), paired = TRUE) # p = 0.1664

# All vs Site (ratio)
wilcox.test(as.vector(randf_matrix_all_r), as.vector(randf_matrix_site_r), paired = TRUE) # p = 0.1411
t.test(as.vector(randf_matrix_all_r), as.vector(randf_matrix_site_r), paired = TRUE) # p = 0.07315

# Uni vs Site (ratio)
wilcox.test(as.vector(randf_matrix_uni_r), as.vector(randf_matrix_site_r), paired = TRUE) # p = 0.05917
t.test(as.vector(randf_matrix_uni_r), as.vector(randf_matrix_site_r), paired = TRUE) # p = 0.06406



### -------------------------------------------------------------------------

### Baseline D-glucose model ------------------------------------------------

mod_logreg <- parsnip::logistic_reg() %>%
  parsnip::set_engine("glm") %>%
  parsnip::set_mode("classification")

## BDCD --------------------------------------------------------------------

train_dat <- medn_bdcd_nometa %>% 
  dplyr::select(OUTCOME, D.glucose)

train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors())

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(logreg = mod_logreg)
)
wfid_names <- train_wfs$wflow_id


ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
bdcd_baseline <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl)
gc()

# Extract best of each model
best_logreg_bdcd_bsln <- bdcd_baseline %>%
  workflowsets::extract_workflow_set_result(id = "all_logreg") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_logreg_bdcd_bsln <- bdcd_baseline %>%
  workflowsets::extract_workflow(id = "all_logreg") %>%
  tune::finalize_workflow(bdcd_baseline) %>%
  parsnip::fit(data = medn_bdcd_nometa)

## Predict test data and evaluate performance

# BDCD
bdcd_logreg_bdcd_bsln_mets <- workflowsets::rank_results(bdcd_baseline %>% 
                                                           dplyr::filter(wflow_id == "all_logreg"),
                                                         rank_metric = "roc_auc") %>%
  dplyr::select(.metric, mean) %>%
  dplyr::rename(.estimate = mean) %>%
  dplyr::mutate(.estimator = "binary") %>%
  dplyr::relocate(.metric, .estimator, .estimate)
bdcd_logreg_bdcd_bsln_mets

# CNMC (non-paired)
bdcd_logreg_cnmc_bsln <- predict(fitted_logreg_bdcd_bsln, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_logreg_bdcd_bsln, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_logreg_cnmc_bsln_mets <- bdcd_logreg_cnmc_bsln %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_logreg_cnmc_bsln_mets

# IUSOM
bdcd_logreg_iusom_bsln <- predict(fitted_logreg_bdcd_bsln, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_logreg_bdcd_bsln, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
bdcd_logreg_iusom_bsln_mets <- bdcd_logreg_iusom_bsln %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
bdcd_logreg_iusom_bsln_mets

rm(best_logreg_bdcd_bsln,
   fitted_logreg_bdcd_bsln,
   bdcd_baseline)
gc()


## CNMC --------------------------------------------------------------------

train_dat <- medn_cnmc_nometa %>% 
  dplyr::select(OUTCOME, D.glucose)

train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors())

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(logreg = mod_logreg)
)
wfid_names <- train_wfs$wflow_id


ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
cnmc_baseline <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl)
gc()

# Extract best of each model
best_logreg_cnmc_bsln <- cnmc_baseline %>%
  workflowsets::extract_workflow_set_result(id = "all_logreg") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
fitted_logreg_cnmc_bsln <- cnmc_baseline %>%
  workflowsets::extract_workflow(id = "all_logreg") %>%
  tune::finalize_workflow(cnmc_baseline) %>%
  parsnip::fit(data = medn_cnmc_nometa)

## Predict test data and evaluate performance

# CNMC
cnmc_logreg_cnmc_bsln_mets <- workflowsets::rank_results(cnmc_baseline %>% 
                                                           dplyr::filter(wflow_id == "all_logreg"),
                                                         rank_metric = "roc_auc") %>%
  dplyr::select(.metric, mean) %>%
  dplyr::rename(.estimate = mean) %>%
  dplyr::mutate(.estimator = "binary") %>%
  dplyr::relocate(.metric, .estimator, .estimate)
cnmc_logreg_cnmc_bsln_mets

# BDCD (non-paired)
cnmc_logreg_bdcd_bsln <- predict(fitted_logreg_cnmc_bsln, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_logreg_cnmc_bsln, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_logreg_bdcd_bsln_mets <- cnmc_logreg_bdcd_bsln %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_logreg_bdcd_bsln_mets

# IUSOM
cnmc_logreg_iusom_bsln <- predict(fitted_logreg_cnmc_bsln, medn_iusom_nometa) %>%
  dplyr::bind_cols(predict(fitted_logreg_cnmc_bsln, medn_iusom_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_iusom_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
cnmc_logreg_iusom_bsln_mets <- cnmc_logreg_iusom_bsln %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
cnmc_logreg_iusom_bsln_mets

rm(best_logreg_cnmc_bsln,
   fitted_logreg_cnmc_bsln,
   cnmc_baseline)
gc()

## IUSOM -------------------------------------------------------------------

train_dat <- medn_iusom_nometa %>% 
  dplyr::select(OUTCOME, D.glucose)

train_rec <- recipes::recipe(OUTCOME ~ ., data = train_dat) %>%
  recipes::step_nzv(recipes::all_predictors())

# Define resampling scheme
set.seed(1)
train_folds <- rsample::vfold_cv(train_dat,
                                 v = 10,
                                 repeats = 3,
                                 strata = OUTCOME)

# Define workflow set
train_wfs <- workflowsets::workflow_set(
  preproc = list("all" = train_rec),
  models = list(logreg = mod_logreg)
)
wfid_names <- train_wfs$wflow_id


ncores <- floor(parallel::detectCores(logical = TRUE)/2)
cl <- parallel::makePSOCKcluster(ncores)
registerDoParallel(cl)
iusom_baseline <- train_wfs %>%
  workflowsets::workflow_map(resamples = train_folds,
                             control = tune::control_grid(parallel_over = "resamples"),
                             seed = 1,
                             verbose = TRUE,
                             metrics = test_metrics)
parallel::stopCluster(cl)

rm(train_dat, train_rec, train_folds, train_wfs, ncores, cl)
gc()

# Extract best of each model
best_logreg_iusom_bsln <- iusom_baseline %>%
  workflowsets::extract_workflow_set_result(id = "all_logreg") %>%
  tune::select_best(metric = "roc_auc")

# Fit the extracted best models
# 1: glm.fit: algorithm did not converge 
# 2: glm.fit: fitted probabilities numerically 0 or 1 occurred 
fitted_logreg_iusom_bsln <- iusom_baseline %>%
  workflowsets::extract_workflow(id = "all_logreg") %>%
  tune::finalize_workflow(iusom_baseline) %>%
  parsnip::fit(data = medn_iusom_nometa)

## Predict test data and evaluate performance

# IUSOM
iusom_logreg_iusom_bsln_mets <- workflowsets::rank_results(iusom_baseline %>% 
                                                             dplyr::filter(wflow_id == "all_logreg"),
                                                           rank_metric = "roc_auc") %>%
  dplyr::select(.metric, mean) %>%
  dplyr::rename(.estimate = mean) %>%
  dplyr::mutate(.estimator = "binary") %>%
  dplyr::relocate(.metric, .estimator, .estimate)
iusom_logreg_iusom_bsln_mets

# CNMC (non-paired)
iusom_logreg_cnmc_bsln <- predict(fitted_logreg_iusom_bsln, medn_cnmc_nometa) %>%
  dplyr::bind_cols(predict(fitted_logreg_iusom_bsln, medn_cnmc_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_cnmc_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_logreg_cnmc_bsln_mets <- iusom_logreg_cnmc_bsln %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_logreg_cnmc_bsln_mets

# BDCD
iusom_logreg_bdcd_bsln <- predict(fitted_logreg_iusom_bsln, medn_bdcd_nometa) %>%
  dplyr::bind_cols(predict(fitted_logreg_iusom_bsln, medn_bdcd_nometa, type = "prob")) %>%
  dplyr::bind_cols(medn_bdcd_nometa %>% dplyr::select(OUTCOME)) %>%
  dplyr::rename(pred_class = .pred_class,
                pred_Control = .pred_Ctrl,
                pred_Case = `.pred_T1D`)
iusom_logreg_bdcd_bsln_mets <- iusom_logreg_bdcd_bsln %>%
  test_metrics(truth = OUTCOME, `pred_Case`, estimate = pred_class)
iusom_logreg_bdcd_bsln_mets

rm(best_logreg_iusom_bsln,
   fitted_logreg_iusom_bsln,
   iusom_baseline)
gc()



## Comparisons -------------------------------------------------------------

logr_matrix_bsln <- matrix(NA, nrow = 3, ncol = 3)
colnames(logr_matrix_bsln) <- c("CNMC", "BDCD", "IUSOM")
rownames(logr_matrix_bsln) <- c("CNMC", "BDCD", "IUSOM")

logr_matrix_bsln[1,1] <- cnmc_logreg_cnmc_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
logr_matrix_bsln[1,2] <- cnmc_logreg_bdcd_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
logr_matrix_bsln[1,3] <- cnmc_logreg_iusom_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

logr_matrix_bsln[2,2] <- bdcd_logreg_bdcd_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
logr_matrix_bsln[2,1] <- bdcd_logreg_cnmc_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
logr_matrix_bsln[2,3] <- bdcd_logreg_iusom_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate

logr_matrix_bsln[3,3] <- iusom_logreg_iusom_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
logr_matrix_bsln[3,1] <- iusom_logreg_cnmc_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate
logr_matrix_bsln[3,2] <- iusom_logreg_bdcd_bsln_mets %>% dplyr::filter(.metric == "roc_auc") %>% .$.estimate


# RF all_r vs bsln
wilcox.test(as.vector(randf_matrix_all_r), as.vector(logr_matrix_bsln), paired = TRUE) # p = 0.2084
# RF all vs bsln
wilcox.test(as.vector(randf_matrix_all), as.vector(logr_matrix_bsln), paired = TRUE) # p = 0.5286

# RF uni_r vs bsln
wilcox.test(as.vector(randf_matrix_uni_r), as.vector(logr_matrix_bsln), paired = TRUE) # p = 0.05917
# RF uni vs bsln
wilcox.test(as.vector(randf_matrix_uni), as.vector(logr_matrix_bsln), paired = TRUE) # p = 0.7998

# RF site_r vs bsln
wilcox.test(as.vector(randf_matrix_site_r), as.vector(logr_matrix_bsln), paired = TRUE) # p = 0.03603
# RF site vs bsln
wilcox.test(as.vector(randf_matrix_site), as.vector(logr_matrix_bsln), paired = TRUE) # p = 0.9326


### -------------------------------------------------------------------------

### Important Ratio investigation -------------------------------------------

imp_ratios_mets <- make.names(unique(c(gsub("_.*", "", fig3g_mat$Var2),
                                       gsub(".*_", "", fig3g_mat$Var2))))

sum(imp_ratios_mets %in% lmer_sel_unip)
length(imp_ratios_mets)

selmols <- imp_ratios_mets[imp_ratios_mets %in% lmer_sel_unip]

tempfig_bdcd <- medn_bdcd_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "BDCD")

tempfig_cnmc <- medn_cnmc_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "CNMC")

tempfig_iusom <- medn_iusom_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "IUSOM")

tempfig_alldat <- rbind(tempfig_bdcd,
                        tempfig_cnmc,
                        tempfig_iusom) %>%
  tidyr::pivot_longer(!OUTCOME & !Dataset, names_to = "metabolite", values_to = "log2intensity") %>%
  dplyr::rename(Group = OUTCOME) 

ggplot(data = tempfig_alldat %>% dplyr::mutate(Group = factor(Group, levels = c("Ctrl", "T1D"))), 
       aes(x = Dataset, y = log2intensity, fill = Group)) + geom_boxplot() +
  scale_fill_brewer(palette = "RdBu", direction = -1) +
  facet_wrap(~metabolite) + theme_bw() + xlab("Dataset") + ylab("Log2(Intensity)")

tempvec <- selmols[-c(1,2)]
temp <- rep(0, length(make.names(unique(fig3g_mat$Var2))))
for(i in 1:length(tempvec)){
  temp <- temp + as.numeric(grepl(tempvec[i], make.names(unique(fig3g_mat$Var2))))
}
mean(temp)

rm(tempfig_bdcd, tempfig_cnmc, tempfig_iusom, tempfig_alldat, tempvec, temp)


# 

selmols <- imp_ratios_mets[!(imp_ratios_mets %in% lmer_sel_unip)]
selmols[10] <- paste0(selmols[10], ".")

tempfig_bdcd <- medn_bdcd_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "BDCD")

tempfig_cnmc <- medn_cnmc_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "CNMC")

tempfig_iusom <- medn_iusom_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "IUSOM")

tempfig_alldat <- rbind(tempfig_bdcd,
                        tempfig_cnmc,
                        tempfig_iusom) %>%
  tidyr::pivot_longer(!OUTCOME & !Dataset, names_to = "metabolite", values_to = "log2intensity") %>%
  dplyr::rename(Group = OUTCOME) 

ggplot(data = tempfig_alldat %>% dplyr::mutate(Group = factor(Group, levels = c("Ctrl", "T1D"))), 
       aes(x = Dataset, y = log2intensity, fill = Group)) + geom_boxplot() +
  scale_fill_brewer(palette = "RdBu", direction = -1) +
  facet_wrap(~metabolite) + theme_bw() + xlab("Dataset") + ylab("Log2(Intensity)")

tempvec <- selmols[-c(2,5,8)]
temp <- rep(0, length(make.names(unique(fig3g_mat$Var2))))
for(i in 1:length(tempvec)){
  temp <- temp + as.numeric(grepl(tempvec[i], make.names(unique(fig3g_mat$Var2))))
}
mean(temp)

rm(tempfig_bdcd, tempfig_cnmc, tempfig_iusom, tempfig_alldat, tempvec, temp)

#

# 

selmols <- lmer_sel_unip

tempfig_bdcd <- medn_bdcd_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "BDCD")

tempfig_cnmc <- medn_cnmc_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "CNMC")

tempfig_iusom <- medn_iusom_nometa %>%
  dplyr::select(OUTCOME, dplyr::all_of(make.names(selmols))) %>%
  dplyr::mutate(Dataset = "IUSOM")

tempfig_alldat <- rbind(tempfig_bdcd,
                        tempfig_cnmc,
                        tempfig_iusom) %>%
  tidyr::pivot_longer(!OUTCOME & !Dataset, names_to = "metabolite", values_to = "log2intensity") %>%
  dplyr::rename(Group = OUTCOME) 

ggplot(data = tempfig_alldat %>% dplyr::mutate(Group = factor(Group, levels = c("Ctrl", "T1D"))), 
       aes(x = Dataset, y = log2intensity, fill = Group)) + geom_boxplot() +
  scale_fill_brewer(palette = "RdBu", direction = -1) +
  facet_wrap(~metabolite) + theme_bw() + xlab("Dataset") + ylab("Log2(Intensity)")

rm(tempfig_bdcd, tempfig_cnmc, tempfig_iusom, tempfig_alldat)




