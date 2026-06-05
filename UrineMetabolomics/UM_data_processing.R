library(magrittr)
library(discrim)
library(rules)
library(ggplot2)
library(doParallel)
library(vip)
library(lme4)
library(multcomp)
# library(qvalue)
library(here)
library(tidymodels)

source('../sure_screening/Code/k_fold_ss.R')
source('../sure_screening/Code/screening_metrics.R')

# here::i_am("For_sharing/Scripts/analysis_script.R")

#### Statistical Analysis ----------------------------------------------------

### BDCD --------------------------------------------------------------------

## Data Import and Processing ----------------------------------------------

medn_bdcd <- readRDS(file = here::here("Data", "medn_bdcd.rds"))

# Keep only instances where there is 1 case and 1 control
medn_bdcd <- medn_bdcd %>% 
  dplyr::group_by(SIBLINGS) %>% 
  dplyr::mutate(SIBCOUNT = dplyr::n()) %>% 
  dplyr::ungroup() %>% 
  dplyr::filter(SIBCOUNT == 2) %>%
  dplyr::select(-SIBCOUNT) %>%
  dplyr::group_by(SIBLINGS) %>%
  dplyr::mutate(t1dcount = sum(OUTCOME == "T1D"),
                ctrlcount = sum(OUTCOME == "Ctrl")) %>%
  dplyr::filter((t1dcount != 2 & ctrlcount != 0)) %>% # Sibling 16 has two cases, no controls.
  dplyr::select(-t1dcount, -ctrlcount) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(OUTCOME, SIBLINGS)

# Create dataset of ratios for BDCD data
medn_bdcd_r <- medn_bdcd
tempnames <- names(medn_bdcd_r)
ogcolnum  <- ncol(medn_bdcd_r)
for(i in 6:(ogcolnum - 1)){
  for(j in (i+1):ogcolnum){
    medn_bdcd_r[[paste0(tempnames[i], "_", tempnames[j])]] <- 
      medn_bdcd_r[[tempnames[i]]] - medn_bdcd_r[[tempnames[j]]]
  }
}
medn_bdcd_r <- medn_bdcd_r %>% dplyr::select(-(`X2.3.dihydroxybutanoic.acid.`:`xylitol`))
rm(i, j, ogcolnum, tempnames)

# Drop all metadata, this dataset will be used downstream for machine learning
medn_bdcd_nometa <- medn_bdcd %>% 
  dplyr::select(-SUBJECT, -AGE, -GENDER)
any(apply(medn_bdcd_nometa[,-1], 2, function(x){
  any(is.na(x))
})) # all data are observed

# Drop all metadata, this dataset will be used downstream for machine learning
medn_bdcd_r_nometa <- medn_bdcd_r %>% 
  dplyr::select(-SUBJECT, -AGE, -GENDER)
any(apply(medn_bdcd_r_nometa[,-1], 2, function(x){
  any(is.na(x))
})) # all data are observed

### -------------------------------------------------------------------------

### CNMC --------------------------------------------------------------------

## Data Import and Processing ----------------------------------------------

medn_cnmc <- readRDS(file = here::here("Data", "medn_cnmc.rds"))

# Keep only instances where there is 1 case and 1 control (all instances retained)
medn_cnmc <- medn_cnmc %>% 
  dplyr::group_by(SIBLINGS) %>% 
  dplyr::mutate(SIBCOUNT = dplyr::n()) %>% 
  dplyr::ungroup() %>% 
  dplyr::filter(SIBCOUNT == 2) %>%
  dplyr::select(-SIBCOUNT) %>%
  dplyr::group_by(SIBLINGS) %>%
  dplyr::mutate(t1dcount = sum(OUTCOME == "T1D"),
                ctrlcount = sum(OUTCOME == "Ctrl")) %>%
  dplyr::filter((t1dcount != 2 & ctrlcount != 0)) %>% 
  dplyr::select(-t1dcount, -ctrlcount) %>%
  dplyr::ungroup() %>%
  dplyr::arrange(OUTCOME, SIBLINGS)

# Create dataset of ratios for CNMC data
medn_cnmc_r <- medn_cnmc
tempnames <- names(medn_cnmc_r)
ogcolnum  <- ncol(medn_cnmc_r)
for(i in 6:(ogcolnum - 1)){
  for(j in (i+1):ogcolnum){
    medn_cnmc_r[[paste0(tempnames[i], "_", tempnames[j])]] <- 
      medn_cnmc_r[[tempnames[i]]] - medn_cnmc_r[[tempnames[j]]]
  }
}
medn_cnmc_r <- medn_cnmc_r %>% dplyr::select(-(`X2.3.dihydroxybutanoic.acid.`:`xylitol`))
rm(i, j, ogcolnum, tempnames)

# Drop all metadata, this dataset will be used downstream for machine learning
medn_cnmc_nometa <- medn_cnmc %>% 
  dplyr::select(-SUBJECT, -AGE, -GENDER)
any(apply(medn_cnmc_nometa[,-1], 2, function(x){
  any(is.na(x))
})) # all data are observed

# Drop all metadata, this dataset will be used downstream for machine learning
medn_cnmc_r_nometa <- medn_cnmc_r %>% 
  dplyr::select(-SUBJECT, -AGE, -GENDER)
any(apply(medn_cnmc_r_nometa[,-1], 2, function(x){
  any(is.na(x))
})) # all data are observed

### -------------------------------------------------------------------------

### IUSOM --------------------------------------------------------------------

## Data Import and Processing ----------------------------------------------

medn_iusom <- readRDS(file = here::here("Data", "medn_iusom.rds"))

# Create dataset of ratios for IUSOM data
medn_iusom_r <- medn_iusom
tempnames <- names(medn_iusom_r)
ogcolnum  <- ncol(medn_iusom_r)
for(i in 6:(ogcolnum - 1)){
  for(j in (i+1):ogcolnum){
    medn_iusom_r[[paste0(tempnames[i], "_", tempnames[j])]] <- 
      medn_iusom_r[[tempnames[i]]] - medn_iusom_r[[tempnames[j]]]
  }
}
medn_iusom_r <- medn_iusom_r %>% dplyr::select(-(`X2.3.dihydroxybutanoic.acid.`:`xylitol`))
rm(i, j, ogcolnum, tempnames)

# Drop all metadata, this dataset will be used downstream for machine learning
medn_iusom_nometa <- medn_iusom %>% 
  dplyr::select(-SUBJECT, -AGE, -GENDER)
any(apply(medn_iusom_nometa[,-1], 2, function(x){
  any(is.na(x))
})) # all data are observed

# Drop all metadata, this dataset will be used downstream for machine learning
medn_iusom_r_nometa <- medn_iusom_r %>% 
  dplyr::select(-SUBJECT, -AGE, -GENDER)
any(apply(medn_iusom_r_nometa[,-1], 2, function(x){
  any(is.na(x))
})) # all data are observed

df_names = names(mget(ls(), .GlobalEnv))
df_names = df_names[grepl('nometa', df_names)]



for(i in seq_along(df_names)){
  base_name = df_names[i]
  tmp_df = get(df_names[i])
  tmp_df = tmp_df %>% rename(Status = OUTCOME)
  
  if(!grepl('iusom', base_name)){
    #Center each metabolite within siblings
    for(j in unique(tmp_df$SIBLINGS)){
      id = which(tmp_df$SIBLINGS == j)
      ignore_cols = -which(names(tmp_df) %in% c('Status', 'SIBLINGS'))
      tmp_df[id, ignore_cols] = t(apply(tmp_df[id, ignore_cols], 
                                        1, 
                                        function(vec) vec - colMeans(tmp_df[id, ignore_cols])))
    }
  }
  
  save(tmp_df, file = here::here("Data", "ml_data", paste0(df_names[i], ".rda")))
}













## Filtering ---------------------------------------------------------------

## Set REDS hyperparameters

metric_vec = c("MV")
alpha = c(c(0.001, 0.005, 0.01, 0.025, 0.05), seq(0.1, 1, by = 0.1))
nFolds = 3
reds_reps = 100

df_names = names(mget(ls(), .GlobalEnv))
df_names = df_names[grepl('nometa', df_names)]



for(i in seq_along(df_names)){
  base_name = df_names[i]
  tmp_df = get(df_names[i])
  tmp_df = tmp_df %>% rename(Status = OUTCOME)
  
  #Center each metabolite within siblings
  for(j in unique(tmp_df$SIBLINGS)){
    id = which(tmp_df$SIBLINGS == j)
    ignore_cols = -which(names(tmp_df) %in% c('Status', 'SIBLINGS'))
    tmp_df[id, ignore_cols] = t(apply(tmp_df[id, ignore_cols], 
                                      1, 
                                      function(vec) vec - colMeans(tmp_df[id, ignore_cols])))
  }
  
  
  ### here ###
  
  trtest_split = group_initial_split(tmp_df, prop = 2/3, group = SIBLINGS)
  
  temp_train = training(trtest_split)
  temp_test = testing(trtest_split)
  
  save(temp_train, temp_test, file = here::here("Data", "ml_data", paste0(df_names[i], ".rda")))
  
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status, -SIBLINGS)
  
  # out_W = c()
  # cutoff_dat = c()
  out_M = c()
  
  start_time = Sys.time()
  for(jj in seq_len(reds_reps)){
    
    for(metric in metric_vec){
      cat("REDS ", metric, " rep: ", jj, "\r")
      
      #keep pairs together even in synthetic case
      screen_folds = vfold_cv(data = temp_train,
                              strata = Status, #Group by case control pairs
                              v = nFolds,
                              repeats = 1)
      fold_ids = lapply(seq_len(nFolds), function(id) which(!(seq_len(nrow(temp_train)) %in% screen_folds$splits[[id]]$in_id)))
      
      
      fold_scr_meta = k_fold_fc(X = X_train,
                                Y = Y_train,
                                alpha = alpha,
                                method = metric,
                                fold_IDs = fold_ids,
                                verbose = TRUE)
      M = c()
      for(aa in seq_along(alpha)){
        M_folds = lapply(seq_along(fold_scr_meta$L_folds), function(ii) fold_scr_meta$W_folds[[ii]] >= fold_scr_meta$L_folds[[ii]][aa])
        M = c(M, colMeans(do.call(rbind, M_folds)) > 0.5)
        # if(any(is.na(M))){
        #   na_list[[na_it]] = fold_scr_meta
        #   na_it = na_it + 1
        # }
      }
      out_M = rbind(out_M, tibble(reds_rep = jj,
                                  included = ifelse(M, 1, 0),
                                  Var = rep(colnames(X_train), length(alpha)),
                                  FDR = rep(alpha, each = ncol(X_train)),
                                  method = metric))
    }
  }
  end_time = Sys.time()
  
  time = difftime(end_time, start_time, units = 'mins')
  var_dat = out_M %>% group_by(Var, FDR, method) %>% summarise(included_prob = mean(included))
  
  saveRDS(list(var_dat = var_dat, time = time), paste0('./Data/reds_screening/', base_name, "_REDS_out.RDS"))
  
}




screen_folds = vfold_cv(data = temp_train,
                        strata = Status, #Group by case control pairs
                        v = nFolds,
                        repeats = 1)
fold_ids = lapply(seq_len(nFolds), function(id) which(!(seq_len(nrow(temp_train)) %in% screen_folds$splits[[id]]$in_id)))




REDS = function(X, Y, folds, metrics, alpha, reps, verbose = F){
  out_M = c()
  
  repeats = folds$id %>% unique
  
  # loop over repeats
  for(jj in seq_along(repeats)){
    
    tmp_folds = folds %>% filter(id == repeats[jj]) %>% select(-id) %>% rename(id = id2)
    fold_ids = lapply(seq_along(tmp_folds$id), function(id) which(!(seq_len(nrow(X)) %in% tmp_folds$splits[[id]]$in_id)))
    
    for(metric in metric_vec){
      if(verbose) cat("REDS ", metric, " rep: ", jj, "\r")
      
      fold_scr_meta = k_fold_fc(X = X,
                                Y = Y,
                                alpha = alpha,
                                method = metrics,
                                fold_IDs = fold_ids,
                                verbose = TRUE)
      M = c()
      for(aa in seq_along(alpha)){
        M_folds = lapply(seq_along(fold_scr_meta$L_folds), function(ii) fold_scr_meta$W_folds[[ii]] >= fold_scr_meta$L_folds[[ii]][aa])
        M = c(M, colMeans(do.call(rbind, M_folds)) > 0.5)
      }
      
      out_M = rbind(out_M, tibble(reds_rep = jj,
                                  included = ifelse(M, 1, 0),
                                  Var = rep(colnames(X_train), length(alpha)),
                                  FDR = rep(alpha, each = ncol(X_train)),
                                  method = metric))
    }
  }
  var_dat = out_M %>% group_by(Var, FDR, method) %>% summarise(included_prob = mean(included))
  
  return(var_dat)
}











