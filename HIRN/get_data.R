library(magrittr)
library(tidyverse)
library(tidymodels)
library(ranger)
source("../sure_screening/Code/screening_metrics.R")
source("../sure_screening/Code/k_fold_ss.R")




## Set REDS hyperparameters

metric_vec = c("MV")
alpha = seq(0.001, 0.005, 0.01, 0.025, 0.05)
nFolds = 3
reds_reps = 100

if(base_name == 'se'){
  
  # Skipped Exon (SE) -------------------------------------------------------
  
  se_data <- readRDS(file = paste0("./Data/HIRN/", base_name, "_data.rds"))
  se_metadata <- readRDS(file = "./Data/HIRN/se_metadata.rds")
  se_metadata <- readRDS(file = paste0("./Data/HIRN/", base_name, "_metadata.rds"))
  
  # merge data and metadata and convert to more compact dataframe
  se_traintest <- dplyr::left_join(se_metadata, se_data, by = "MergeID") %>%
    dplyr::mutate(IJC_TRAIN             = purrr::pmap(list(IJC_TRAIN_1, IJC_TRAIN_2, IJC_TRAIN_3, IJC_TRAIN_4,
                                                           IJC_TRAIN_5, IJC_TRAIN_6, IJC_TRAIN_7, IJC_TRAIN_8,
                                                           IJC_TRAIN_9, IJC_TRAIN_10, IJC_TRAIN_11, IJC_TRAIN_12,
                                                           IJC_TRAIN_13, IJC_TRAIN_14, IJC_TRAIN_15, IJC_TRAIN_16,
                                                           IJC_TRAIN_17, IJC_TRAIN_18, IJC_TRAIN_19, IJC_TRAIN_20,
                                                           IJC_TRAIN_21, IJC_TRAIN_22, IJC_TRAIN_23, IJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  IJC_TEST             = purrr::pmap(list(IJC_TEST_1, IJC_TEST_2, IJC_TEST_3, IJC_TEST_4,
                                                          IJC_TEST_5, IJC_TEST_6, IJC_TEST_7, IJC_TEST_8,
                                                          IJC_TEST_9, IJC_TEST_10, IJC_TEST_11, IJC_TEST_12,
                                                          IJC_TEST_13, IJC_TEST_14, IJC_TEST_15, IJC_TEST_16,
                                                          IJC_TEST_17, IJC_TEST_18, IJC_TEST_19, IJC_TEST_20,
                                                          IJC_TEST_21, IJC_TEST_22, IJC_TEST_23, IJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  IJC_TEST_Imputed             = purrr::pmap(list(IJC_TEST_imputed_1, IJC_TEST_imputed_2, IJC_TEST_imputed_3, IJC_TEST_imputed_4,
                                                                  IJC_TEST_imputed_5, IJC_TEST_imputed_6, IJC_TEST_imputed_7, IJC_TEST_imputed_8,
                                                                  IJC_TEST_imputed_9, IJC_TEST_imputed_10, IJC_TEST_imputed_11, IJC_TEST_imputed_12,
                                                                  IJC_TEST_imputed_13, IJC_TEST_imputed_14, IJC_TEST_imputed_15, IJC_TEST_imputed_16,
                                                                  IJC_TEST_imputed_17, IJC_TEST_imputed_18, IJC_TEST_imputed_19, IJC_TEST_imputed_20,
                                                                  IJC_TEST_imputed_21, IJC_TEST_imputed_22, IJC_TEST_imputed_23, IJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  SJC_TRAIN             = purrr::pmap(list(SJC_TRAIN_1, SJC_TRAIN_2, SJC_TRAIN_3, SJC_TRAIN_4,
                                                           SJC_TRAIN_5, SJC_TRAIN_6, SJC_TRAIN_7, SJC_TRAIN_8,
                                                           SJC_TRAIN_9, SJC_TRAIN_10, SJC_TRAIN_11, SJC_TRAIN_12,
                                                           SJC_TRAIN_13, SJC_TRAIN_14, SJC_TRAIN_15, SJC_TRAIN_16,
                                                           SJC_TRAIN_17, SJC_TRAIN_18, SJC_TRAIN_19, SJC_TRAIN_20,
                                                           SJC_TRAIN_21, SJC_TRAIN_22, SJC_TRAIN_23, SJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  SJC_TEST             = purrr::pmap(list(SJC_TEST_1, SJC_TEST_2, SJC_TEST_3, SJC_TEST_4,
                                                          SJC_TEST_5, SJC_TEST_6, SJC_TEST_7, SJC_TEST_8,
                                                          SJC_TEST_9, SJC_TEST_10, SJC_TEST_11, SJC_TEST_12,
                                                          SJC_TEST_13, SJC_TEST_14, SJC_TEST_15, SJC_TEST_16,
                                                          SJC_TEST_17, SJC_TEST_18, SJC_TEST_19, SJC_TEST_20,
                                                          SJC_TEST_21, SJC_TEST_22, SJC_TEST_23, SJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  SJC_TEST_Imputed             = purrr::pmap(list(SJC_TEST_imputed_1, SJC_TEST_imputed_2, SJC_TEST_imputed_3, SJC_TEST_imputed_4,
                                                                  SJC_TEST_imputed_5, SJC_TEST_imputed_6, SJC_TEST_imputed_7, SJC_TEST_imputed_8,
                                                                  SJC_TEST_imputed_9, SJC_TEST_imputed_10, SJC_TEST_imputed_11, SJC_TEST_imputed_12,
                                                                  SJC_TEST_imputed_13, SJC_TEST_imputed_14, SJC_TEST_imputed_15, SJC_TEST_imputed_16,
                                                                  SJC_TEST_imputed_17, SJC_TEST_imputed_18, SJC_TEST_imputed_19, SJC_TEST_imputed_20,
                                                                  SJC_TEST_imputed_21, SJC_TEST_imputed_22, SJC_TEST_imputed_23, SJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  IncLevel_TRAIN             = purrr::pmap(list(IncLevel_TRAIN_1, IncLevel_TRAIN_2, IncLevel_TRAIN_3, IncLevel_TRAIN_4,
                                                                IncLevel_TRAIN_5, IncLevel_TRAIN_6, IncLevel_TRAIN_7, IncLevel_TRAIN_8,
                                                                IncLevel_TRAIN_9, IncLevel_TRAIN_10, IncLevel_TRAIN_11, IncLevel_TRAIN_12,
                                                                IncLevel_TRAIN_13, IncLevel_TRAIN_14, IncLevel_TRAIN_15, IncLevel_TRAIN_16,
                                                                IncLevel_TRAIN_17, IncLevel_TRAIN_18, IncLevel_TRAIN_19, IncLevel_TRAIN_20,
                                                                IncLevel_TRAIN_21, IncLevel_TRAIN_22, IncLevel_TRAIN_23, IncLevel_TRAIN_24, MergeID),
                                                           function(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24, mergeid){
                                                             temp <- c(s1, s2, s3, s4, s5, s6,
                                                                       s7, s8, s9, s10, s11, s12,
                                                                       s13, s14, s15, s16, s17, s18,
                                                                       s19, s20, s21, s22, s23, s24)
                                                             attr(temp, "name") <- mergeid
                                                             temp
                                                           }),
                  IncLevel_TEST             = purrr::pmap(list(IncLevel_TEST_1, IncLevel_TEST_2, IncLevel_TEST_3, IncLevel_TEST_4,
                                                               IncLevel_TEST_5, IncLevel_TEST_6, IncLevel_TEST_7, IncLevel_TEST_8,
                                                               IncLevel_TEST_9, IncLevel_TEST_10, IncLevel_TEST_11, IncLevel_TEST_12,
                                                               IncLevel_TEST_13, IncLevel_TEST_14, IncLevel_TEST_15, IncLevel_TEST_16,
                                                               IncLevel_TEST_17, IncLevel_TEST_18, IncLevel_TEST_19, IncLevel_TEST_20,
                                                               IncLevel_TEST_21, IncLevel_TEST_22, IncLevel_TEST_23, IncLevel_TEST_24, MergeID),
                                                          function(s1, s2, s3, s4, s5, s6,
                                                                   s7, s8, s9, s10, s11, s12,
                                                                   s13, s14, s15, s16, s17, s18,
                                                                   s19, s20, s21, s22, s23, s24, mergeid){
                                                            temp <- c(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24)
                                                            attr(temp, "name") <- mergeid
                                                            temp
                                                          }),
                  IncLevel_TEST_Imputed             = purrr::pmap(list(IncLevel_TEST_imputed_1, IncLevel_TEST_imputed_2, IncLevel_TEST_imputed_3, IncLevel_TEST_imputed_4,
                                                                       IncLevel_TEST_imputed_5, IncLevel_TEST_imputed_6, IncLevel_TEST_imputed_7, IncLevel_TEST_imputed_8,
                                                                       IncLevel_TEST_imputed_9, IncLevel_TEST_imputed_10, IncLevel_TEST_imputed_11, IncLevel_TEST_imputed_12,
                                                                       IncLevel_TEST_imputed_13, IncLevel_TEST_imputed_14, IncLevel_TEST_imputed_15, IncLevel_TEST_imputed_16,
                                                                       IncLevel_TEST_imputed_17, IncLevel_TEST_imputed_18, IncLevel_TEST_imputed_19, IncLevel_TEST_imputed_20,
                                                                       IncLevel_TEST_imputed_21, IncLevel_TEST_imputed_22, IncLevel_TEST_imputed_23, IncLevel_TEST_imputed_24, MergeID),
                                                                  function(s1, s2, s3, s4, s5, s6,
                                                                           s7, s8, s9, s10, s11, s12,
                                                                           s13, s14, s15, s16, s17, s18,
                                                                           s19, s20, s21, s22, s23, s24, mergeid){
                                                                    temp <- c(s1, s2, s3, s4, s5, s6,
                                                                              s7, s8, s9, s10, s11, s12,
                                                                              s13, s14, s15, s16, s17, s18,
                                                                              s19, s20, s21, s22, s23, s24)
                                                                    attr(temp, "name") <- mergeid
                                                                    temp
                                                                  }),
                  Status_TRAIN             = purrr::pmap(list(Status_TRAIN_1, Status_TRAIN_2, Status_TRAIN_3, Status_TRAIN_4,
                                                              Status_TRAIN_5, Status_TRAIN_6, Status_TRAIN_7, Status_TRAIN_8,
                                                              Status_TRAIN_9, Status_TRAIN_10, Status_TRAIN_11, Status_TRAIN_12,
                                                              Status_TRAIN_13, Status_TRAIN_14, Status_TRAIN_15, Status_TRAIN_16,
                                                              Status_TRAIN_17, Status_TRAIN_18, Status_TRAIN_19, Status_TRAIN_20,
                                                              Status_TRAIN_21, Status_TRAIN_22, Status_TRAIN_23, Status_TRAIN_24, MergeID),
                                                         function(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24, mergeid){
                                                           temp <- c(s1, s2, s3, s4, s5, s6,
                                                                     s7, s8, s9, s10, s11, s12,
                                                                     s13, s14, s15, s16, s17, s18,
                                                                     s19, s20, s21, s22, s23, s24)
                                                           attr(temp, "name") <- mergeid
                                                           temp
                                                         }),
                  Status_TEST             = purrr::pmap(list(Status_TEST_1, Status_TEST_2, Status_TEST_3, Status_TEST_4,
                                                             Status_TEST_5, Status_TEST_6, Status_TEST_7, Status_TEST_8,
                                                             Status_TEST_9, Status_TEST_10, Status_TEST_11, Status_TEST_12,
                                                             Status_TEST_13, Status_TEST_14, Status_TEST_15, Status_TEST_16,
                                                             Status_TEST_17, Status_TEST_18, Status_TEST_19, Status_TEST_20,
                                                             Status_TEST_21, Status_TEST_22, Status_TEST_23, Status_TEST_24, MergeID),
                                                        function(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24, mergeid){
                                                          temp <- c(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24)
                                                          attr(temp, "name") <- mergeid
                                                          temp
                                                        })) %>%
    dplyr::select(-(Status_TRAIN_1:SJC_TEST_imputed_24)) %>%
    dplyr::select(MergeID, GeneID, geneSymbol, chr, strand, exonStart_0base, exonEnd, upstreamES,
                  upstreamEE, downstreamES, downstreamEE, IncFormLen,
                  SkipFormLen, ENSEMBL, GENENAME, IJC_TRAIN,
                  SJC_TRAIN, IncLevel_TRAIN, Status_TRAIN, PValue_TRAIN,
                  FDR_TRAIN, Filter.Count_TRAIN, IJC_TEST, SJC_TEST,
                  IncLevel_TEST, IJC_TEST_Imputed, SJC_TEST_Imputed, IncLevel_TEST_Imputed,
                  Status_TEST, PValue_TEST, FDR_TEST, Filter.Count_TEST)
  
  dat_traintest = se_traintest
  rm(se_data, se_metadata, se_traintest)
  gc()
  
  # Get training set
  temp_train <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TRAIN %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TRAIN[[1]], levels = c("Case", "Control")))
  
  
  
  # Get test set
  temp_test <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TEST_Imputed %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TEST[[1]], levels = c("Case", "Control")))
  
  
  #save datasets
  save(temp_train, temp_test, file = paste0('./Data/', base_name, "_traintest.rda"))
  
  
  
  ##### Perform Feature Screening
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status)
  ### Find important features via REDS in simulated data
  
  #remove columns with NA values
  if(any(is.na(X_train))){
    X_train = X_train[ , colSums(is.na(X_train)) == 0]  #%>% 
    # mutate(across(where(is.numeric), ~replace_na(., mean(., na.rm=TRUE)))) 
  }
  if(any(is.na(X_train))) stop("NA removal failed")
  
  
  # out_W = c()
  # cutoff_dat = c()
  out_M = c()
  set.seed(42)
  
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
  
  saveRDS(list(var_dat = var_dat, time = time), paste0('./Data/', base_name, "_REDS_out.RDS"))
  
  
  
} else if(base_name == 'ri'){
  # Retained Intron (RI) -------------------------------------------------------
  
  
  ri_data <- readRDS(file = paste0("./Data/HIRN/", base_name, "_data.rds"))
  ri_metadata <- readRDS(file = paste0("./Data/HIRN/", base_name, "_metadata.rds"))
  
  ri_traintest <- dplyr::left_join(ri_metadata, ri_data, by = "MergeID") %>%
    dplyr::mutate(IJC_TRAIN             = purrr::pmap(list(IJC_TRAIN_1, IJC_TRAIN_2, IJC_TRAIN_3, IJC_TRAIN_4,
                                                           IJC_TRAIN_5, IJC_TRAIN_6, IJC_TRAIN_7, IJC_TRAIN_8,
                                                           IJC_TRAIN_9, IJC_TRAIN_10, IJC_TRAIN_11, IJC_TRAIN_12,
                                                           IJC_TRAIN_13, IJC_TRAIN_14, IJC_TRAIN_15, IJC_TRAIN_16,
                                                           IJC_TRAIN_17, IJC_TRAIN_18, IJC_TRAIN_19, IJC_TRAIN_20,
                                                           IJC_TRAIN_21, IJC_TRAIN_22, IJC_TRAIN_23, IJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  IJC_TEST             = purrr::pmap(list(IJC_TEST_1, IJC_TEST_2, IJC_TEST_3, IJC_TEST_4,
                                                          IJC_TEST_5, IJC_TEST_6, IJC_TEST_7, IJC_TEST_8,
                                                          IJC_TEST_9, IJC_TEST_10, IJC_TEST_11, IJC_TEST_12,
                                                          IJC_TEST_13, IJC_TEST_14, IJC_TEST_15, IJC_TEST_16,
                                                          IJC_TEST_17, IJC_TEST_18, IJC_TEST_19, IJC_TEST_20,
                                                          IJC_TEST_21, IJC_TEST_22, IJC_TEST_23, IJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  IJC_TEST_Imputed             = purrr::pmap(list(IJC_TEST_imputed_1, IJC_TEST_imputed_2, IJC_TEST_imputed_3, IJC_TEST_imputed_4,
                                                                  IJC_TEST_imputed_5, IJC_TEST_imputed_6, IJC_TEST_imputed_7, IJC_TEST_imputed_8,
                                                                  IJC_TEST_imputed_9, IJC_TEST_imputed_10, IJC_TEST_imputed_11, IJC_TEST_imputed_12,
                                                                  IJC_TEST_imputed_13, IJC_TEST_imputed_14, IJC_TEST_imputed_15, IJC_TEST_imputed_16,
                                                                  IJC_TEST_imputed_17, IJC_TEST_imputed_18, IJC_TEST_imputed_19, IJC_TEST_imputed_20,
                                                                  IJC_TEST_imputed_21, IJC_TEST_imputed_22, IJC_TEST_imputed_23, IJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  SJC_TRAIN             = purrr::pmap(list(SJC_TRAIN_1, SJC_TRAIN_2, SJC_TRAIN_3, SJC_TRAIN_4,
                                                           SJC_TRAIN_5, SJC_TRAIN_6, SJC_TRAIN_7, SJC_TRAIN_8,
                                                           SJC_TRAIN_9, SJC_TRAIN_10, SJC_TRAIN_11, SJC_TRAIN_12,
                                                           SJC_TRAIN_13, SJC_TRAIN_14, SJC_TRAIN_15, SJC_TRAIN_16,
                                                           SJC_TRAIN_17, SJC_TRAIN_18, SJC_TRAIN_19, SJC_TRAIN_20,
                                                           SJC_TRAIN_21, SJC_TRAIN_22, SJC_TRAIN_23, SJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  SJC_TEST             = purrr::pmap(list(SJC_TEST_1, SJC_TEST_2, SJC_TEST_3, SJC_TEST_4,
                                                          SJC_TEST_5, SJC_TEST_6, SJC_TEST_7, SJC_TEST_8,
                                                          SJC_TEST_9, SJC_TEST_10, SJC_TEST_11, SJC_TEST_12,
                                                          SJC_TEST_13, SJC_TEST_14, SJC_TEST_15, SJC_TEST_16,
                                                          SJC_TEST_17, SJC_TEST_18, SJC_TEST_19, SJC_TEST_20,
                                                          SJC_TEST_21, SJC_TEST_22, SJC_TEST_23, SJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  SJC_TEST_Imputed             = purrr::pmap(list(SJC_TEST_imputed_1, SJC_TEST_imputed_2, SJC_TEST_imputed_3, SJC_TEST_imputed_4,
                                                                  SJC_TEST_imputed_5, SJC_TEST_imputed_6, SJC_TEST_imputed_7, SJC_TEST_imputed_8,
                                                                  SJC_TEST_imputed_9, SJC_TEST_imputed_10, SJC_TEST_imputed_11, SJC_TEST_imputed_12,
                                                                  SJC_TEST_imputed_13, SJC_TEST_imputed_14, SJC_TEST_imputed_15, SJC_TEST_imputed_16,
                                                                  SJC_TEST_imputed_17, SJC_TEST_imputed_18, SJC_TEST_imputed_19, SJC_TEST_imputed_20,
                                                                  SJC_TEST_imputed_21, SJC_TEST_imputed_22, SJC_TEST_imputed_23, SJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  IncLevel_TRAIN             = purrr::pmap(list(IncLevel_TRAIN_1, IncLevel_TRAIN_2, IncLevel_TRAIN_3, IncLevel_TRAIN_4,
                                                                IncLevel_TRAIN_5, IncLevel_TRAIN_6, IncLevel_TRAIN_7, IncLevel_TRAIN_8,
                                                                IncLevel_TRAIN_9, IncLevel_TRAIN_10, IncLevel_TRAIN_11, IncLevel_TRAIN_12,
                                                                IncLevel_TRAIN_13, IncLevel_TRAIN_14, IncLevel_TRAIN_15, IncLevel_TRAIN_16,
                                                                IncLevel_TRAIN_17, IncLevel_TRAIN_18, IncLevel_TRAIN_19, IncLevel_TRAIN_20,
                                                                IncLevel_TRAIN_21, IncLevel_TRAIN_22, IncLevel_TRAIN_23, IncLevel_TRAIN_24, MergeID),
                                                           function(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24, mergeid){
                                                             temp <- c(s1, s2, s3, s4, s5, s6,
                                                                       s7, s8, s9, s10, s11, s12,
                                                                       s13, s14, s15, s16, s17, s18,
                                                                       s19, s20, s21, s22, s23, s24)
                                                             attr(temp, "name") <- mergeid
                                                             temp
                                                           }),
                  IncLevel_TEST             = purrr::pmap(list(IncLevel_TEST_1, IncLevel_TEST_2, IncLevel_TEST_3, IncLevel_TEST_4,
                                                               IncLevel_TEST_5, IncLevel_TEST_6, IncLevel_TEST_7, IncLevel_TEST_8,
                                                               IncLevel_TEST_9, IncLevel_TEST_10, IncLevel_TEST_11, IncLevel_TEST_12,
                                                               IncLevel_TEST_13, IncLevel_TEST_14, IncLevel_TEST_15, IncLevel_TEST_16,
                                                               IncLevel_TEST_17, IncLevel_TEST_18, IncLevel_TEST_19, IncLevel_TEST_20,
                                                               IncLevel_TEST_21, IncLevel_TEST_22, IncLevel_TEST_23, IncLevel_TEST_24, MergeID),
                                                          function(s1, s2, s3, s4, s5, s6,
                                                                   s7, s8, s9, s10, s11, s12,
                                                                   s13, s14, s15, s16, s17, s18,
                                                                   s19, s20, s21, s22, s23, s24, mergeid){
                                                            temp <- c(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24)
                                                            attr(temp, "name") <- mergeid
                                                            temp
                                                          }),
                  IncLevel_TEST_Imputed             = purrr::pmap(list(IncLevel_TEST_imputed_1, IncLevel_TEST_imputed_2, IncLevel_TEST_imputed_3, IncLevel_TEST_imputed_4,
                                                                       IncLevel_TEST_imputed_5, IncLevel_TEST_imputed_6, IncLevel_TEST_imputed_7, IncLevel_TEST_imputed_8,
                                                                       IncLevel_TEST_imputed_9, IncLevel_TEST_imputed_10, IncLevel_TEST_imputed_11, IncLevel_TEST_imputed_12,
                                                                       IncLevel_TEST_imputed_13, IncLevel_TEST_imputed_14, IncLevel_TEST_imputed_15, IncLevel_TEST_imputed_16,
                                                                       IncLevel_TEST_imputed_17, IncLevel_TEST_imputed_18, IncLevel_TEST_imputed_19, IncLevel_TEST_imputed_20,
                                                                       IncLevel_TEST_imputed_21, IncLevel_TEST_imputed_22, IncLevel_TEST_imputed_23, IncLevel_TEST_imputed_24, MergeID),
                                                                  function(s1, s2, s3, s4, s5, s6,
                                                                           s7, s8, s9, s10, s11, s12,
                                                                           s13, s14, s15, s16, s17, s18,
                                                                           s19, s20, s21, s22, s23, s24, mergeid){
                                                                    temp <- c(s1, s2, s3, s4, s5, s6,
                                                                              s7, s8, s9, s10, s11, s12,
                                                                              s13, s14, s15, s16, s17, s18,
                                                                              s19, s20, s21, s22, s23, s24)
                                                                    attr(temp, "name") <- mergeid
                                                                    temp
                                                                  }),
                  Status_TRAIN             = purrr::pmap(list(Status_TRAIN_1, Status_TRAIN_2, Status_TRAIN_3, Status_TRAIN_4,
                                                              Status_TRAIN_5, Status_TRAIN_6, Status_TRAIN_7, Status_TRAIN_8,
                                                              Status_TRAIN_9, Status_TRAIN_10, Status_TRAIN_11, Status_TRAIN_12,
                                                              Status_TRAIN_13, Status_TRAIN_14, Status_TRAIN_15, Status_TRAIN_16,
                                                              Status_TRAIN_17, Status_TRAIN_18, Status_TRAIN_19, Status_TRAIN_20,
                                                              Status_TRAIN_21, Status_TRAIN_22, Status_TRAIN_23, Status_TRAIN_24, MergeID),
                                                         function(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24, mergeid){
                                                           temp <- c(s1, s2, s3, s4, s5, s6,
                                                                     s7, s8, s9, s10, s11, s12,
                                                                     s13, s14, s15, s16, s17, s18,
                                                                     s19, s20, s21, s22, s23, s24)
                                                           attr(temp, "name") <- mergeid
                                                           temp
                                                         }),
                  Status_TEST             = purrr::pmap(list(Status_TEST_1, Status_TEST_2, Status_TEST_3, Status_TEST_4,
                                                             Status_TEST_5, Status_TEST_6, Status_TEST_7, Status_TEST_8,
                                                             Status_TEST_9, Status_TEST_10, Status_TEST_11, Status_TEST_12,
                                                             Status_TEST_13, Status_TEST_14, Status_TEST_15, Status_TEST_16,
                                                             Status_TEST_17, Status_TEST_18, Status_TEST_19, Status_TEST_20,
                                                             Status_TEST_21, Status_TEST_22, Status_TEST_23, Status_TEST_24, MergeID),
                                                        function(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24, mergeid){
                                                          temp <- c(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24)
                                                          attr(temp, "name") <- mergeid
                                                          temp
                                                        })) %>%
    dplyr::select(-(Status_TRAIN_1:SJC_TEST_imputed_24)) %>%
    dplyr::select(MergeID, GeneID, geneSymbol, chr, strand, riExonStart_0base, riExonEnd, upstreamES, upstreamEE,
                  downstreamES, downstreamEE, IncFormLen, SkipFormLen, ENSEMBL, GENENAME,
                  IJC_TRAIN, SJC_TRAIN, IncLevel_TRAIN, Status_TRAIN, PValue_TRAIN, FDR_TRAIN, Filter.Count_TRAIN,
                  IJC_TEST, SJC_TEST, IncLevel_TEST, IJC_TEST_Imputed, SJC_TEST_Imputed, IncLevel_TEST_Imputed, Status_TEST, PValue_TEST, FDR_TEST, Filter.Count_TEST)
  
  dat_traintest = ri_traintest
  rm(ri_data, ri_metadata, ri_traintest)
  gc()
  
  # Get training set
  temp_train <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TRAIN %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TRAIN[[1]], levels = c("Case", "Control")))
  
  
  # Get test set
  temp_test <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TEST_Imputed %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TEST[[1]], levels = c("Case", "Control")))
  
  
  #save datasets
  save(temp_train, temp_test, file = paste0('./Data/', base_name, "_traintest.rda"))
  
  ##### Perform Feature Screening
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status)
  
  ### Find important features via REDS in simulated data
  
  #remove columns with NA values
  if(any(is.na(X_train))){
    X_train = X_train[ , colSums(is.na(X_train)) == 0]  #%>% 
    # mutate(across(where(is.numeric), ~replace_na(., mean(., na.rm=TRUE)))) 
  }
  if(any(is.na(X_train))) stop("NA removal failed")
  
  
  # out_W = c()
  # cutoff_dat = c()
  out_M = c()
  set.seed(42)
  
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
  
  saveRDS(list(var_dat = var_dat, time = time), paste0('./Data/', base_name, "_REDS_out.RDS"))
  
  
  
  
} else if(base_name == 'a5ss'){
  # Alternative 5' splice site (A5SS) -------------------------------------------------------
  
  
  a5ss_data <- readRDS(file = paste0("./Data/HIRN/", base_name, "_data.rds"))
  a5ss_metadata <- readRDS(file = paste0("./Data/HIRN/", base_name, "_metadata.rds"))
  
  a5ss_traintest <- dplyr::left_join(a5ss_metadata, a5ss_data, by = "MergeID") %>%
    dplyr::mutate(IJC_TRAIN             = purrr::pmap(list(IJC_TRAIN_1, IJC_TRAIN_2, IJC_TRAIN_3, IJC_TRAIN_4,
                                                           IJC_TRAIN_5, IJC_TRAIN_6, IJC_TRAIN_7, IJC_TRAIN_8,
                                                           IJC_TRAIN_9, IJC_TRAIN_10, IJC_TRAIN_11, IJC_TRAIN_12,
                                                           IJC_TRAIN_13, IJC_TRAIN_14, IJC_TRAIN_15, IJC_TRAIN_16,
                                                           IJC_TRAIN_17, IJC_TRAIN_18, IJC_TRAIN_19, IJC_TRAIN_20,
                                                           IJC_TRAIN_21, IJC_TRAIN_22, IJC_TRAIN_23, IJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  IJC_TEST             = purrr::pmap(list(IJC_TEST_1, IJC_TEST_2, IJC_TEST_3, IJC_TEST_4,
                                                          IJC_TEST_5, IJC_TEST_6, IJC_TEST_7, IJC_TEST_8,
                                                          IJC_TEST_9, IJC_TEST_10, IJC_TEST_11, IJC_TEST_12,
                                                          IJC_TEST_13, IJC_TEST_14, IJC_TEST_15, IJC_TEST_16,
                                                          IJC_TEST_17, IJC_TEST_18, IJC_TEST_19, IJC_TEST_20,
                                                          IJC_TEST_21, IJC_TEST_22, IJC_TEST_23, IJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  IJC_TEST_Imputed             = purrr::pmap(list(IJC_TEST_imputed_1, IJC_TEST_imputed_2, IJC_TEST_imputed_3, IJC_TEST_imputed_4,
                                                                  IJC_TEST_imputed_5, IJC_TEST_imputed_6, IJC_TEST_imputed_7, IJC_TEST_imputed_8,
                                                                  IJC_TEST_imputed_9, IJC_TEST_imputed_10, IJC_TEST_imputed_11, IJC_TEST_imputed_12,
                                                                  IJC_TEST_imputed_13, IJC_TEST_imputed_14, IJC_TEST_imputed_15, IJC_TEST_imputed_16,
                                                                  IJC_TEST_imputed_17, IJC_TEST_imputed_18, IJC_TEST_imputed_19, IJC_TEST_imputed_20,
                                                                  IJC_TEST_imputed_21, IJC_TEST_imputed_22, IJC_TEST_imputed_23, IJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  SJC_TRAIN             = purrr::pmap(list(SJC_TRAIN_1, SJC_TRAIN_2, SJC_TRAIN_3, SJC_TRAIN_4,
                                                           SJC_TRAIN_5, SJC_TRAIN_6, SJC_TRAIN_7, SJC_TRAIN_8,
                                                           SJC_TRAIN_9, SJC_TRAIN_10, SJC_TRAIN_11, SJC_TRAIN_12,
                                                           SJC_TRAIN_13, SJC_TRAIN_14, SJC_TRAIN_15, SJC_TRAIN_16,
                                                           SJC_TRAIN_17, SJC_TRAIN_18, SJC_TRAIN_19, SJC_TRAIN_20,
                                                           SJC_TRAIN_21, SJC_TRAIN_22, SJC_TRAIN_23, SJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  SJC_TEST             = purrr::pmap(list(SJC_TEST_1, SJC_TEST_2, SJC_TEST_3, SJC_TEST_4,
                                                          SJC_TEST_5, SJC_TEST_6, SJC_TEST_7, SJC_TEST_8,
                                                          SJC_TEST_9, SJC_TEST_10, SJC_TEST_11, SJC_TEST_12,
                                                          SJC_TEST_13, SJC_TEST_14, SJC_TEST_15, SJC_TEST_16,
                                                          SJC_TEST_17, SJC_TEST_18, SJC_TEST_19, SJC_TEST_20,
                                                          SJC_TEST_21, SJC_TEST_22, SJC_TEST_23, SJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  SJC_TEST_Imputed             = purrr::pmap(list(SJC_TEST_imputed_1, SJC_TEST_imputed_2, SJC_TEST_imputed_3, SJC_TEST_imputed_4,
                                                                  SJC_TEST_imputed_5, SJC_TEST_imputed_6, SJC_TEST_imputed_7, SJC_TEST_imputed_8,
                                                                  SJC_TEST_imputed_9, SJC_TEST_imputed_10, SJC_TEST_imputed_11, SJC_TEST_imputed_12,
                                                                  SJC_TEST_imputed_13, SJC_TEST_imputed_14, SJC_TEST_imputed_15, SJC_TEST_imputed_16,
                                                                  SJC_TEST_imputed_17, SJC_TEST_imputed_18, SJC_TEST_imputed_19, SJC_TEST_imputed_20,
                                                                  SJC_TEST_imputed_21, SJC_TEST_imputed_22, SJC_TEST_imputed_23, SJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  IncLevel_TRAIN             = purrr::pmap(list(IncLevel_TRAIN_1, IncLevel_TRAIN_2, IncLevel_TRAIN_3, IncLevel_TRAIN_4,
                                                                IncLevel_TRAIN_5, IncLevel_TRAIN_6, IncLevel_TRAIN_7, IncLevel_TRAIN_8,
                                                                IncLevel_TRAIN_9, IncLevel_TRAIN_10, IncLevel_TRAIN_11, IncLevel_TRAIN_12,
                                                                IncLevel_TRAIN_13, IncLevel_TRAIN_14, IncLevel_TRAIN_15, IncLevel_TRAIN_16,
                                                                IncLevel_TRAIN_17, IncLevel_TRAIN_18, IncLevel_TRAIN_19, IncLevel_TRAIN_20,
                                                                IncLevel_TRAIN_21, IncLevel_TRAIN_22, IncLevel_TRAIN_23, IncLevel_TRAIN_24, MergeID),
                                                           function(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24, mergeid){
                                                             temp <- c(s1, s2, s3, s4, s5, s6,
                                                                       s7, s8, s9, s10, s11, s12,
                                                                       s13, s14, s15, s16, s17, s18,
                                                                       s19, s20, s21, s22, s23, s24)
                                                             attr(temp, "name") <- mergeid
                                                             temp
                                                           }),
                  IncLevel_TEST             = purrr::pmap(list(IncLevel_TEST_1, IncLevel_TEST_2, IncLevel_TEST_3, IncLevel_TEST_4,
                                                               IncLevel_TEST_5, IncLevel_TEST_6, IncLevel_TEST_7, IncLevel_TEST_8,
                                                               IncLevel_TEST_9, IncLevel_TEST_10, IncLevel_TEST_11, IncLevel_TEST_12,
                                                               IncLevel_TEST_13, IncLevel_TEST_14, IncLevel_TEST_15, IncLevel_TEST_16,
                                                               IncLevel_TEST_17, IncLevel_TEST_18, IncLevel_TEST_19, IncLevel_TEST_20,
                                                               IncLevel_TEST_21, IncLevel_TEST_22, IncLevel_TEST_23, IncLevel_TEST_24, MergeID),
                                                          function(s1, s2, s3, s4, s5, s6,
                                                                   s7, s8, s9, s10, s11, s12,
                                                                   s13, s14, s15, s16, s17, s18,
                                                                   s19, s20, s21, s22, s23, s24, mergeid){
                                                            temp <- c(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24)
                                                            attr(temp, "name") <- mergeid
                                                            temp
                                                          }),
                  IncLevel_TEST_Imputed             = purrr::pmap(list(IncLevel_TEST_imputed_1, IncLevel_TEST_imputed_2, IncLevel_TEST_imputed_3, IncLevel_TEST_imputed_4,
                                                                       IncLevel_TEST_imputed_5, IncLevel_TEST_imputed_6, IncLevel_TEST_imputed_7, IncLevel_TEST_imputed_8,
                                                                       IncLevel_TEST_imputed_9, IncLevel_TEST_imputed_10, IncLevel_TEST_imputed_11, IncLevel_TEST_imputed_12,
                                                                       IncLevel_TEST_imputed_13, IncLevel_TEST_imputed_14, IncLevel_TEST_imputed_15, IncLevel_TEST_imputed_16,
                                                                       IncLevel_TEST_imputed_17, IncLevel_TEST_imputed_18, IncLevel_TEST_imputed_19, IncLevel_TEST_imputed_20,
                                                                       IncLevel_TEST_imputed_21, IncLevel_TEST_imputed_22, IncLevel_TEST_imputed_23, IncLevel_TEST_imputed_24, MergeID),
                                                                  function(s1, s2, s3, s4, s5, s6,
                                                                           s7, s8, s9, s10, s11, s12,
                                                                           s13, s14, s15, s16, s17, s18,
                                                                           s19, s20, s21, s22, s23, s24, mergeid){
                                                                    temp <- c(s1, s2, s3, s4, s5, s6,
                                                                              s7, s8, s9, s10, s11, s12,
                                                                              s13, s14, s15, s16, s17, s18,
                                                                              s19, s20, s21, s22, s23, s24)
                                                                    attr(temp, "name") <- mergeid
                                                                    temp
                                                                  }),
                  Status_TRAIN             = purrr::pmap(list(Status_TRAIN_1, Status_TRAIN_2, Status_TRAIN_3, Status_TRAIN_4,
                                                              Status_TRAIN_5, Status_TRAIN_6, Status_TRAIN_7, Status_TRAIN_8,
                                                              Status_TRAIN_9, Status_TRAIN_10, Status_TRAIN_11, Status_TRAIN_12,
                                                              Status_TRAIN_13, Status_TRAIN_14, Status_TRAIN_15, Status_TRAIN_16,
                                                              Status_TRAIN_17, Status_TRAIN_18, Status_TRAIN_19, Status_TRAIN_20,
                                                              Status_TRAIN_21, Status_TRAIN_22, Status_TRAIN_23, Status_TRAIN_24, MergeID),
                                                         function(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24, mergeid){
                                                           temp <- c(s1, s2, s3, s4, s5, s6,
                                                                     s7, s8, s9, s10, s11, s12,
                                                                     s13, s14, s15, s16, s17, s18,
                                                                     s19, s20, s21, s22, s23, s24)
                                                           attr(temp, "name") <- mergeid
                                                           temp
                                                         }),
                  Status_TEST             = purrr::pmap(list(Status_TEST_1, Status_TEST_2, Status_TEST_3, Status_TEST_4,
                                                             Status_TEST_5, Status_TEST_6, Status_TEST_7, Status_TEST_8,
                                                             Status_TEST_9, Status_TEST_10, Status_TEST_11, Status_TEST_12,
                                                             Status_TEST_13, Status_TEST_14, Status_TEST_15, Status_TEST_16,
                                                             Status_TEST_17, Status_TEST_18, Status_TEST_19, Status_TEST_20,
                                                             Status_TEST_21, Status_TEST_22, Status_TEST_23, Status_TEST_24, MergeID),
                                                        function(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24, mergeid){
                                                          temp <- c(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24)
                                                          attr(temp, "name") <- mergeid
                                                          temp
                                                        })) %>%
    dplyr::select(-(Status_TRAIN_1:SJC_TEST_imputed_24)) %>%
    dplyr::select(MergeID, GeneID, geneSymbol, chr, strand, longExonStart_0base, longExonEnd, shortES, shortEE,
                  flankingES, flankingEE, IncFormLen, SkipFormLen, ENSEMBL, GENENAME,
                  IJC_TRAIN, SJC_TRAIN, IncLevel_TRAIN, Status_TRAIN, PValue_TRAIN, FDR_TRAIN, Filter.Count_TRAIN,
                  IJC_TEST, SJC_TEST, IncLevel_TEST, IJC_TEST_Imputed, SJC_TEST_Imputed, IncLevel_TEST_Imputed, Status_TEST, PValue_TEST, FDR_TEST, Filter.Count_TEST)
  
  
  dat_traintest = a5ss_traintest
  rm(a5ss_data, a5ss_metadata, a5ss_traintest)
  gc()
  
  # Get training set
  temp_train <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TRAIN %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TRAIN[[1]], levels = c("Case", "Control")))
  
  
  
  # Get test set
  temp_test <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TEST_Imputed %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TEST[[1]], levels = c("Case", "Control")))
  
  
  #save datasets
  save(temp_train, temp_test, file = paste0('./Data/', base_name, "_traintest.rda"))
  
  
  
  ##### Perform Feature Screening
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status)
  ### Find important features via REDS in simulated data
  
  #remove columns with NA values
  if(any(is.na(X_train))){
    X_train = X_train[ , colSums(is.na(X_train)) == 0]  #%>% 
    # mutate(across(where(is.numeric), ~replace_na(., mean(., na.rm=TRUE)))) 
  }
  if(any(is.na(X_train))) stop("NA removal failed")
  
  
  # out_W = c()
  # cutoff_dat = c()
  out_M = c()
  set.seed(42)
  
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
  
  saveRDS(list(var_dat = var_dat, time = time), paste0('./Data/', base_name, "_REDS_out.RDS"))
  
  
} else if(base_name == 'a3ss'){
  # Alternative 3' splice site (A3SS) -------------------------------------------------------
  
  
  a3ss_data <- readRDS(file = paste0("./Data/HIRN/", base_name, "_data.rds"))
  a3ss_metadata <- readRDS(file = paste0("./Data/HIRN/", base_name, "_metadata.rds"))
  
  a3ss_traintest <- dplyr::left_join(a3ss_metadata, a3ss_data, by = "MergeID") %>%
    dplyr::mutate(IJC_TRAIN             = purrr::pmap(list(IJC_TRAIN_1, IJC_TRAIN_2, IJC_TRAIN_3, IJC_TRAIN_4,
                                                           IJC_TRAIN_5, IJC_TRAIN_6, IJC_TRAIN_7, IJC_TRAIN_8,
                                                           IJC_TRAIN_9, IJC_TRAIN_10, IJC_TRAIN_11, IJC_TRAIN_12,
                                                           IJC_TRAIN_13, IJC_TRAIN_14, IJC_TRAIN_15, IJC_TRAIN_16,
                                                           IJC_TRAIN_17, IJC_TRAIN_18, IJC_TRAIN_19, IJC_TRAIN_20,
                                                           IJC_TRAIN_21, IJC_TRAIN_22, IJC_TRAIN_23, IJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  IJC_TEST             = purrr::pmap(list(IJC_TEST_1, IJC_TEST_2, IJC_TEST_3, IJC_TEST_4,
                                                          IJC_TEST_5, IJC_TEST_6, IJC_TEST_7, IJC_TEST_8,
                                                          IJC_TEST_9, IJC_TEST_10, IJC_TEST_11, IJC_TEST_12,
                                                          IJC_TEST_13, IJC_TEST_14, IJC_TEST_15, IJC_TEST_16,
                                                          IJC_TEST_17, IJC_TEST_18, IJC_TEST_19, IJC_TEST_20,
                                                          IJC_TEST_21, IJC_TEST_22, IJC_TEST_23, IJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  IJC_TEST_Imputed             = purrr::pmap(list(IJC_TEST_imputed_1, IJC_TEST_imputed_2, IJC_TEST_imputed_3, IJC_TEST_imputed_4,
                                                                  IJC_TEST_imputed_5, IJC_TEST_imputed_6, IJC_TEST_imputed_7, IJC_TEST_imputed_8,
                                                                  IJC_TEST_imputed_9, IJC_TEST_imputed_10, IJC_TEST_imputed_11, IJC_TEST_imputed_12,
                                                                  IJC_TEST_imputed_13, IJC_TEST_imputed_14, IJC_TEST_imputed_15, IJC_TEST_imputed_16,
                                                                  IJC_TEST_imputed_17, IJC_TEST_imputed_18, IJC_TEST_imputed_19, IJC_TEST_imputed_20,
                                                                  IJC_TEST_imputed_21, IJC_TEST_imputed_22, IJC_TEST_imputed_23, IJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  SJC_TRAIN             = purrr::pmap(list(SJC_TRAIN_1, SJC_TRAIN_2, SJC_TRAIN_3, SJC_TRAIN_4,
                                                           SJC_TRAIN_5, SJC_TRAIN_6, SJC_TRAIN_7, SJC_TRAIN_8,
                                                           SJC_TRAIN_9, SJC_TRAIN_10, SJC_TRAIN_11, SJC_TRAIN_12,
                                                           SJC_TRAIN_13, SJC_TRAIN_14, SJC_TRAIN_15, SJC_TRAIN_16,
                                                           SJC_TRAIN_17, SJC_TRAIN_18, SJC_TRAIN_19, SJC_TRAIN_20,
                                                           SJC_TRAIN_21, SJC_TRAIN_22, SJC_TRAIN_23, SJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  SJC_TEST             = purrr::pmap(list(SJC_TEST_1, SJC_TEST_2, SJC_TEST_3, SJC_TEST_4,
                                                          SJC_TEST_5, SJC_TEST_6, SJC_TEST_7, SJC_TEST_8,
                                                          SJC_TEST_9, SJC_TEST_10, SJC_TEST_11, SJC_TEST_12,
                                                          SJC_TEST_13, SJC_TEST_14, SJC_TEST_15, SJC_TEST_16,
                                                          SJC_TEST_17, SJC_TEST_18, SJC_TEST_19, SJC_TEST_20,
                                                          SJC_TEST_21, SJC_TEST_22, SJC_TEST_23, SJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  SJC_TEST_Imputed             = purrr::pmap(list(SJC_TEST_imputed_1, SJC_TEST_imputed_2, SJC_TEST_imputed_3, SJC_TEST_imputed_4,
                                                                  SJC_TEST_imputed_5, SJC_TEST_imputed_6, SJC_TEST_imputed_7, SJC_TEST_imputed_8,
                                                                  SJC_TEST_imputed_9, SJC_TEST_imputed_10, SJC_TEST_imputed_11, SJC_TEST_imputed_12,
                                                                  SJC_TEST_imputed_13, SJC_TEST_imputed_14, SJC_TEST_imputed_15, SJC_TEST_imputed_16,
                                                                  SJC_TEST_imputed_17, SJC_TEST_imputed_18, SJC_TEST_imputed_19, SJC_TEST_imputed_20,
                                                                  SJC_TEST_imputed_21, SJC_TEST_imputed_22, SJC_TEST_imputed_23, SJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  IncLevel_TRAIN             = purrr::pmap(list(IncLevel_TRAIN_1, IncLevel_TRAIN_2, IncLevel_TRAIN_3, IncLevel_TRAIN_4,
                                                                IncLevel_TRAIN_5, IncLevel_TRAIN_6, IncLevel_TRAIN_7, IncLevel_TRAIN_8,
                                                                IncLevel_TRAIN_9, IncLevel_TRAIN_10, IncLevel_TRAIN_11, IncLevel_TRAIN_12,
                                                                IncLevel_TRAIN_13, IncLevel_TRAIN_14, IncLevel_TRAIN_15, IncLevel_TRAIN_16,
                                                                IncLevel_TRAIN_17, IncLevel_TRAIN_18, IncLevel_TRAIN_19, IncLevel_TRAIN_20,
                                                                IncLevel_TRAIN_21, IncLevel_TRAIN_22, IncLevel_TRAIN_23, IncLevel_TRAIN_24, MergeID),
                                                           function(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24, mergeid){
                                                             temp <- c(s1, s2, s3, s4, s5, s6,
                                                                       s7, s8, s9, s10, s11, s12,
                                                                       s13, s14, s15, s16, s17, s18,
                                                                       s19, s20, s21, s22, s23, s24)
                                                             attr(temp, "name") <- mergeid
                                                             temp
                                                           }),
                  IncLevel_TEST             = purrr::pmap(list(IncLevel_TEST_1, IncLevel_TEST_2, IncLevel_TEST_3, IncLevel_TEST_4,
                                                               IncLevel_TEST_5, IncLevel_TEST_6, IncLevel_TEST_7, IncLevel_TEST_8,
                                                               IncLevel_TEST_9, IncLevel_TEST_10, IncLevel_TEST_11, IncLevel_TEST_12,
                                                               IncLevel_TEST_13, IncLevel_TEST_14, IncLevel_TEST_15, IncLevel_TEST_16,
                                                               IncLevel_TEST_17, IncLevel_TEST_18, IncLevel_TEST_19, IncLevel_TEST_20,
                                                               IncLevel_TEST_21, IncLevel_TEST_22, IncLevel_TEST_23, IncLevel_TEST_24, MergeID),
                                                          function(s1, s2, s3, s4, s5, s6,
                                                                   s7, s8, s9, s10, s11, s12,
                                                                   s13, s14, s15, s16, s17, s18,
                                                                   s19, s20, s21, s22, s23, s24, mergeid){
                                                            temp <- c(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24)
                                                            attr(temp, "name") <- mergeid
                                                            temp
                                                          }),
                  IncLevel_TEST_Imputed             = purrr::pmap(list(IncLevel_TEST_imputed_1, IncLevel_TEST_imputed_2, IncLevel_TEST_imputed_3, IncLevel_TEST_imputed_4,
                                                                       IncLevel_TEST_imputed_5, IncLevel_TEST_imputed_6, IncLevel_TEST_imputed_7, IncLevel_TEST_imputed_8,
                                                                       IncLevel_TEST_imputed_9, IncLevel_TEST_imputed_10, IncLevel_TEST_imputed_11, IncLevel_TEST_imputed_12,
                                                                       IncLevel_TEST_imputed_13, IncLevel_TEST_imputed_14, IncLevel_TEST_imputed_15, IncLevel_TEST_imputed_16,
                                                                       IncLevel_TEST_imputed_17, IncLevel_TEST_imputed_18, IncLevel_TEST_imputed_19, IncLevel_TEST_imputed_20,
                                                                       IncLevel_TEST_imputed_21, IncLevel_TEST_imputed_22, IncLevel_TEST_imputed_23, IncLevel_TEST_imputed_24, MergeID),
                                                                  function(s1, s2, s3, s4, s5, s6,
                                                                           s7, s8, s9, s10, s11, s12,
                                                                           s13, s14, s15, s16, s17, s18,
                                                                           s19, s20, s21, s22, s23, s24, mergeid){
                                                                    temp <- c(s1, s2, s3, s4, s5, s6,
                                                                              s7, s8, s9, s10, s11, s12,
                                                                              s13, s14, s15, s16, s17, s18,
                                                                              s19, s20, s21, s22, s23, s24)
                                                                    attr(temp, "name") <- mergeid
                                                                    temp
                                                                  }),
                  Status_TRAIN             = purrr::pmap(list(Status_TRAIN_1, Status_TRAIN_2, Status_TRAIN_3, Status_TRAIN_4,
                                                              Status_TRAIN_5, Status_TRAIN_6, Status_TRAIN_7, Status_TRAIN_8,
                                                              Status_TRAIN_9, Status_TRAIN_10, Status_TRAIN_11, Status_TRAIN_12,
                                                              Status_TRAIN_13, Status_TRAIN_14, Status_TRAIN_15, Status_TRAIN_16,
                                                              Status_TRAIN_17, Status_TRAIN_18, Status_TRAIN_19, Status_TRAIN_20,
                                                              Status_TRAIN_21, Status_TRAIN_22, Status_TRAIN_23, Status_TRAIN_24, MergeID),
                                                         function(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24, mergeid){
                                                           temp <- c(s1, s2, s3, s4, s5, s6,
                                                                     s7, s8, s9, s10, s11, s12,
                                                                     s13, s14, s15, s16, s17, s18,
                                                                     s19, s20, s21, s22, s23, s24)
                                                           attr(temp, "name") <- mergeid
                                                           temp
                                                         }),
                  Status_TEST             = purrr::pmap(list(Status_TEST_1, Status_TEST_2, Status_TEST_3, Status_TEST_4,
                                                             Status_TEST_5, Status_TEST_6, Status_TEST_7, Status_TEST_8,
                                                             Status_TEST_9, Status_TEST_10, Status_TEST_11, Status_TEST_12,
                                                             Status_TEST_13, Status_TEST_14, Status_TEST_15, Status_TEST_16,
                                                             Status_TEST_17, Status_TEST_18, Status_TEST_19, Status_TEST_20,
                                                             Status_TEST_21, Status_TEST_22, Status_TEST_23, Status_TEST_24, MergeID),
                                                        function(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24, mergeid){
                                                          temp <- c(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24)
                                                          attr(temp, "name") <- mergeid
                                                          temp
                                                        })) %>%
    dplyr::select(-(Status_TRAIN_1:SJC_TEST_imputed_24)) %>%
    dplyr::select(MergeID, GeneID, geneSymbol, chr, strand, longExonStart_0base, longExonEnd, shortES, shortEE,
                  flankingES, flankingEE, IncFormLen, SkipFormLen, ENSEMBL, GENENAME,
                  IJC_TRAIN, SJC_TRAIN, IncLevel_TRAIN, Status_TRAIN, PValue_TRAIN, FDR_TRAIN, Filter.Count_TRAIN,
                  IJC_TEST, SJC_TEST, IncLevel_TEST, IJC_TEST_Imputed, SJC_TEST_Imputed, IncLevel_TEST_Imputed, Status_TEST, PValue_TEST, FDR_TEST, Filter.Count_TEST)
  
  dat_traintest = a3ss_traintest
  rm(a3ss_data, a3ss_metadata, a3ss_traintest)
  gc()
  
  # Get training set
  temp_train <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TRAIN %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TRAIN[[1]], levels = c("Case", "Control")))
  
  
  
  
  # Get test set
  temp_test <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TEST_Imputed %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TEST[[1]], levels = c("Case", "Control")))
  
  
  #save datasets
  save(temp_train, temp_test, file = paste0('./Data/', base_name, "_traintest.rda"))
  
  
  ##### Perform Feature Screening
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status)
  ### Find important features via REDS in simulated data
  
  #remove columns with NA values
  if(any(is.na(X_train))){
    X_train = X_train[ , colSums(is.na(X_train)) == 0]  #%>% 
    # mutate(across(where(is.numeric), ~replace_na(., mean(., na.rm=TRUE)))) 
  }
  if(any(is.na(X_train))) stop("NA removal failed")
  
  
  # out_W = c()
  # cutoff_dat = c()
  out_M = c()
  set.seed(42)
  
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
  
  saveRDS(list(var_dat = var_dat, time = time), paste0('./Data/', base_name, "_REDS_out.RDS"))
  
  
  
} else if(base_name == 'mxe'){
  # Mutually exclusive exons (MXE) -------------------------------------------------------
  
  mxe_data <- readRDS(file = paste0("./Data/HIRN/", base_name, "_data.rds"))
  mxe_metadata <- readRDS(file = paste0("./Data/HIRN/", base_name, "_metadata.rds"))
  
  mxe_traintest <- dplyr::left_join(mxe_metadata, mxe_data, by = "MergeID") %>%
    dplyr::mutate(IJC_TRAIN             = purrr::pmap(list(IJC_TRAIN_1, IJC_TRAIN_2, IJC_TRAIN_3, IJC_TRAIN_4,
                                                           IJC_TRAIN_5, IJC_TRAIN_6, IJC_TRAIN_7, IJC_TRAIN_8,
                                                           IJC_TRAIN_9, IJC_TRAIN_10, IJC_TRAIN_11, IJC_TRAIN_12,
                                                           IJC_TRAIN_13, IJC_TRAIN_14, IJC_TRAIN_15, IJC_TRAIN_16,
                                                           IJC_TRAIN_17, IJC_TRAIN_18, IJC_TRAIN_19, IJC_TRAIN_20,
                                                           IJC_TRAIN_21, IJC_TRAIN_22, IJC_TRAIN_23, IJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  IJC_TEST             = purrr::pmap(list(IJC_TEST_1, IJC_TEST_2, IJC_TEST_3, IJC_TEST_4,
                                                          IJC_TEST_5, IJC_TEST_6, IJC_TEST_7, IJC_TEST_8,
                                                          IJC_TEST_9, IJC_TEST_10, IJC_TEST_11, IJC_TEST_12,
                                                          IJC_TEST_13, IJC_TEST_14, IJC_TEST_15, IJC_TEST_16,
                                                          IJC_TEST_17, IJC_TEST_18, IJC_TEST_19, IJC_TEST_20,
                                                          IJC_TEST_21, IJC_TEST_22, IJC_TEST_23, IJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  IJC_TEST_Imputed             = purrr::pmap(list(IJC_TEST_imputed_1, IJC_TEST_imputed_2, IJC_TEST_imputed_3, IJC_TEST_imputed_4,
                                                                  IJC_TEST_imputed_5, IJC_TEST_imputed_6, IJC_TEST_imputed_7, IJC_TEST_imputed_8,
                                                                  IJC_TEST_imputed_9, IJC_TEST_imputed_10, IJC_TEST_imputed_11, IJC_TEST_imputed_12,
                                                                  IJC_TEST_imputed_13, IJC_TEST_imputed_14, IJC_TEST_imputed_15, IJC_TEST_imputed_16,
                                                                  IJC_TEST_imputed_17, IJC_TEST_imputed_18, IJC_TEST_imputed_19, IJC_TEST_imputed_20,
                                                                  IJC_TEST_imputed_21, IJC_TEST_imputed_22, IJC_TEST_imputed_23, IJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  SJC_TRAIN             = purrr::pmap(list(SJC_TRAIN_1, SJC_TRAIN_2, SJC_TRAIN_3, SJC_TRAIN_4,
                                                           SJC_TRAIN_5, SJC_TRAIN_6, SJC_TRAIN_7, SJC_TRAIN_8,
                                                           SJC_TRAIN_9, SJC_TRAIN_10, SJC_TRAIN_11, SJC_TRAIN_12,
                                                           SJC_TRAIN_13, SJC_TRAIN_14, SJC_TRAIN_15, SJC_TRAIN_16,
                                                           SJC_TRAIN_17, SJC_TRAIN_18, SJC_TRAIN_19, SJC_TRAIN_20,
                                                           SJC_TRAIN_21, SJC_TRAIN_22, SJC_TRAIN_23, SJC_TRAIN_24, MergeID),
                                                      function(s1, s2, s3, s4, s5, s6,
                                                               s7, s8, s9, s10, s11, s12,
                                                               s13, s14, s15, s16, s17, s18,
                                                               s19, s20, s21, s22, s23, s24, mergeid){
                                                        temp <- c(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24)
                                                        attr(temp, "name") <- mergeid
                                                        temp
                                                      }),
                  SJC_TEST             = purrr::pmap(list(SJC_TEST_1, SJC_TEST_2, SJC_TEST_3, SJC_TEST_4,
                                                          SJC_TEST_5, SJC_TEST_6, SJC_TEST_7, SJC_TEST_8,
                                                          SJC_TEST_9, SJC_TEST_10, SJC_TEST_11, SJC_TEST_12,
                                                          SJC_TEST_13, SJC_TEST_14, SJC_TEST_15, SJC_TEST_16,
                                                          SJC_TEST_17, SJC_TEST_18, SJC_TEST_19, SJC_TEST_20,
                                                          SJC_TEST_21, SJC_TEST_22, SJC_TEST_23, SJC_TEST_24, MergeID),
                                                     function(s1, s2, s3, s4, s5, s6,
                                                              s7, s8, s9, s10, s11, s12,
                                                              s13, s14, s15, s16, s17, s18,
                                                              s19, s20, s21, s22, s23, s24, mergeid){
                                                       temp <- c(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24)
                                                       attr(temp, "name") <- mergeid
                                                       temp
                                                     }),
                  SJC_TEST_Imputed             = purrr::pmap(list(SJC_TEST_imputed_1, SJC_TEST_imputed_2, SJC_TEST_imputed_3, SJC_TEST_imputed_4,
                                                                  SJC_TEST_imputed_5, SJC_TEST_imputed_6, SJC_TEST_imputed_7, SJC_TEST_imputed_8,
                                                                  SJC_TEST_imputed_9, SJC_TEST_imputed_10, SJC_TEST_imputed_11, SJC_TEST_imputed_12,
                                                                  SJC_TEST_imputed_13, SJC_TEST_imputed_14, SJC_TEST_imputed_15, SJC_TEST_imputed_16,
                                                                  SJC_TEST_imputed_17, SJC_TEST_imputed_18, SJC_TEST_imputed_19, SJC_TEST_imputed_20,
                                                                  SJC_TEST_imputed_21, SJC_TEST_imputed_22, SJC_TEST_imputed_23, SJC_TEST_imputed_24, MergeID),
                                                             function(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24, mergeid){
                                                               temp <- c(s1, s2, s3, s4, s5, s6,
                                                                         s7, s8, s9, s10, s11, s12,
                                                                         s13, s14, s15, s16, s17, s18,
                                                                         s19, s20, s21, s22, s23, s24)
                                                               attr(temp, "name") <- mergeid
                                                               temp
                                                             }),
                  IncLevel_TRAIN             = purrr::pmap(list(IncLevel_TRAIN_1, IncLevel_TRAIN_2, IncLevel_TRAIN_3, IncLevel_TRAIN_4,
                                                                IncLevel_TRAIN_5, IncLevel_TRAIN_6, IncLevel_TRAIN_7, IncLevel_TRAIN_8,
                                                                IncLevel_TRAIN_9, IncLevel_TRAIN_10, IncLevel_TRAIN_11, IncLevel_TRAIN_12,
                                                                IncLevel_TRAIN_13, IncLevel_TRAIN_14, IncLevel_TRAIN_15, IncLevel_TRAIN_16,
                                                                IncLevel_TRAIN_17, IncLevel_TRAIN_18, IncLevel_TRAIN_19, IncLevel_TRAIN_20,
                                                                IncLevel_TRAIN_21, IncLevel_TRAIN_22, IncLevel_TRAIN_23, IncLevel_TRAIN_24, MergeID),
                                                           function(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24, mergeid){
                                                             temp <- c(s1, s2, s3, s4, s5, s6,
                                                                       s7, s8, s9, s10, s11, s12,
                                                                       s13, s14, s15, s16, s17, s18,
                                                                       s19, s20, s21, s22, s23, s24)
                                                             attr(temp, "name") <- mergeid
                                                             temp
                                                           }),
                  IncLevel_TEST             = purrr::pmap(list(IncLevel_TEST_1, IncLevel_TEST_2, IncLevel_TEST_3, IncLevel_TEST_4,
                                                               IncLevel_TEST_5, IncLevel_TEST_6, IncLevel_TEST_7, IncLevel_TEST_8,
                                                               IncLevel_TEST_9, IncLevel_TEST_10, IncLevel_TEST_11, IncLevel_TEST_12,
                                                               IncLevel_TEST_13, IncLevel_TEST_14, IncLevel_TEST_15, IncLevel_TEST_16,
                                                               IncLevel_TEST_17, IncLevel_TEST_18, IncLevel_TEST_19, IncLevel_TEST_20,
                                                               IncLevel_TEST_21, IncLevel_TEST_22, IncLevel_TEST_23, IncLevel_TEST_24, MergeID),
                                                          function(s1, s2, s3, s4, s5, s6,
                                                                   s7, s8, s9, s10, s11, s12,
                                                                   s13, s14, s15, s16, s17, s18,
                                                                   s19, s20, s21, s22, s23, s24, mergeid){
                                                            temp <- c(s1, s2, s3, s4, s5, s6,
                                                                      s7, s8, s9, s10, s11, s12,
                                                                      s13, s14, s15, s16, s17, s18,
                                                                      s19, s20, s21, s22, s23, s24)
                                                            attr(temp, "name") <- mergeid
                                                            temp
                                                          }),
                  IncLevel_TEST_Imputed             = purrr::pmap(list(IncLevel_TEST_imputed_1, IncLevel_TEST_imputed_2, IncLevel_TEST_imputed_3, IncLevel_TEST_imputed_4,
                                                                       IncLevel_TEST_imputed_5, IncLevel_TEST_imputed_6, IncLevel_TEST_imputed_7, IncLevel_TEST_imputed_8,
                                                                       IncLevel_TEST_imputed_9, IncLevel_TEST_imputed_10, IncLevel_TEST_imputed_11, IncLevel_TEST_imputed_12,
                                                                       IncLevel_TEST_imputed_13, IncLevel_TEST_imputed_14, IncLevel_TEST_imputed_15, IncLevel_TEST_imputed_16,
                                                                       IncLevel_TEST_imputed_17, IncLevel_TEST_imputed_18, IncLevel_TEST_imputed_19, IncLevel_TEST_imputed_20,
                                                                       IncLevel_TEST_imputed_21, IncLevel_TEST_imputed_22, IncLevel_TEST_imputed_23, IncLevel_TEST_imputed_24, MergeID),
                                                                  function(s1, s2, s3, s4, s5, s6,
                                                                           s7, s8, s9, s10, s11, s12,
                                                                           s13, s14, s15, s16, s17, s18,
                                                                           s19, s20, s21, s22, s23, s24, mergeid){
                                                                    temp <- c(s1, s2, s3, s4, s5, s6,
                                                                              s7, s8, s9, s10, s11, s12,
                                                                              s13, s14, s15, s16, s17, s18,
                                                                              s19, s20, s21, s22, s23, s24)
                                                                    attr(temp, "name") <- mergeid
                                                                    temp
                                                                  }),
                  Status_TRAIN             = purrr::pmap(list(Status_TRAIN_1, Status_TRAIN_2, Status_TRAIN_3, Status_TRAIN_4,
                                                              Status_TRAIN_5, Status_TRAIN_6, Status_TRAIN_7, Status_TRAIN_8,
                                                              Status_TRAIN_9, Status_TRAIN_10, Status_TRAIN_11, Status_TRAIN_12,
                                                              Status_TRAIN_13, Status_TRAIN_14, Status_TRAIN_15, Status_TRAIN_16,
                                                              Status_TRAIN_17, Status_TRAIN_18, Status_TRAIN_19, Status_TRAIN_20,
                                                              Status_TRAIN_21, Status_TRAIN_22, Status_TRAIN_23, Status_TRAIN_24, MergeID),
                                                         function(s1, s2, s3, s4, s5, s6,
                                                                  s7, s8, s9, s10, s11, s12,
                                                                  s13, s14, s15, s16, s17, s18,
                                                                  s19, s20, s21, s22, s23, s24, mergeid){
                                                           temp <- c(s1, s2, s3, s4, s5, s6,
                                                                     s7, s8, s9, s10, s11, s12,
                                                                     s13, s14, s15, s16, s17, s18,
                                                                     s19, s20, s21, s22, s23, s24)
                                                           attr(temp, "name") <- mergeid
                                                           temp
                                                         }),
                  Status_TEST             = purrr::pmap(list(Status_TEST_1, Status_TEST_2, Status_TEST_3, Status_TEST_4,
                                                             Status_TEST_5, Status_TEST_6, Status_TEST_7, Status_TEST_8,
                                                             Status_TEST_9, Status_TEST_10, Status_TEST_11, Status_TEST_12,
                                                             Status_TEST_13, Status_TEST_14, Status_TEST_15, Status_TEST_16,
                                                             Status_TEST_17, Status_TEST_18, Status_TEST_19, Status_TEST_20,
                                                             Status_TEST_21, Status_TEST_22, Status_TEST_23, Status_TEST_24, MergeID),
                                                        function(s1, s2, s3, s4, s5, s6,
                                                                 s7, s8, s9, s10, s11, s12,
                                                                 s13, s14, s15, s16, s17, s18,
                                                                 s19, s20, s21, s22, s23, s24, mergeid){
                                                          temp <- c(s1, s2, s3, s4, s5, s6,
                                                                    s7, s8, s9, s10, s11, s12,
                                                                    s13, s14, s15, s16, s17, s18,
                                                                    s19, s20, s21, s22, s23, s24)
                                                          attr(temp, "name") <- mergeid
                                                          temp
                                                        })) %>%
    dplyr::select(-(Status_TRAIN_1:SJC_TEST_imputed_24)) %>%
    dplyr::select(MergeID, GeneID, geneSymbol, chr, strand, X1stExonStart_0base, X2ndExonEnd,
                  X2ndExonStart_0base, X1stExonEnd, upstreamES, upstreamEE,
                  downstreamES, downstreamEE, IncFormLen, SkipFormLen, ENSEMBL, GENENAME,
                  IJC_TRAIN, SJC_TRAIN, IncLevel_TRAIN, Status_TRAIN, PValue_TRAIN, FDR_TRAIN, Filter.Count_TRAIN,
                  IJC_TEST, SJC_TEST, IncLevel_TEST, IJC_TEST_Imputed, SJC_TEST_Imputed, IncLevel_TEST_Imputed, Status_TEST, PValue_TEST, FDR_TEST, Filter.Count_TEST)
  
  dat_traintest = mxe_traintest
  rm(mxe_data, mxe_metadata, mxe_traintest)
  gc()
  
  # Get training set
  temp_train <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TRAIN %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TRAIN[[1]], levels = c("Case", "Control")))
  
  
  
  # Get test set
  temp_test <- dat_traintest %>%
    dplyr::filter(!is.na(FDR_TRAIN), Filter.Count_TRAIN == 0) %>%
    .$IncLevel_TEST_Imputed %>%
    data.frame() %>%
    setNames(lapply(., function(x){attr(x, "name")})) %>%
    dplyr::mutate(Status = factor(dat_traintest$Status_TEST[[1]], levels = c("Case", "Control")))
  
  
  #save datasets
  save(temp_train, temp_test, file = paste0('./Data/', base_name, "_traintest.rda"))
  
  
  
  ##### Perform Feature Screening
  Y_train = as.factor(as.numeric(temp_train$Status) - 1)
  X_train = temp_train %>% select(-Status)
  ### Find important features via REDS in simulated data
  
  #remove columns with NA values
  if(any(is.na(X_train))){
    X_train = X_train[ , colSums(is.na(X_train)) == 0]  #%>% 
    # mutate(across(where(is.numeric), ~replace_na(., mean(., na.rm=TRUE)))) 
  }
  if(any(is.na(X_train))) stop("NA removal failed")
  
  
  # out_W = c()
  # cutoff_dat = c()
  out_M = c()
  set.seed(42)
  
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
  
  saveRDS(list(var_dat = var_dat, time = time), paste0('./Data/', base_name, "_REDS_out.RDS"))
  
  
  
}
# -------------------------------------------------------------------------