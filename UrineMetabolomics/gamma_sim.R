pacman::p_load(tidyverse, 
               tidymodels,
               doRNG,
               parallel,
               doParallel,
               foreach)

here::i_am("Code/train_suite.R")

source(here::here("Code", "utils.R"))




alpha_vec = alpha_vec = seq(0, 1, by = 0.025)


gamma_vec = seq(1, 3, by = 0.1)
n_vec = c(50, 100, 200)
p_vec = c(500, 1000)
fold_vec = 3
repeats_vec = 1


scens = expand.grid(gamma_vec, 
                    n_vec, 
                    p_vec,
                    fold_vec,
                    repeats_vec)
nreps = 10

set.seed(10)

out = c()


for(ii in seq_len(nrow(scens))){
  cat('Scenario', ii, ' out of ', nrow(scens), '\n')
  for(rr in seq_len(nreps)){
    cat('Replicate ', rr, '\n')
    
    
    gamma = scens[ii,1]
    n = scens[ii,2]
    p = scens[ii,3]
    nFolds = scens[ii,4]
    reds_reps = scens[ii,5]
    
    # set.seed(10)
    p_imp = 25
    beta_vec = rep(10, p_imp)
    
    X = matrix(rnorm(n * p), n, p)
    mu = X[,seq_len(p_imp)] %*% beta_vec
    Y_prob = 1 / (1 + exp(-mu))
    
    # Y = mu
    Y = ifelse(Y_prob > 0.5, 1, 0)
    tmp_df = data.frame(Y, X)
    
    
    
    screen_folds = vfold_cv(data = tmp_df,
                            # strata = Status, #Group by case control pairs
                            v = nFolds,
                            repeats = reds_reps,
                            strata = Y)
    
    # W_MV = getW(X, Y, ID, 'MV', gamma)
    # prop_MV = sum(W_MV > 0) / sum(W_MV < 0)
    
    
    # W_CC = getW(X, Y, ID, 'concord', gamma)
    # prop_CC = sum(W_CC > 0) / sum(W_CC < 0)
    # out = rbind(out, data.frame(Value = c(prop_MV, prop_CC), Method = c("MV", "CC"), rep = rr, gamma = gamma, nFolds = nFolds, reds_reps = reds_reps, p = p, n = n))
    
    
    MV_dat = screen_vars(X = X,
                         Y = Y,
                         folds = screen_folds,
                         screen_method = 'REDS',
                         method = 'MV',
                         alpha = alpha_vec,
                         verbose = T,
                         gamma = gamma)
    
    concord_dat = screen_vars(X = X,
                              Y = Y,
                              folds = screen_folds,
                              screen_method = 'REDS',
                              method = 'concord',
                              alpha = alpha_vec,
                              verbose = T,
                              gamma = gamma)
    
    var_dat = data.frame(Var = paste0('X', seq_len(p)), Type = c(rep(1, p_imp), rep(0, p - p_imp)))
    tmp = rbind(MV_dat, concord_dat) %>% left_join(., var_dat)
    tmp = tmp %>% mutate(den = ifelse(Type == 1, p_imp, p - p_imp)) %>% group_by(FDR, screen_method, method, Type) %>% summarise(Value = sum(included_prob > 0.5) / mean(den)) %>%
      mutate(rep = rr,
             gamma = gamma,
             reds_reps = reds_reps,
             nFolds = nFolds,
             n = n,
             p = p)
    out = rbind(out, tmp)
    
    
    
    saveRDS(out, here::here("Out", "gamma_sim_res.RDS"))
  }
}






