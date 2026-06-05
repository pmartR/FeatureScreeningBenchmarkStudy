pacman::p_load(tidyverse, 
               tidymodels,
               doRNG,
               parallel,
               doParallel,
               foreach)

here::i_am("Code/train_suite.R")

source(here::here("Code", "utils.R"))


# set.seed(10)
n = 50
p = 5000
p_imp = 20
beta_vec = rep(1, p_imp)
noise_sd = 0.5

X = matrix(rnorm(n * p), n, p)
mu = X[,seq_len(p_imp)] %*% beta_vec
Y_prob = 1 / (1 + exp(-mu + rnorm(n, 0, noise_sd)))


Y = ifelse(Y_prob > 0.5, 1, 0)
tmp_df = data.frame(Y, X)


alpha_vec = alpha_vec = seq(0, 1, by = 0.01)
reds_reps = 1
nFolds = 3


screen_folds = vfold_cv(data = tmp_df,
                        # strata = Status, #Group by case control pairs
                        v = nFolds,
                        repeats = reds_reps,
                        strata = Y)





wrs_b_dat = screen_vars(X = X, 
                        Y = Y, 
                        folds = screen_folds, 
                        screen_method = 'wrs',
                        method = 'bonferroni', 
                        alpha = alpha_vec, 
                        verbose = T)

wrs_h_dat = screen_vars(X = X, 
                        Y = Y, 
                        folds = screen_folds, 
                        screen_method = 'wrs',
                        method = 'hochberg', 
                        alpha = alpha_vec, 
                        verbose = T)

wrs_n_dat = screen_vars(X = X, 
                        Y = Y, 
                        folds = screen_folds, 
                        screen_method = 'wrs',
                        method = 'none', 
                        alpha = alpha_vec, 
                        verbose = T)

wrs_bh_dat = screen_vars(X = X, 
                         Y = Y, 
                         folds = screen_folds, 
                         screen_method = 'wrs',
                         method = 'BH', 
                         alpha = alpha_vec, 
                         verbose = T)

pcor_dat = screen_vars(X = X, 
                       Y = Y, 
                       folds = screen_folds, 
                       screen_method = 'REDS',
                       method = 'pcor', 
                       alpha = alpha_vec, 
                       verbose = T,
                       gamma = 1.25)

MV_dat = screen_vars(X = X, 
                     Y = Y, 
                     folds = screen_folds, 
                     screen_method = 'REDS',
                     method = 'MV', 
                     alpha = alpha_vec, 
                     verbose = T)

concord_dat = screen_vars(X = X, 
                     Y = Y, 
                     folds = screen_folds, 
                     screen_method = 'REDS',
                     method = 'concord', 
                     alpha = alpha_vec, 
                     verbose = T)

# Var Type Data
var_dat = data.frame(Var = paste0('X', seq_len(p)), Type = c(rep(1, p_imp), rep(0, p - p_imp)))


# Variable trajectory
# ggdat = rbind(MV_dat, pcor_dat, wrs_b_dat, wrs_h_dat, wrs_n_dat, wrs_bh_dat, concord_dat) %>% left_join(., var_dat)
# ggplot(ggdat, aes(x = FDR, y = included_prob, color = as.factor(Type), group = Var)) + geom_line() + facet_wrap(~method, scales = 'free') + theme(legend.position = 'None')




# Proportion of variables included, colored by true (1) or noise (0) variable
# ggdat2 = ggdat %>% group_by(FDR, screen_method, method, Type) %>% mutate(nn = 1) %>% summarise(n_vars = sum(included_prob > 0.5) / sum(nn))
# ggplot(ggdat2, aes(x = FDR, y = n_vars, color = as.character(Type))) + geom_line() + facet_wrap(~method, scales = 'free')



# FDR vs TPR plot
ggdat = rbind(MV_dat, pcor_dat, wrs_b_dat, wrs_h_dat, wrs_n_dat, wrs_bh_dat, concord_dat) %>% left_join(., var_dat)
ggdat3 = ggdat %>% mutate(den = ifelse(Type == 1, p_imp, p - p_imp)) %>% group_by(FDR, screen_method, method, Type) %>% summarise(Value = sum(included_prob > 0.5) / mean(den))
ggplot(ggdat3, aes(x = FDR, y = Value, color = as.factor(Type))) + geom_line() + facet_wrap(~method, scales = 'free')








