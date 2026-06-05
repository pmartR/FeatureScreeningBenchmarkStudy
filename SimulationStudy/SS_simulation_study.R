library(tidyverse)
library(tidymodels)
library(MFSIS)
library(survival)
library(Ball)

here::i_am("./Code/simulate_data.R")

source(here::here("Code", "ss_utils.R"))

#Global parameters
signal = 1
p_imp = 50
link_fn = function(x) 1 / (1 + exp(x))
metric_vec =  c("BcorSIS", "WLS", "MVSIS", "Kfilter","PSIS","CAS","CISIS")
metric_vec = c("SIRS", "DCSIS", "CSIS", "BcorSIS", "WLS", "MVSIS", "Kfilter", "PSIS", "CAS", "CISIS")
p_imp_cor = 0.2

#Simulation parameters to vary
n_vec = c(10, 25, 50, 100)
p_vec = c(1000, 2000, 5000)
n_keep_prop = seq(0.05, 1, by = 0.05)

sim_scens = expand.grid(n = n_vec, p = p_vec)
n_reps = 100

set.seed(42)

res = c()
for(r in seq_len(n_reps)){
  for(j in seq_len(nrow(sim_scens))){
    #Set scenario parameters
    n = sim_scens$n[j]
    p = sim_scens$p[j]
    n_keep_vec = p * n_keep_prop
    cor_matrix <- matrix(p_imp_cor, nrow = p_imp, ncol = p_imp)
    diag(cor_matrix) <- 1
    
    #Simulate data here
    p_null = p - p_imp
    X_null = matrix(rnorm(p_null * n), nrow = n, ncol = p_null)
    X_imp = MASS::mvrnorm(n = n, mu = rep(0, p_imp), Sigma = cor_matrix)
    X = cbind(X_imp, X_null)
    beta = rep(signal, p_imp)
    mu = link_fn(X_imp %*% beta)
    Y = rbinom(n, 1, mu)
    
    full_df = data.frame(Y = Y, X)
    
    #Perform screening methods here
    for(m in metric_vec){
      start_time = Sys.time()
      keep_id = MFSIS_vec(X = as.matrix(X), Y = as.factor(Y + 1), method = m, nsis_vec = n_keep_vec)
      # keep_id = MFSIS::MFSIS(X = X, Y = Y, method = m)
      end_time = Sys.time()
      cat("Replicate: ", r, ", Scenario: ", j, ", Method: ", m, "\n")
      keep_id
      difftime(end_time, start_time, units = 'mins')
      
      res = data.frame(Vars = rep(paste0("X", seq_len(p)), length(n_keep_vec)),
                       keep_id = rep(seq_len(p), length(n_keep_vec)),
                       n = rep(n_keep_vec, each = p)) %>% 
        full_join(., keep_id %>% mutate(keep = 1), by = c("n", 'keep_id')) %>%
        mutate(keep = ifelse(is.na(keep), 0, 1)) %>%
        rename(n_keep = n,
               Var_ID = keep_id) %>%
        mutate(true = ifelse(Var_ID %in% seq_len(p_imp), 1, 0)) %>%
        group_by(n_keep, true) %>% 
        mutate(correct = (keep == true), nn = 1) %>% 
        summarise(Value = sum(correct) / sum(nn)) %>%
        mutate(Value = ifelse(true, Value, 1 - Value)) %>%
        mutate(Metric = ifelse(true, "TPR", "FPR")) %>%
        mutate(score = m, 
               n = n, 
               p = p, 
               n_keep = n_keep,
               replicate = r, 
               time = difftime(end_time, start_time, units = 'mins')) %>% 
        rbind(res, .)
      
    }
    
    saveRDS(res, here::here("Data", "SS_sim_res_wcor.RDS"))
  }
}

