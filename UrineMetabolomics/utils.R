# F_emp = function(x, X) (1 / length(X)) * sum(X < x) 
# Fr_emp = function(x, r, X, Y) (1 / length(X)) * sum(X[Y == r] < x) / p_r(r, Y)
# p_r = function(r, Y) (1 / length(Y)) * sum(Y == r)
# 
# MV = function(X, Y){
#   res = numeric(ncol(X))
#   for(r in unique(Y)){
#     for(p in seq_len(ncol(X))){
#       for(j in seq_len(nrow(X))){
#         res[p] = res[p] + p_r(r, Y) * (Fr_emp(X[j,p], r, X[,p], Y) - F_emp(X[j,p], X[,p]))^2
#       }
#     }
#   }
#   return(res)
# }


# MV_CI = function (x, y, return_mat = FALSE) 
# {
#   browser()
#   if (is.data.frame(x)) {
#     x <- as.matrix(x)
#   }
#   if (is.matrix(x) && ncol(x) > 1) {
#     stop("`x` should be a numeric vector")
#   }
#   else {
#     x <- drop(x)
#   }
#   n <- length(x)
#   R <- nlevels(y)
#   Y <- switch_cat_repr(y)
#   n_all <- colSums(Y)
#   mat_x <- vapply(x, function(x_i) x <= x_i, rep(1, n))
#   
#   
#   
#   F_0 <- colMeans(mat_x)
#   F_all <- crossprod(mat_x, Y) %*% diag(1/n_all)
#   # add 
#   
#   
#   mv <- sum((F_all - F_0)^2 %*% diag(n_all/n))/n
#   if (return_mat) {
#     return(list(mv = mv, mat_x = mat_x))
#   }
#   else {
#     return(mv)
#   }
# }

MV = function(X, Y){
  #gamma should be 1
  res = apply(X, 2, semidist::mv, y = as.factor(Y))
  return(res)
}

pcor = function(X, Y){
  #gamma should be 1
  res = apply(X, 2, function(x, y, method) abs(cor(x = x, y = y, method = method)), y = as.numeric(Y), method = 'pearson')
  return(res)
}

semiDist = function(X, Y){
  #gamma should = 1
  res = res = apply(X, 2, semidist::sdcov, y = as.factor(Y), type = 'U')
  return(res)
}


concord = function (X, Y) {
  X = as.matrix(X)
  n = dim(X)[1]
  p = dim(X)[2]
  B = vector(mode = "numeric", length = p)
  Yc = vector(mode = "numeric", length = n)
  Yr = unique(Y)
  Cindex = matrix(0, length(Yr), p)
  for (r in 1:length(Yr)) {
    index = which(Y == Yr[r])
    len = length(index) * (n - length(index))
    for (j in 1:p) {
      sum = 0
      for (i in index) {
        sum = sum + length(which(X[-index, j] < X[i, j]))
      }
      Cindex[r, j] = abs(sum/len - 0.5)
    }
  }
  B = apply(Cindex, 2, max)
  return(B)
}



get_mat = function(df) sapply(seq_len(nrow(df)), function(id) apply(df, 1, function(v) all(v <= df[id,])))

MC_ = function(y, x, Z){
  n = length(y)
  Y = switch_cat_repr(as.factor(y))
  n_all = colSums(Y)
  
  mat_xz = get_mat(data.frame(x, Z))
  mat_z = get_mat(data.frame(Z))
  
  F_xz = colMeans(mat_xz)
  F_z = colMeans(mat_z)
  
  F_yxz = crossprod(mat_xz, Y) %*% diag(1/n_all)
  F_yz = crossprod(mat_z, Y) %*% diag(1/n_all)
  
  mc = sum(((F_yxz * F_z)  - (F_yz * F_xz))^2 %*% diag(n_all/n))/n
  return(mc)
}

MC = function(X, Y){
  Y = as.factor(Y)
  mc_out = numeric(ncol(X))
  for(p in seq_len(ncol(X))){
    x = X[,p]
    Z = as.data.frame(X[,-p])
    mc_out[p] = MC_(Y, x, Z)
  }
  return(mc_out)
}


getW = function(X, Y, ID, method, gamma = NULL, K){
  if(is.null(gamma)){
    if(method == "concord"){
      gamma = 1.2
    } else if(method == "MV") {
      gamma = 2.2
    } else if(method == "semiDist") {
      gamma = 2.85
    } else if(method == "pcor"){
      gamma = 1/2
    } else {
      stop("Specify valid method")
    }
  }
  
  n1 = sum(ID)
  n2 = sum(!ID)
  w1 = do.call(method, list(X = X[ID,], Y = Y[ID]))
  w2 = do.call(method, list(X = X[!ID,], Y = Y[!ID]))
  
  W = ifelse(((n1 ^ gamma) * w1) > ((n2 ^ gamma) * w2), (n1 ^ gamma) * w1, -(n2 ^ gamma) * w2)
  
  # if(any(is.na(W))) browser()
  
  return(W)
}

# chooseL = function(W, alpha, eps = 0.0001, maxit = 100000){
#   t = 0
#   iter = 0
#   while(((1 + sum(W <= -t)) / max(sum(W >= -t), 1) >= alpha) & (iter <= maxit)) {
#     t = t + eps
#     iter = iter + 1
#     # alpha_est = (1 + sum(W <= -t)) / max(sum(W >= -t), 1)
#   }
#   return(list(t = t))
# }
# 
# # interpolate_midpoints = function(x) {
# #   midpoints = (x[-length(x)] + x[-1]) / 2
# #   new_vector = c(rbind(x, midpoints))
# #   return(sort(new_vector))
# # }



chooseL = function(W, alpha_vec, K){
  # W_sorted_abs = sort(abs(W_sorted))
  W_sorted = sort(abs(W))
  max_ind = length(W_sorted)
  
  emp_FPR = numeric(max_ind)
  for(i in seq_len(max_ind)){
    emp_FPR[i] = (1 + (sum(W <= -W_sorted[i]))) / (max(sum(W >= W_sorted[i]), 1))
  }
  
  t_vec = numeric(length(alpha_vec))
  empFPRID_vec = numeric(length(alpha_vec))
  # alpha_prev = 0
  for(aa in seq_along(alpha_vec)){
    if(!any(emp_FPR <= alpha_vec[aa])) {
      # t = W_sorted[which.min(emp_FPR)]
      # emp_FPR_final = min(emp_FPR)
      t_vec[aa] = Inf
      empFPRID_vec[aa] = 0
      # message(paste0("Specified FPR value not reached, using smallest discovered instead:\n",
      #                "\tt = ", t, ': FPR = ', emp_FPR_final))
      
    } else {
      empFPRID = min(which(emp_FPR <= alpha_vec[aa]))
      t_vec[aa] = W_sorted[empFPRID]
      empFPRID_vec[aa] = emp_FPR[empFPRID]
    }
    # alpha_prev = alpha_vec[aa]
  }
  
  return(list(t_vec = t_vec, empFPRID_vec = empFPRID_vec))
}



k_fold_fc = function(X, Y, alpha, method, fold_IDs, verbose = T, gamma = NULL){
  #create k folds
  K = length(fold_IDs)
  M_folds = list()
  L_folds = list()
  W_folds = list()
  alpha_folds = list()
  for(k in seq_len(K)){
    if(verbose) cat(paste0("\nFold ", k, ":\n"))
    ID_train = seq_len(nrow(X)) %in% unlist(fold_IDs[-k])
    
    if(verbose) cat(paste0("\tComputing W...\n"))
    W = getW(X, Y, ID_train, method, gamma, K)
    
    # L_vec = numeric(length(alpha))
    # alpha_est_vec = numeric(length(alpha))
    
    if(verbose) cat(paste0("\tComputing L...\n"))
    L_out = chooseL(W, alpha, K)
    
    
    # for(a in seq_along(alpha)){
    #   if(verbose) cat(paste0("\tComputing L for alpha = ", alpha[a], "...\r"))
    #   L_out = chooseL(W, alpha[a])
    #   L_vec[a] = L_out$t
    #   alpha_est_vec[a] = L_out$emp_FPR
    # }
    
    L_folds[[k]] = L_out$t_vec
    W_folds[[k]] = W
    alpha_folds[[k]] = L_out$empFPRID_vec
  }
  return(list(W_folds = W_folds, L_folds = L_folds, alpha = alpha, alpha_folds = alpha_folds))
}





screen_vars = function(X, Y, folds, screen_method, method, alpha, verbose = F, gamma = NULL){
  #checks
  if(is.null(colnames(X))){
    message("X column names is NULL. Setting to default column names")
    colnames(X) = paste0("X", seq_len(ncol(X)))
  } 
  
  
  # browser()
  out_M = c()
  
  #If repeated CV, the loop over that, else just one repetition
  if(ncol(screen_folds) == 3){
    repeats = folds$id %>% unique
  } else {
    repeats = 1
  }
  
  
  if(screen_method == "wrs") p_out = matrix(0, nrow = length(alpha) * ncol(X), ncol = 2)
  
  # loop over repeats
  for(jj in seq_along(repeats)){
    if(verbose) cat("Screening rep: ", jj, "\r")
    
    if(ncol(screen_folds) == 3){
      tmp_folds = folds %>% filter(id == repeats[jj]) %>% select(-id) %>% rename(id = id2)
    } else {
      tmp_folds = folds
    }
    fold_ids = lapply(seq_along(tmp_folds$id), function(id) which(!(seq_len(nrow(X)) %in% tmp_folds$splits[[id]]$in_id)))
    
    if(screen_method == 'REDS'){
      for(metric in method){
        fold_scr_meta = k_fold_fc(X = X,
                                  Y = Y,
                                  alpha = alpha,
                                  method = method,
                                  fold_IDs = fold_ids,
                                  verbose = FALSE,
                                  gamma = gamma)
        M = c()
        for(aa in seq_along(alpha)){
          M_folds = lapply(seq_along(fold_scr_meta$L_folds), function(ii) fold_scr_meta$W_folds[[ii]] >= fold_scr_meta$L_folds[[ii]][aa])
          M = c(M, colMeans(do.call(rbind, M_folds)) > 0.5)
        }
        
        out_M = rbind(out_M, tibble(reds_rep = jj,
                                    included = ifelse(M, 1, 0),
                                    Var = rep(colnames(X), length(alpha)),
                                    FDR = rep(alpha, each = ncol(X)),
                                    screen_method = screen_method,
                                    method = method))
      }
    } else if(screen_method == 'wrs' | screen_method == 'ttest'){
      if(screen_method == "wrs") p_vals = apply(X, 2, function(x) wilcox.test(x[which(Y == 1)], x[which(Y != 1)])$p.value) %>% p.adjust(., method = method)
      if(screen_method == "ttest") p_vals = apply(X, 2, function(x) t.test(x[which(Y == 1)], x[which(Y != 1)])$p.value) %>% p.adjust(., method = method)
      
      #p_vals = apply(X, 2, function(x) t.test(x, as.numeric(Y))$p.value) %>% p.adjust(., method = method)
      p_out[,2] = rep(alpha, each = ncol(X))
      
      for(aa in seq_along(alpha)){
        p_out[which(p_out[,2] == alpha[aa]), 1] = p_out[which(p_out[,2] == alpha[aa]), 1] + (p_vals <= alpha[aa])
      }
    }
    
  }
  
  if(screen_method == 'wrs'){
    var_dat = tibble(Var = rep(colnames(X), length(alpha)),
                     FDR = rep(alpha, each = ncol(X)),
                     screen_method = screen_method,
                     method = method,
                     included_prob = p_out[, 1] / length(repeats))
    # p_out[, 1] = p_out[, 1] / length(repeats)
    # colnames(p_out) = c("included_prob", 'FDR')
    # var_dat = var_dat %>% left_join(as_tibble(p_out), .)
  } else if(screen_method == 'REDS'){
    var_dat = out_M %>% group_by(Var, FDR, screen_method, method) %>% summarise(included_prob = mean(included))
  }
  
  return(var_dat)
}

