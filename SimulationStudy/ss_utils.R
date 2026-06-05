library(MFSIS)

MVSIS_vec = function (X, Y, nsis_vec) 
{
  browser()
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("SIRS can not implemented with object of Surv")
  }
  Fk <- function(X0, x) {
    Fk = c()
    for (i in 1:length(x)) {
      Fk[i] = sum(X0 <= x[i])/length(X0)
    }
    return(Fk)
  }
  Fkr <- function(X0, Y, yr, x) {
    Fkr = c()
    ind_yr = (Y == yr)
    for (i in 1:length(x)) {
      Fkr[i] = sum((X0 <= x[i]) * ind_yr)/sum(ind_yr)
    }
    return(Fkr)
  }
  MV <- function(X, Y) {
    Fk0 <- Fk(X, X)
    Yr <- unique(Y)
    if (length(Yr) > 15) {
      stop("A supposedly categorical variable was provided with more than 15 levels.  Did you mean to treat it as numeric?")
    }
    MVr <- c()
    for (r in 1:length(Yr)) {
      MVr[r] <- (sum(Y == Yr[r])/length(Y)) * mean((Fkr(X, 
                                                        Y, Yr[r], X) - Fk0)^2)
    }
    MV <- sum(MVr)
    return(MV)
  }
  MVy <- function(Xk) {
    MV(Xk, Y)
  }
  v <- abs(apply(X, 2, MVy))
  MWord <- order(v, decreasing = T)
  A <- match(v, v[MWord])
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}

CSIS_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  n = dim(X)[1]
  p = dim(X)[2]
  B = vector(mode = "numeric", length = p)
  Cindex = vector(mode = "numeric", length = p)
  if (n * p <= 2e+06) {
    for (i in 1:p) {
      Cindex[i] = concordancefit(Y, X[, i])$concordance
    }
  }
  else {
    cores = detectCores(logical = FALSE)
    cl = makeCluster(cores)
    registerDoParallel(cl, cores = cores)
    j = NULL
    Cindex = foreach::foreach(j = 1:p, .combine = "c", .packages = c("survival")) %dopar% 
      concordancefit(Y, X[, j])$concordance
    stopImplicitCluster()
    stopCluster(cl)
  }
  num = which(Cindex < 0.5)
  B[num] = 1 - Cindex[num]
  B[-num] = Cindex[-num]
  A = order(B, decreasing = TRUE)
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}

DCSIS_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("DCSIS can not implemented with object  of Surv")
  }
  n = dim(X)[1]
  p = dim(X)[2]
  B = matrix(1, n, 1)
  C = matrix(1, 1, p)
  sxy1 = matrix(0, n, p)
  sxy2 = matrix(0, n, p)
  sxy3 = matrix(0, n, 1)
  sxx1 = matrix(0, n, p)
  syy1 = matrix(0, n, 1)
  for (i in 1:n) {
    XX1 = abs(X - B %*% X[i, ])
    YY1 = sqrt(apply((Y - B %*% Y[i])^2, 1, sum))
    sxy1[i, ] = apply(XX1 * (YY1 %*% C), 2, mean)
    sxy2[i, ] = apply(XX1, 2, mean)
    sxy3[i, ] = mean(YY1)
    XX2 = XX1^2
    sxx1[i, ] = apply(XX2, 2, mean)
    YY2 = YY1^2
    syy1[i, ] = mean(YY2)
  }
  SXY1 = apply(sxy1, 2, mean)
  SXY2 = apply(sxy2, 2, mean) * apply(sxy3, 2, mean)
  SXY3 = apply(sxy2 * (sxy3 %*% C), 2, mean)
  SXX1 = apply(sxx1, 2, mean)
  SXX2 = apply(sxy2, 2, mean)^2
  SXX3 = apply(sxy2^2, 2, mean)
  SYY1 = apply(syy1, 2, mean)
  SYY2 = apply(sxy3, 2, mean)^2
  SYY3 = apply(sxy3^2, 2, mean)
  dcovXY = sqrt(SXY1 + SXY2 - 2 * SXY3)
  dvarXX = sqrt(SXX1 + SXX2 - 2 * SXX3)
  dvarYY = sqrt(SYY1 + SYY2 - 2 * SYY3)
  dcorrXY = dcovXY/sqrt(dvarXX * dvarYY)
  A = order(dcorrXY, decreasing = TRUE)
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}


SIRS_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("SIRS can not implemented with object of Surv")
  }
  n = dim(X)[1]
  posit = order(Y, decreasing = FALSE)
  Y = Y[posit]
  X = X[posit, ]
  xx = (X - as.matrix(rep(1, n)) %*% apply(X, 2, mean))/(as.matrix(rep(1, 
                                                                       n)) %*% apply(X, 2, sd))
  B = matrix(1, n, n)
  B[!upper.tri(B, diag = TRUE)] = 0
  USIRS = apply((t(xx) %*% B/n)^2, 1, mean)
  A = order(USIRS, decreasing = TRUE)
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}


BcorSIS_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  p = dim(X)[2]
  if (class(Y) == c("Surv")) {
    model = bcorsis(x = X, y = Y, method = "survival", d = p)
    A = model$ix
  }
  else {
    model = bcorsis(x = X, y = Y, method = "standard", d = p)
    A = model$ix
  }
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}




WLS_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("WLS can not implemented with object  of Surv")
  }
  nslice = 10
  cn1 = 0.1
  cn2 = 1
  n <- dim(X)[1]
  p <- dim(X)[2]
  h <- nslice
  if (length(table(Y) <= 10)) {
    Y = as.factor(Y)
  }
  if (is.factor(Y) == 1) {
    index <- as.numeric(factor(Y))
    nh <- summary(factor(Y))
    h <- length(nh)
  }
  if (is.factor(Y) != 1) {
    slice <- dr.slices.arc(Y, h)
    index <- slice$slice.indicator
    nh <- slice$slice.sizes
  }
  ph <- nh/n
  wls <- c()
  svdx <- svd(X)
  u <- svdx$u
  d <- svdx$d
  v <- svdx$v
  dir = min(n, p)
  w <- matrix(ncol = dir, nrow = length(nh))
  for (j in 1:dir) {
    for (i in 1:length(nh)) w[i, j] <- sum(u[, j] * (index == 
                                                       i))/nh[i]
  }
  uut <- array(dim = c(length(nh), dir, dir))
  for (i in 1:length(nh)) uut[i, , ] <- (nh[i]) * (w[i, ] %*% 
                                                     t(w[i, ]))
  for (j in 1:p) wls[j] <- t(v[j, 1:dir]) %*% colSums(uut) %*% 
    v[j, 1:dir]
  A = order(wls, decreasing = T)
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}



Kfilter_single_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  Y = as.factor(Y)
  Y.dm <- Y
  Y.dm <- as.numeric(Y.dm)
  K <- length(unique(Y.dm))
  p <- ncol(X)
  ks.stat <- matrix(0, p, K * (K - 1)/2)
  nclass <- 0
  for (j in 1:(K - 1)) {
    for (l in (j + 1):K) {
      nclass <- nclass + 1
      for (i in 1:p) {
        ks.stat[i, nclass] <- ks.test(X[Y.dm == j, i], 
                                      X[Y.dm == l, i])$statistic
      }
    }
  }
  ks.stat.max0 <- apply(ks.stat, 1, max)
  k.rank <- rank(-ks.stat.max0, ties.method = "first")
  
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =k.rank[1:n], n))
  }
  
  return(res)
}


Kfilter_fused_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  n <- nrow(X)
  p <- ncol(X)
  N <- ceiling(log(n)) - 2
  nslices <- 3:(N + 2)
  ks.stat.single <- matrix(0, N, p)
  ks.stat.max <- rep(0, p)
  for (K in nslices) {
    slicing.scheme <- quantile(Y, seq(0, 1, 1/K))
    slicing.scheme[1] <- slicing.scheme[1] - 1
    slicing.scheme[K + 1] <- slicing.scheme[K + 1] + 1
    Y.dm <- cut(Y, slicing.scheme, labels = c(1:K), right = F)
    ks.stat <- matrix(0, p, K * (K - 1)/2)
    nclass <- 0
    for (j in 1:(K - 1)) {
      for (l in (j + 1):K) {
        nclass <- nclass + 1
        for (i in 1:p) {
          ks.stat[i, nclass] <- ks.test(X[Y.dm == j, 
                                          i], X[Y.dm == l, i])$statistic
        }
      }
    }
    ks.stat.max0 <- apply(ks.stat, 1, max)
    ks.stat.single[K - 2, ] <- ks.stat.max0
    ks.stat.max <- ks.stat.max + ks.stat.max0
  }
  k.rank = rank(-ks.stat.max, ties.method = "first")
  
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =k.rank[1:n], n))
  }
  
  return(res)
}



Kfilter_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1])) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("Kfilter can not implemented with object  of Surv")
  }
  N = NULL
  nslices = NULL
  slicing.scheme = NULL
  if (length(table(Y)) <= 10) {
    Y <- factor(Y)
    obj <- Kfilter_single_vec(X = X, Y = Y, nsis_vec)
  }
  else {
    n <- nrow(X)
    if (is.null(N)) {
      N <- ceiling(log(n)) - 2
    }
    if (is.null(nslices)) {
      nslices <- 3:(N + 2)
    }
    obj <- Kfilter_fused_vec(X = X, Y = Y, nsis_vec)
  }
  return(obj)
}


PSIS_vec = function (X, Y, nsis_vec) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("SIRS can not implemented with object of Surv")
  }
  Yr = unique(Y)
  if (length(Yr) > 15) {
    stop("A supposedly categorical variable was provided with more than 15 levels!")
  }
  n = dim(X)[1]
  p = dim(X)[2]
  psis = matrix(0, p, length(Yr))
  for (k in 1:length(Yr)) {
    for (j in 1:p) {
      psis[j, k] = t(X[, j]) %*% (1 * (Y[1:n] == k))/sum(Y == 
                                                           k)
    }
  }
  settn = combn(length(Yr), 2)
  settna = settn[1, ]
  settnb = settn[2, ]
  RR = length(settna)
  r = matrix(0, p, RR)
  B = vector(mode = "numeric", length = p)
  for (j in 1:p) {
    for (i in 1:RR) {
      r[j, i] = abs(psis[j, settna[i]] - psis[j, settnb[i]])
    }
    B[j] = max(r[j, ])
  }
  A = order(B, decreasing = TRUE)
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}


CAS_vec = function (X, Y, nsis_vec) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("SIRS can not implemented with object of Surv")
  }
  Yr = unique(Y)
  if (length(Yr) > 15) {
    stop("A supposedly categorical variable was provided with more than 15 levels!")
  }
  n = dim(X)[1]
  p = dim(X)[2]
  cas = matrix(0, p, length(Yr))
  for (r in 1:length(Yr)) {
    index = which(Y == Yr[r])
    tau = 0
    for (i in index) {
      for (k in 1:n) {
        tau = tau + (X[i, ] <= X[k, ])
      }
    }
    cas[, r] = abs(tau/(n + 1)/sum(Y == Yr[r]) - 1/2)
  }
  B = apply(cas, 1, max)
  A = order(B, decreasing = TRUE)
  
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}


CISIS_vec = function (X, Y, nsis_vec) 
{
  if (dim(X)[1] != length(Y)) {
    stop("X and Y should have same number of rows!")
  }
  if (missing(X) | missing(Y)) {
    stop("The data is missing!")
  }
  if (TRUE %in% (is.na(X) | is.na(Y) | is.na(nsis_vec))) {
    stop("The input vector or matrix cannot have NA!")
  }
  if (inherits(Y, "Surv")) {
    stop("SIRS can not implemented with object of Surv")
  }
  n = dim(X)[1]
  p = dim(X)[2]
  B = vector(mode = "numeric", length = p)
  Yc = vector(mode = "numeric", length = n)
  Yr = unique(Y)
  if (length(Yr) > 15) {
    stop("A supposedly categorical variable was provided with more than 15 levels!")
  }
  Cindex = matrix(0, length(Yr), p)
  for (r in 1:length(Yr)) {
    index = which(Y == Yr[r])
    len = length(index) * (n - length(index))
    for (j in 1:p) {
      sum = 0
      for (i in index) {
        sum = sum + length(which(X[-index, j] < X[i, 
                                                  j]))
      }
      Cindex[r, j] = abs(sum/len - 0.5)
    }
  }
  B = apply(Cindex, 2, max)
  A = order(B, decreasing = TRUE)
  
  res = c()
  for(n in nsis_vec){
    res = rbind(res, data.frame(keep_id =A[1:n], n))
  }
  
  return(res)
}




MFSIS_vec = function (X, Y, nsis_vec = (dim(X)[1])/log(dim(X)[1]), method = c("SIS", 
                                                                              "SIRS", "DCSIS", "MDCSIS", "CSIS", "PCSIS", "BcorSIS", "WLS", 
                                                                              "MVSIS", "Kfilter")) 
{
  if (method == "SIS") {
    A = SIS_vec(X, Y, nsis_vec)
  }
  else if (method == "SIRS") {
    A = SIRS_vec(X, Y, nsis_vec)
  }
  else if (method == "DCSIS") {
    A = DCSIS_vec(X, as.numeric(Y), nsis_vec)
  }
  else if (method == "MDCSIS") {
    A = MDCSIS_vec(X, Y, nsis_vec)
  }
  else if (method == "CSIS") {
    A = CSIS_vec(X, Y, nsis_vec)
  }
  else if (method == "BcorSIS") {
    A = BcorSIS_vec(X, Y, nsis_vec)
  }
  else if (method == "WLS") {
    A = WLS_vec(X, Y, nsis_vec)
  }
  else if (method == "MVSIS") {
    A = MVSIS_vec(X, as.numeric(Y), nsis_vec)
  }
  else if (method == "PCSIS") {
    A = PCSIS_vec(X, Y, nsis_vec)
  }
  else if (method == "Kfilter") {
    A = Kfilter_vec(X, Y, nsis_vec)
  }
  else if (method == "PSIS") {
    A = PSIS_vec(X, Y, nsis_vec)
  }
  else if (method == "CAS") {
    A = CAS_vec(X, Y, nsis_vec)
  }
  else if (method == "CISIS") {
    A = CISIS_vec(X, Y, nsis_vec)
  }
  else {
    stop("The author has not implemented this method yet. Please email the author!")
  }
}