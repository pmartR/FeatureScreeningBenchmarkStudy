library(tidyverse)

here::i_am("Code/simulate_data")

p_imp = 50
p = 1000
p_null = p - p_imp
n = 50
signal = 1

X_null = matrix(rnorm(p_null * n), nrow = n, ncol = p_null)
X_imp = matrix(rnorm(p_imp * n), nrow = n, ncol = p_imp)
beta = rep(signal, p_imp)
link_fn = function(x) 1 / (1 + exp(x))


mu = link_fn(X_imp %*% beta)

Y = rbinom(n, 1, mu)


Y
