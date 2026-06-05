library(tidyverse)

res <- readRDS("~/Library/CloudStorage/OneDrive-PNNL/workVault2.0/Projects/teddy/workspace/Code/UM_application/Out/gamma_sim_res.RDS")



#line plot
ggdat = res %>% 
  filter(n == 100 & p == 500) %>% 
  group_by(FDR, screen_method, method, Type, gamma, reds_reps, nFolds) %>% 
  summarise(Value = median(Value))
ggplot(ggdat, aes(x = FDR, y = Value, color = as.factor(gamma))) + geom_line() + facet_grid(method~Type) + geom_abline(slope=1, intercept=0)





#boxplot
ggdat = res %>% filter(nFolds == 3 & reds_reps == 1)
ggplot(ggdat, aes(x = as.factor(FDR), y = Value, color = as.factor(gamma))) + geom_boxplot() + facet_grid(method~Type) + geom_abline(slope=1, intercept=0)






library(tidyverse)

res <- readRDS("~/Library/CloudStorage/OneDrive-PNNL/workVault2.0/Projects/teddy/workspace/Code/UM_application/Out/gamma_sim_res.RDS")


ggplot(res, aes(y = Value, x = as.factor(gamma), color = Method)) + geom_boxplot()
