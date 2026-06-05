library(tidyverse)

out_files = list.files("./Out/ML_suite_res")

res = c()
for(i in seq_along(out_files)){
  res = rbind(res, readRDS(paste0('./Out/ML_suite_res/', out_files[i])))
}



# Mean Plots
metric = 'roc_auc'
ggdat = res %>% 
  filter(.metric == metric) %>% group_by(model, alpha, replicate, .metric, dataset, method, screen_method) %>%
  summarise(train = mean(mean_train),
            test = mean(test_perf)) %>%
  pivot_longer(cols = c("train", "test"),
               values_to = "Value",
               names_to = "Split") %>%
  group_by(model, alpha, .metric, dataset, Split, method, screen_method) %>%
  summarise(Value = mean(Value))


ggplot(ggdat, aes(x = alpha, y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_point() +
  geom_line() +
  facet_grid(dataset + method + screen_method~Split, scale = 'free') 





# Var Plots

# Mean Plots
metric = 'roc_auc'
ggdat = res %>% 
  filter(.metric == metric) %>% group_by(model, alpha, replicate, .metric, dataset, method, screen_method) %>%
  summarise(train = mean(mean_train),
            test = mean(test_perf)) %>%
  pivot_longer(cols = c("train", "test"),
               values_to = "Value",
               names_to = "Split") %>%
  group_by(model, alpha, .metric, dataset, Split, method, screen_method) %>%
  summarise(Value = var(Value))


ggplot(ggdat, aes(x = alpha, y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_point() +
  geom_line() +
  facet_grid(dataset + method + screen_method~Split, scale = 'free') 






# Box PLots
ggdat = res %>% 
  filter(.metric == metric) %>% group_by(model, alpha, replicate, .metric, dataset) %>%
  summarise(train = mean(mean_train),
            test = mean(test_perf)) %>%
  pivot_longer(cols = c("train", "test"),
               values_to = "Value",
               names_to = "Split")


ggplot(ggdat, aes(x = as.factor(alpha), y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_boxplot() + 
  facet_grid(dataset~Split)
