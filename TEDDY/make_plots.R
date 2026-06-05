library(tidyverse)
here::i_am("Code/make_plots.R")


out_files = list.files(here::here("Out", "ML_suite_res"))

res = c()
for(i in seq_along(out_files)){
  res = rbind(res, readRDS(here::here("Out", "ML_suite_res", out_files[i])))
}

# Specify Metric
metric = 'roc_auc'


# Mean Plot
ggdat = res %>% 
  filter(.metric == metric) %>% group_by(model, alpha, replicate, .metric, comparison, method, screen_method) %>%
  summarise(train = mean(mean_train),
            test = mean(test_perf)) %>%
  pivot_longer(cols = c("train", "test"),
               values_to = "Value",
               names_to = "Split") %>%
  group_by(model, alpha, .metric, comparison, Split, method, screen_method) %>%
  summarise(Value = mean(Value))



ggplot(ggdat, aes(x = as.factor(alpha), y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_point() +
  geom_line() + 
  facet_grid(method + screen_method  + comparison~Split)

ggplot(ggdat, aes(x = alpha, y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_point() +
  geom_line() +
  facet_grid(method + screen_method  + comparison~Split)


# Variance Plot
ggdat = res %>% 
  filter(.metric == metric) %>% group_by(model, alpha, replicate, .metric, comparison, method, screen_method) %>%
  summarise(train = mean(mean_train),
            test = mean(test_perf)) %>%
  pivot_longer(cols = c("train", "test"),
               values_to = "Value",
               names_to = "Split") %>%
  group_by(model, alpha, .metric, comparison, Split, method, screen_method) %>%
  summarise(Value = var(Value))

ggplot(ggdat, aes(x = alpha, y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_point() +
  geom_line() +
  facet_grid(method + screen_method  + comparison~Split)





# Boxplots
ggdat = res %>% 
  filter(.metric == metric) %>% group_by(model, alpha, replicate, .metric, comparison) %>%
  summarise(train = mean(mean_train),
            test = mean(test_perf)) %>%
  pivot_longer(cols = c("train", "test"),
               values_to = "Value",
               names_to = "Split")


ggplot(ggdat, aes(x = as.factor(alpha), y = Value, color = model, linetype = Split, pch = Split)) + 
  geom_boxplot() + 
  facet_grid(comparison~Split)








