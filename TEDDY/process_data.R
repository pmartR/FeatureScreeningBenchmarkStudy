library(tidyverse)
library(pmartR)
library(mvdalab)

here::i_am('./Code/process_data.R')

edata = read.csv("Data/TEDDY_Disco_Data_v2.csv")
fdata = read.csv("Data/TEDDY_Disco_fdata.csv")
emeta = read.csv("Data/TEDDY_Disco_emeta.csv")

#Filter anyone with an rmd pvalue < 0.0001 using the Group_ID as outliers
#Channel 121 is the reference pool in each set

# Create pmartR Object
pepdat1 = as.isobaricpepData(e_data      = edata,
                             f_data      = fdata,
                             e_meta      = emeta,
                             edata_cname = "Peptide",
                             fdata_cname = "Set_SampleID",
                             emeta_cname = "Protein"
                             )

pepdat1$f_data = pepdat1$f_data %>% select(-MaskID, -SampleMaskID, -discovery_phase_flag, -discovery_set) %>% distinct()


# Filter contaminants 
contam_prots = emeta %>% filter(grepl("Contam", Protein)) %>% pluck('Protein')
contam_filt  = custom_filter(pepdat1, e_meta_remove = contam_prots)
pepdata2     = applyFilt(contam_filt, pepdat1)

# Log2 Transform and normalize
pepdata2 = edata_transform(pepdata2, 'log2')

pepdata3 = normalize_isobaric(omicsData       = pepdata2, 
                              exp_cname       = "Set", 
                              channel_cname   = "Channel", 
                              refpool_channel = "121",
                              apply_norm      = T)

pepdata3 = normalize_global(omicsData  = pepdata3,
                            subset_fn  = 'all',
                            norm_fn    = "median",
                            apply_norm = T)

# Remove samples not present in e_data
fdata_samps = pepdata3$f_data %>% pluck("Set_SampleID") %>% unique
edata_samps = pepdata3$e_data %>% select(-Peptide) %>% names

# No such removal needed
all(edata_samps %in% fdata_samps)
all(fdata_samps %in% edata_samps)


# Remove sparsely observed peptides
pepdata3 = group_designation(omicsData    = pepdata3,
                             main_effects = 'Group_ID')
mol_filt = molecule_filter(omicsData  = pepdata3)
pepdata3 = applyFilt(mol_filt, pepdata3, min_num = (ncol(pepdata3$e_data) + 1) / 2)



# Check for sample outliers via PCA and remove them

# Checking for Global Outliers:
global_pca = dim_reduction(pepdata3)
plot(global_pca, interactive = T)

# Just filter samples outside of a circle defined by radius 45
rm_samples = global_pca$SampleID[sqrt(global_pca$PC1^2 + global_pca$PC2^2) > 40]
pepdata4 = applyFilt(custom_filter(pepdata3, f_data_remove = rm_samples), pepdata3)


# Some interesting separation here...
  # This is okay since the samples and plexes are randomized across channels
  # No correction needed
global_pca_filt = dim_reduction(pepdata4)
plot(global_pca_filt, interactive = F, color_by = "Channel", omicsData = pepdata4)


# Imputation then roll-up


imp_res = mvdalab::imputeEM(pepdata4$e_data %>% select(-Peptide))

pepdata5 = pepdata4
pepdata5$e_data[,-which(names(pepdata5$e_data) == 'Peptide')] = imp_res$Imputed.DataFrames[[1]]


protdata = pmartR::protein_quant(pepdata5, method = 'rrollup')

saveRDS(protdata, here::here('Data', "imputed_protdata_lessMI.RDS"))





