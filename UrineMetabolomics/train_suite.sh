#!/bin/bash
#SBATCH -A PPI_GRAPHMODELS
#SBATCH -a 1-20
#SBATCH -t 0-48:00:00
#SBATCH -N 1
#SBATCH -J UM_6
#SBATCH -o ../log/dat6_sim_data_%a.log 
#SBATCH -e ../log/dat6_sim_data_%a.log 

module load R/4.2.2p
module load gcc/13.1.0

Rscript ./train_suite.R 6
