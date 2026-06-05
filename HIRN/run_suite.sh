#!/bin/bash
#SBATCH -A PPI_GRAPHMODELS
#SBATCH -p shared
#SBATCH -t 4-00:00:00
#SBATCH -N 1
#SBATCH -n 5
#SBATCH -J PPI_init_sims
#SBATCH -o ../log/init_suite.log 
#SBATCH -e ../log/init_suite.log

module load R/4.2.2p
module load gcc/13.1.0

Rscript ./apply_ml_suite.R
