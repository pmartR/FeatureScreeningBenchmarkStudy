#!/bin/bash
#SBATCH -A PPI_GRAPHMODELS
#SBATCH -a 3-50
#SBATCH -t 0-24:00:00
#SBATCH -N 1
#SBATCH -J TEDDY_suite_1
#SBATCH -o ../log/ml_suite1_%a.log 
#SBATCH -e ../log/ml_suite1_%a.log 

module load R/4.2.2p
module load gcc/13.1.0

Rscript ./apply_ml_suite.R 1
