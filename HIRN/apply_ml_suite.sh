#!/bin/bash
#SBATCH -A PPI_GRAPHMODELS
#SBATCH -a 1-20
#SBATCH -t 0-24:00:00
#SBATCH -N 1
#SBATCH -J HIRN
#SBATCH -o ../log/ml1_%a.log 
#SBATCH -e ../log/ml1_%a.log 

module load R/4.2.2p
module load gcc/13.1.0

Rscript --max-ppsize=500000 ./apply_ml_suite.R 1
