#!/bin/bash
#SBATCH -A PPI_GRAPHMODELS
#SBATCH -p shared
#SBATCH -a 1-20
#SBATCH -t 0-04:00:00
#SBATCH -n 1
#SBATCH -J HIRN
#SBATCH -o ../log/screen1_%a.log 
#SBATCH -e ../log/screen1_%a.log 

module load R/4.2.2p
module load gcc/13.1.0

Rscript ./create_screen_sets.R 1
