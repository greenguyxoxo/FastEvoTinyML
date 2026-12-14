Modification of the original EvoPress (2025), optimized with some speedup methods to achieve a new state of the art. 

Findings: 
-Prefix caching and optimized stopping points achieved a large speedup on the same benchmarks
-Restarts helped improve the candidate diversity, leading to a lower KL across benchmarks
-We found a correction to the original EvoPress' papers claims about the linearity of the search space

Scripts: 

cd ~/EvoPress
module load miniforge && conda activate evopress
VARIANTS="FR" BUDGET_MIN=17 bash scripts/submit_fastevo_dr.sh

cat runs/fastevo_dr_compare_all.txt
