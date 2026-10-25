function out = runMonteCarlo(nProducts, seed)
%RUNMONTECARLO Baseline Monte Carlo run at params_baseline(), reporting the
%three system outputs (cycle time, non-destructive yield, intervention rate).
if nargin < 1, nProducts = 20000; end
if nargin < 2, seed = 1000; end
p = params_baseline();
o = simulateCell(p, nProducts, seed);
out.cycle_time_mean = mean(o.cycle_time);
out.cycle_time_var = var(o.cycle_time);
out.cycle_time_p95 = prctile(o.cycle_time, 95);
out.yield_nondestructive = mean(o.nondestructive);
out.intervention_rate = mean(o.human_intervened);
disp(out);
end
