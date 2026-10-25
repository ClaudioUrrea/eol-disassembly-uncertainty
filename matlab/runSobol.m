function results = runSobol(N, nProducts)
%RUNSOBOL Variance-based global sensitivity analysis (Saltelli sampling,
%Jansen 1999 total-index estimator), using sobolset (Statistics and Machine
%Learning Toolbox) with MatousekAffineOwen scrambling, and parfor
%(Parallel Computing Toolbox) across the N*(k+2) model evaluations.
%
% This script mirrors python_twin/run_sobol.py term for term; results.json
% produced by the Python twin is the one reported in the manuscript, and
% this MATLAB version is provided so the author can re-run and cross-check
% the analysis in the declared R2026b environment.

if nargin < 1, N = 4096; end
if nargin < 2, nProducts = 3000; end  % products per evaluation, as in python_twin/run_sobol.py

factorNames = {'theta','sigma','psi','p_nominal','p_deg_uninformed', ...
               'p_deg_informed','r_max','human_time_scale'};
bounds = [0.05 0.50; 0.20 0.998; 0.80 0.99; 0.78 1.00; ...
          0.20 0.60; 0.60 0.95; 0 3; 0.6 1.6];
k = numel(factorNames);

sob = sobolset(2*k, 'Skip', 1e3, 'Leap', 1e2);
sob = scramble(sob, 'MatousekAffineOwen');
U = net(sob, N);
A = U(:,1:k); B = U(:,k+1:end);

scaleCol = @(col, j) bounds(j,1) + col*(bounds(j,2)-bounds(j,1));

outNames = {'cycle_time_mean','cycle_time_var','yield_nondestructive','intervention_rate'};
yA = evalBatch(A, bounds, nProducts);
yB = evalBatch(B, bounds, nProducts);

results = struct();
for i = 1:k
    ABi = A; ABi(:,i) = B(:,i);
    yABi = evalBatch(ABi, bounds, nProducts);
    for o = 1:numel(outNames)
        on = outNames{o};
        varY = var([yA.(on); yB.(on)]);
        S = (varY - 0.5*mean((yB.(on) - yABi.(on)).^2)) / varY;
        ST = 0.5*mean((yA.(on) - yABi.(on)).^2) / varY;
        results.(on).S(i) = S;
        results.(on).ST(i) = ST;
    end
end
results.factorNames = factorNames;

% Print a compact table comparable with Table 2 of the manuscript
for o = 1:numel(outNames)
    on = outNames{o};
    fprintf('\n%s (N = %d)\n', on, N);
    fprintf('  %-18s %8s %8s\n', 'factor', 'S_i', 'S_Ti');
    for i = 1:k
        fprintf('  %-18s %8.3f %8.3f\n', factorNames{i}, results.(on).S(i), results.(on).ST(i));
    end
end
end

function y = evalBatch(U, bounds, nProducts)
N = size(U,1);
k = size(U,2);
ct_mean = zeros(N,1); ct_var = zeros(N,1);
yieldv = zeros(N,1); interv = zeros(N,1);
parfor i = 1:N
    p = struct();
    p.theta = bounds(1,1)+U(i,1)*(bounds(1,2)-bounds(1,1));
    p.sigma = bounds(2,1)+U(i,2)*(bounds(2,2)-bounds(2,1));
    p.psi = bounds(3,1)+U(i,3)*(bounds(3,2)-bounds(3,1));
    p.p_nominal = bounds(4,1)+U(i,4)*(bounds(4,2)-bounds(4,1));
    p.p_deg_uninformed = bounds(5,1)+U(i,5)*(bounds(5,2)-bounds(5,1));
    p.p_deg_informed = bounds(6,1)+U(i,6)*(bounds(6,2)-bounds(6,1));
    p.r_max = round(bounds(7,1)+U(i,7)*(bounds(7,2)-bounds(7,1)));
    p.human_time_scale = bounds(8,1)+U(i,8)*(bounds(8,2)-bounds(8,1));
    p.p_nominal = max(p.p_nominal, p.p_deg_informed);
    o = simulateCell(p, nProducts, i);
    ct_mean(i) = mean(o.cycle_time);
    ct_var(i) = var(o.cycle_time);
    yieldv(i) = mean(o.nondestructive);
    interv(i) = mean(o.human_intervened);
end
y.cycle_time_mean = ct_mean; y.cycle_time_var = ct_var;
y.yield_nondestructive = yieldv; y.intervention_rate = interv;
end
