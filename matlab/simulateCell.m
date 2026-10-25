function out = simulateCell(p, nProducts, rngSeed)
%SIMULATECELL Stochastic discrete-event model of a human-robot disassembly
%cell. Mirrors python_twin/simulate_cell.py term by term (random streams
%differ, so results agree within Monte Carlo error). Requires the
%Statistics and Machine Learning Toolbox (gamrnd).
%
% Usage:
%   out = simulateCell(p, nProducts, rngSeed)
%   simulateCell              % no arguments: baseline, 20000 products, seed 1000
%
% p: struct with fields theta, sigma, psi, p_nominal, p_deg_uninformed,
%    p_deg_informed, r_max, human_time_scale (see params_baseline.m)
% nProducts: number of products to simulate
% rngSeed: RNG seed (integer)
%
% out: struct with cycle_time, nondestructive, human_intervened (per product)

if nargin < 1 || isempty(p), p = params_baseline(); end
if nargin < 2 || isempty(nProducts), nProducts = 20000; end
if nargin < 3, rngSeed = 1000; end
rng(rngSeed);

J = 5;                      % joints per product
missingFrac = 0.10;

% Real UR10e motion-timing distributions (RoboDK extract_motion_times.py),
% per-segment Gamma(alpha,scale) parameters, seconds. Mirrors
% python_twin/simulate_cell.py MOTION_TIME_PARAMS exactly.
motionAlpha = [3572.51, 2427.35, 939.061, 2139.83];  % Approach, Grasp, Extract, Retract
motionScale = [0.000142997, 0.000150703, 0.000247821, 0.000167405];

humanLow = 60.0; humanHigh = 300.0;
humanSuccessND = 0.97;

nJoints = nProducts * J;

nonNominal = rand(nJoints,1) < p.theta;
isMissing  = nonNominal & (rand(nJoints,1) < missingFrac);
isDegraded = nonNominal & ~isMissing;
trueNonNom = isDegraded | isMissing;

flag = false(nJoints,1);
flag(trueNonNom) = rand(sum(trueNonNom),1) < p.sigma;
nomMask = ~trueNonNom;
flag(nomMask) = rand(sum(nomMask),1) >= p.psi;

cycleTime = zeros(nJoints,1);
nondestructive = true(nJoints,1);
humanIntervened = false(nJoints,1);

cycleTime(isMissing) = gamrnd(motionAlpha(1), motionScale(1)*0.5, sum(isMissing), 1);

active = ~isMissing;
pSuccess = zeros(nJoints,1);
pSuccess(nomMask) = p.p_nominal;
degFlagged   = isDegraded & flag;
degUnflagged = isDegraded & ~flag;
pSuccess(degFlagged)   = p.p_deg_informed;
pSuccess(degUnflagged) = p.p_deg_uninformed;

idxActive = find(active);
nActive = numel(idxActive);
pActive = pSuccess(idxActive);
maxAttempts = round(p.r_max) + 1;

u = rand(maxAttempts, nActive);
successMat = u < repmat(pActive', maxAttempts, 1);
anySuccess = any(successMat,1);
[~, firstSucc] = max(successMat,[],1);
nAttempts = maxAttempts * ones(1, nActive);
nAttempts(anySuccess) = firstSucc(anySuccess);

% Task time = sum of the four fitted motion segments; every retry repeats it.
taskTime = zeros(nActive, 1);
for s = 1:4
    taskTime = taskTime + gamrnd(motionAlpha(s), motionScale(s), nActive, 1);
end
cycleTime(idxActive) = taskTime .* nAttempts';

needsHuman = idxActive(~anySuccess);
humanIntervened(needsHuman) = true;
nH = numel(needsHuman);
if nH > 0
    hTime = (humanLow + (humanHigh-humanLow)*rand(nH,1)) * p.human_time_scale;
    cycleTime(needsHuman) = cycleTime(needsHuman) + hTime;
    hSuccess = rand(nH,1) < humanSuccessND;
    nondestructive(needsHuman) = hSuccess;
end

cycleTimeP = sum(reshape(cycleTime, J, nProducts), 1)';
nondestructiveP = all(reshape(nondestructive, J, nProducts), 1)';
humanP = any(reshape(humanIntervened, J, nProducts), 1)';

out.cycle_time = cycleTimeP;
out.nondestructive = nondestructiveP;
out.human_intervened = humanP;
end
