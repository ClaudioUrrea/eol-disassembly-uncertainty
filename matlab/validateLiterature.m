function out = validateLiterature()
%VALIDATELITERATURE Directional check against Ueda et al. 2024 (smartphones,
%low-degradation archetype) and Ishikura et al. 2026 (AC units, high-
%degradation archetype). See Section 4.6 of the manuscript for the scope of this check
%(direction and order of magnitude, not point-value reproduction).
p = params_baseline();
pLow = p; pLow.theta = 0.10; pLow.sigma = 0.95;
pHigh = p; pHigh.theta = 0.40; pHigh.sigma = 0.95;
oLow = simulateCell(pLow, 20000, 10);
oHigh = simulateCell(pHigh, 20000, 11);
out.completion_low = 1 - mean(oLow.human_intervened);
out.completion_high = 1 - mean(oHigh.human_intervened);
out.model_gap_points = 100*(out.completion_low - out.completion_high);
out.literature_gap_points = 10.0; % Ueda 88.3% (Wilson 86.4-90.0) - Ishikura 78.3% (70.1-84.8)
disp(out);
end
