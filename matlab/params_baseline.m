function p = params_baseline()
%PARAMS_BASELINE Baseline (mid-point) parameter set; ranges in Table 1 of the manuscript.
p.theta = 0.20;
p.sigma = 0.85;
p.psi = 0.90;
p.p_nominal = 0.90;
p.p_deg_uninformed = 0.38;   % anchor: Li J. et al. 2026, Symmetry 18, 981
p.p_deg_informed = 0.88;     % anchor: Li J. et al. 2026, Symmetry 18, 981
p.r_max = 2;
p.human_time_scale = 1.0;
end
