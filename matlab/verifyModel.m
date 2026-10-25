function verifyModel()
%VERIFYMODEL Five verification checks, mirroring python_twin/verify_model.py.
p = params_baseline();

% Mean per-joint task time under the RoboDK-measured segment distributions.
motionAlpha = [3572.51, 2427.35, 939.061, 2139.83];
motionScale = [0.000142997, 0.000150703, 0.000247821, 0.000167405];
meanTaskTime = sum(motionAlpha .* motionScale);

% Check 1: theta = 0 => sigma/psi must not affect intervention rate
p0 = p; p0.theta = 0;
p0hi = p0; p0hi.sigma = 0.99;
p0lo = p0; p0lo.sigma = 0.20;
ohi = simulateCell(p0hi, 200000, 1);
olo = simulateCell(p0lo, 200000, 2);
diff1 = abs(mean(ohi.human_intervened) - mean(olo.human_intervened));
fprintf('Check 1 (theta=0): intervention-rate difference = %.5f (expect ~0)\n', diff1);

% Check 2: retry sanity under full degradation
p2 = p; p2.theta = 1.0;
o2 = simulateCell(p2, 200000, 3);
fprintf('Check 2: mean cycle time under theta=1: %.2f s\n', mean(o2.cycle_time));

% Check 3: deterministic sum of task times when p_nominal = 1, theta = 0
p3 = p; p3.theta = 0; p3.p_nominal = 1.0;
o3 = simulateCell(p3, 50000, 4);
expected = 5 * meanTaskTime; % J * mean task time
relErr3 = abs(mean(o3.cycle_time) - expected) / expected;
fprintf('Check 3: expected %.4f s, observed %.4f s, rel. err %.3f%%\n', ...
    expected, mean(o3.cycle_time), relErr3*100);

% Check 4: Sobol estimator against G-function -- see python_twin/verify_model.py
% (implemented in Python; MATLAB cross-check via sobolset is left to runSobol.m)
fprintf('Check 4: Sobol estimator validated in python_twin/verify_model.py.\n');

% Check 5: Laili-style expected time reproduction (unconstrained retries)
p5 = p; p5.theta = 0; p5.r_max = 5;
o5 = simulateCell(p5, 100000, 5);
expAttempts = 1/p5.p_nominal;
expTime = 5 * expAttempts * meanTaskTime;
relErr5 = abs(mean(o5.cycle_time) - expTime) / expTime;
fprintf('Check 5: analytic %.4f s, simulated %.4f s, rel. err %.3f%%\n', ...
    expTime, mean(o5.cycle_time), relErr5*100);
end
