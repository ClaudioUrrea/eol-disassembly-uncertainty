function results = runCrossCheck(outFile)
%RUNCROSSCHECK Runs the MATLAB cross-check reported in the manuscript
%(verification checks, baseline, directional validation, design frontier and
%Sobol analysis at N = 4096) and saves the results to a JSON file.
%
% Usage:  runCrossCheck            % writes matlab_crosscheck.json
if nargin < 1, outFile = 'matlab_crosscheck.json'; end
diary('matlab_crosscheck_log.txt');
verifyModel();
results.baseline = runMonteCarlo();
results.validation = validateLiterature();
results.frontier = designFrontier();
results.sobol_N4096 = runSobol(4096, 3000);
fid = fopen(outFile, 'w');
fprintf(fid, '%s', jsonencode(results, 'PrettyPrint', true));
fclose(fid);
diary off
fprintf('Saved %s\n', outFile);
end
