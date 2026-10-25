function frontier = designFrontier(targetRates, nProducts)
%DESIGNFRONTIER Minimum inspection sensitivity sigma that keeps the human-
%intervention rate at or below each target rate, for a grid of theta.
if nargin < 1, targetRates = [0.05 0.10 0.15]; end
if nargin < 2, nProducts = 8000; end
p = params_baseline();
thetaGrid = linspace(0.05, 0.50, 12);
sigmaGrid = linspace(0.20, 0.998, 25);
frontier = struct();
for t = 1:numel(targetRates)
    minSigma = nan(size(thetaGrid));
    for i = 1:numel(thetaGrid)
        for j = 1:numel(sigmaGrid)
            pp = p; pp.theta = thetaGrid(i); pp.sigma = sigmaGrid(j);
            o = simulateCell(pp, nProducts, i*100+j);
            if mean(o.human_intervened) <= targetRates(t)
                minSigma(i) = sigmaGrid(j);
                break;
            end
        end
    end
    frontier.(sprintf('target_%02d', round(targetRates(t)*100))) = minSigma;
end
frontier.thetaGrid = thetaGrid;
end
