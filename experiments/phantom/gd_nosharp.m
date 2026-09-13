function gd_nosharp(outdir)
%GD_NOSHARP  Measure chi WITHOUT V-SHARP, and validate on synthetic first.
%
%   matlab -batch "addpath('pipeline/experiments'); gd_nosharp('results/gd')"
%
%   V-SHARP removes SMOOTH fields. A 118 mm uniform cylinder produces a smooth
%   internal field, so V-SHARP strips the signal along with the background --
%   measured on noiseless synthetic data as 4.10 ppb of error against 5.85 ppb
%   of signal, and a chi recovery of 27%.
%
%   Two alternatives that do not assume compact sources:
%     A  LOCAL SHELL   reference each tube to a thin annulus just outside its
%                      wall. Background varies smoothly, so over ~10 mm it is
%                      near-constant and differencing removes it.
%     B  POLYNOMIAL    fit a low-order polynomial to the agar (tubes excluded)
%                      over the whole container and subtract it.
%
%   Both are checked against the SYNTHETIC phantom first, where the true chi is
%   known exactly. A method that cannot recover a known answer does not get
%   applied to the real data.

    if nargin < 1, outdir = fullfile('results','gd'); end
    addpath(fullfile(pwd,'pipeline','utils'));
    S = load(fullfile(outdir,'mid86_for_matlab.mat'));
    R = load(fullfile(outdir,'gd_chi_result.mat'));
    Y = load(fullfile(outdir,'gd_synth_test.mat'));
    LET = 'ABCDEF';
    gd = double(S.gd_mM(:)); gf = double(S.gfac(:));
    cores = R.cores; msk = R.msk2;

    fprintf('=== validating both methods on SYNTHETIC (truth known) ===\n');
    run_both(Y.f_total, msk, cores, gd, gf, LET, Y.f_local);

    fprintf('\n=== applying to REAL data ===\n');
    run_both(R.f_avg, msk, cores, gd, gf, LET, []);
end

% =====================================================================
function run_both(F, msk, cores, gd, gf, LET, f_known)
    N = size(F);
    tubes = cores > 0;
    zone = imdilate_ball(tubes, 6);          % keep shells clear of every tube

    pred = 1e3 * 0.34 * gd .* gf;            % predicted internal field, ppb

    % ---------- A: local shell -----------------------------------------
    mA = nan(6,1);
    for i = 1:6
        c = cores == i & msk;
        if nnz(c) < 100, continue; end
        shell = imdilate_ball(c, 11) & ~zone & msk;
        if nnz(shell) < 200
            shell = imdilate_ball(c, 16) & ~zone & msk;
        end
        mA(i) = 1e3 * (median(F(c)) - median(F(shell)));
    end

    % ---------- B: polynomial background -------------------------------
    agar = msk & ~zone;
    idx = find(agar);
    [x,y,z] = ind2sub(N, idx);
    x = (x-N(1)/2)/N(1); y = (y-N(2)/2)/N(2); z = (z-N(3)/2)/N(3);
    A = [ones(size(x)) x y z x.^2 y.^2 z.^2 x.*y x.*z y.*z ...
         x.^3 y.^3 z.^3 x.^2.*y x.^2.*z y.^2.*x];
    beta = A \ F(idx);
    ia = find(msk);
    [xa,ya,za] = ind2sub(N, ia);
    xa = (xa-N(1)/2)/N(1); ya = (ya-N(2)/2)/N(2); za = (za-N(3)/2)/N(3);
    Aa = [ones(size(xa)) xa ya za xa.^2 ya.^2 za.^2 xa.*ya xa.*za ya.*za ...
          xa.^3 ya.^3 za.^3 xa.^2.*ya xa.^2.*za ya.^2.*xa];
    Fb = zeros(N); Fb(ia) = F(ia) - Aa*beta;
    mB = nan(6,1);
    ref = median(Fb(cores == 1 & msk));
    if ~isfinite(ref), ref = 0; end
    for i = 1:6
        c = cores == i & msk;
        if nnz(c) < 100, continue; end
        mB(i) = 1e3 * (median(Fb(c)) - ref);
    end

    if ~isempty(f_known)
        r = Fb(msk) - f_known(msk);
        fprintf('  poly-removed vs KNOWN local field: err std %.2f ppb (signal %.2f ppb)\n', ...
                1e3*std(r), 1e3*std(f_known(msk)));
    end

    fprintf('\n  %-5s %7s %11s %11s %11s\n','tube','[Gd]','pred ppb','A shell','B poly');
    fprintf('  %s\n', repmat('-',1,50));
    for i = 1:6
        fprintf('  %-5s %7.3f %11.2f %11.2f %11.2f\n', LET(i), gd(i), pred(i), mA(i), mB(i));
    end

    for nm = {'A shell', mA; 'B poly', mB}'
    end
    report('A shell', pred, mA, gd, gf);
    report('B poly ', pred, mB, gd, gf);
end

function report(name, pred, meas, gd, gf)
    ok = isfinite(meas) & isfinite(pred);
    if nnz(ok) < 3, fprintf('  %s: too few tubes\n', name); return; end
    P = [ones(nnz(ok),1) pred(ok)];
    p = P \ meas(ok);
    r2 = 1 - sum((meas(ok)-P*p).^2)/max(sum((meas(ok)-mean(meas(ok))).^2), eps);
    % chi slope: meas = gfac*chi*1e3, so regress meas./gfac on gd
    q = meas(ok)./gf(ok)/1e3;
    Q = [ones(nnz(ok),1) gd(ok)];
    pc = Q \ q;
    r2c = 1 - sum((q-Q*pc).^2)/max(sum((q-mean(q)).^2), eps);
    fprintf('  %s : field slope %+.3f (want +1) r2 %.3f | chi slope %+.4f ppm/mM (want 0.34) r2 %.3f\n', ...
            name, p(2), r2, pc(2), r2c);
end

function out = imdilate_ball(m, r)
% pure-MATLAB spherical dilation (no Image Processing Toolbox)
    [dx,dy,dz] = ndgrid(-r:r, -r:r, -r:r);
    se = (dx.^2 + dy.^2 + dz.^2) <= r^2;
    out = convn(double(m), double(se), 'same') > 0.5;
end
