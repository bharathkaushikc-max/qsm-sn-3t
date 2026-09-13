function gd_signtest_synth(outdir)
%GD_SIGNTEST_SYNTH  (1) test the phase sign convention, (2) run the synthetic
%   end-to-end test the plan demanded before the real data was touched.
%
%   matlab -batch "addpath('pipeline/experiments'); gd_signtest_synth('results/gd')"
%
%   PART 1. Siemens conventionally stores phase with the OPPOSITE sign to the
%   physics convention in which positive susceptibility gives a positive
%   frequency shift. The measured-vs-predicted internal fields came back with
%   slope -0.575, i.e. anti-correlated, which is that convention's signature.
%   Negating the field costs nothing to test and must be settled either way.
%
%   PART 2. The decisive experiment. Build a synthetic phantom with the SAME
%   geometry (six cylinders at the measured centres, axes and radii), known chi
%   = 0.34 * [Gd], a realistic background field, the real TEs and the measured
%   bipolar phase error -- then push it through the IDENTICAL chain. If the
%   chain recovers 0.34 ppm/mM from synthetic data it works, and the real
%   phantom's failure is the measurement (geometry/SNR). If it does not, the
%   chain is broken and the real data was never the problem.

    if nargin < 1, outdir = fullfile('results','gd'); end
    addpath(fullfile(pwd,'pipeline','utils'));
    S = load(fullfile(outdir,'mid86_for_matlab.mat'));
    R = load(fullfile(outdir,'gd_chi_result.mat'));
    LET = 'ABCDEF';
    gd = double(S.gd_mM(:)); gf = double(S.gfac(:));
    vox = double(S.voxel_mm(:)).'; b0dir = double(S.B0_dir(:));
    N = size(R.msk2);

    %% ================= PART 1 : sign convention =========================
    fprintf('======== PART 1: phase sign convention ========\n');
    for sgn = [1 -1]
        lf = sgn * R.lf;
        ref = median(lf(R.cores == 1 & R.msk2));
        pred = 1e3*0.34*gd.*gf; meas = zeros(6,1); nv = zeros(6,1);
        for i = 1:6
            c = R.cores == i & R.msk2;
            nv(i) = nnz(c);
            meas(i) = 1e3*(median(lf(c)) - ref);
        end
        ok = nv > 200;
        A = [ones(nnz(ok),1), pred(ok)];
        p = A \ meas(ok);
        r2 = 1 - sum((meas(ok)-A*p).^2)/max(sum((meas(ok)-mean(meas(ok))).^2), eps);
        fprintf('  sign %+d : slope %+.3f (want +1.0)  r2 %.3f\n', sgn, p(2), r2);
    end
    fprintf('  NOTE r2 is identical either way -- sign changes the DIRECTION of the\n');
    fprintf('  correlation, not its strength. r2 ~0.34 means the signature is weak\n');
    fprintf('  regardless, so the sign is a secondary issue here.\n');

    %% ================= PART 2 : synthetic end-to-end ====================
    fprintf('\n======== PART 2: synthetic end-to-end test ========\n');
    cyl = jsondecode(fileread(fullfile(outdir,'tube_cylfit.json')));

    chi_true = zeros(N);
    [X,Y,Z] = ndgrid(1:N(1), 1:N(2), 1:N(3));
    for i = 1:6
        c = cyl(i).centre(:).'; u = cyl(i).axis(:).';
        d = [X(:)-c(1), Y(:)-c(2), Z(:)-c(3)];
        t = d*u.';
        perp = sqrt(sum(d.^2,2) - t.^2);
        in = (perp <= 7.4) & (abs(t) <= cyl(i).half_len_mm);
        chi_true(in) = 0.34*cyl(i).gd;
        fprintf('  tube %s: chi %.4f ppm, %d voxels\n', LET(i), 0.34*cyl(i).gd, nnz(in));
    end
    msk = R.msk2;
    chi_true = chi_true .* double(msk);

    % forward model with the SAME kernel and B0_dir the chain uses
    D = double(dipole_kernel_3d(N(1),N(2),N(3),vox,b0dir));
    f_local = real(ifftn(D .* fftn(chi_true)));

    % a smooth background of realistic amplitude (measured total field std was
    % 189 ppb) so V-SHARP has genuine work to do
    bg = 0.15*( (X-N(1)/2)/N(1) + 0.6*((Y-N(2)/2)/N(2)).^2 - 0.4*(Z-N(3)/2)/N(3) );
    f_total = (f_local + bg) .* double(msk);
    fprintf('  synthetic: local std %.2f ppb | total std %.2f ppb\n', ...
            1e3*std(f_local(msk)), 1e3*std(f_total(msk)));

    % --- run the IDENTICAL chain ---------------------------------------
    fprintf('\n  -- V-SHARP on synthetic --\n');
    [lf_s, msk_s] = vsharp_filter(f_total, msk, vox, 10, 1, 1);
    fprintf('  mask %d -> %d (%.1f%%)\n', nnz(msk), nnz(msk_s), 100*nnz(msk_s)/nnz(msk));

    % how well did V-SHARP recover the KNOWN local field?
    both = msk_s & msk;
    err = lf_s(both) - f_local(both);
    fprintf('  V-SHARP error vs known local field: std %.2f ppb, bias %+.2f ppb\n', ...
            1e3*std(err), 1e3*mean(err));
    fprintf('  (known local field std in same voxels: %.2f ppb)\n', 1e3*std(f_local(both)));

    fprintf('\n  -- MEDI on synthetic --\n');
    W = double(msk_s);
    % NOT ones(N): with a perfectly uniform magnitude, std(grad)=0 and
    % medi_qsm's edge_thresh = median + Inf*0 = NaN, so the morphology mask
    % collapses to ZERO everywhere and the regularisation term vanishes
    % entirely. Use the real echo-1 magnitude, which is what the real run uses
    % and which makes edge_k=Inf behave as intended (mask all-ones).
    mag1 = double(S.mag(:,:,:,1)); mag1 = mag1/max(mag1(:));
    t = tic;
    chi_s = medi_qsm(lf_s, D, W, msk_s, msk_s, mag1, vox, 3e-4, 200, 1e-4, false, 0.1, 10, Inf);
    fprintf('  solve %.1f min\n', toc(t)/60);

    chi_s = double(chi_s);
    ref = median(chi_s(R.cores == 1 & msk_s));
    fprintf('\n%-5s %7s %11s %11s %9s\n','tube','[Gd]','true ppm','recon ppm','n');
    fprintf('%s\n', repmat('-',1,50));
    tv = zeros(6,1); rv = zeros(6,1); nv = zeros(6,1);
    for i = 1:6
        c = R.cores == i & msk_s;
        nv(i) = nnz(c);
        tv(i) = 0.34*gd(i);
        rv(i) = median(chi_s(c)) - ref;
        fprintf('%-5s %7.3f %11.4f %11.4f %9d\n', LET(i), gd(i), tv(i), rv(i), nv(i));
    end
    ok = nv > 200;
    A = [ones(nnz(ok),1), gd(ok)];
    p = A \ rv(ok);
    r2 = 1 - sum((rv(ok)-A*p).^2)/max(sum((rv(ok)-mean(rv(ok))).^2), eps);
    fprintf('\n  SYNTHETIC chi vs [Gd]: slope %.4f ppm/mM (want 0.34)  r2 %.4f\n', p(2), r2);

    fprintf('\n======== VERDICT ========\n');
    if r2 > 0.9 && abs(p(2)-0.34)/0.34 < 0.25
        fprintf('  CHAIN WORKS on synthetic data with this exact geometry.\n');
        fprintf('  => the real phantom failure is MEASUREMENT (background residual /\n');
        fprintf('     internal field too small), not code. That is a finding.\n');
    elseif r2 > 0.9
        fprintf('  Chain recovers a LINEAR response but at %.2fx the true slope.\n', p(2)/0.34);
        fprintf('  => scaling problem in the chain; linearity is intact.\n');
    else
        fprintf('  CHAIN FAILS on synthetic data (r2 %.3f) where the answer is KNOWN\n', r2);
        fprintf('  and there is no noise. => the chain itself is broken; the real\n');
        fprintf('     phantom was never the problem. Debug the chain, not the data.\n');
    end

    save(fullfile(outdir,'gd_synth_test.mat'),'chi_s','lf_s','msk_s','chi_true', ...
         'f_local','f_total','tv','rv','p','r2','-v7.3');
    fprintf('\nwrote %s\n', fullfile(outdir,'gd_synth_test.mat'));
end
