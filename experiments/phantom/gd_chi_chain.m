function gd_chi_chain(outdir)
%GD_CHI_CHAIN  Gd phantom: phase -> field -> V-SHARP -> MEDI -> chi per tube.
%
%   matlab -batch "addpath('pipeline/experiments'); gd_chi_chain('results/gd')"
%
%   Uses the project's own validated units throughout (laplacian_unwrap_3d,
%   vsharp_filter, dipole_kernel_3d, medi_qsm) so the from-scratch claim holds
%   for everything after the vendor's FFT and coil combination.
%
%   THREE THINGS THIS CHAIN DOES THAT pipeline_01 DOES NOT, all forced by how the
%   phantom was actually acquired (docs/plan_degradation_and_pipeline10.md B0/B6):
%
%   1. BIPOLAR READOUT. The spec asked for monopolar; bipolar was acquired. Odd
%      and even echoes carry opposite gradient-delay phase. Measured in this data:
%      mean |f_odd - f_even| = 27.7 ppb inside the tubes, against a full-scale
%      tube signal of ~31 ppb. Fitting the echo train jointly is therefore NOT an
%      option. Odd and even are fitted separately and averaged, which cancels the
%      polarity term and the bandwidth-ramp slope to first order.
%
%   2. B0 ALONG ARRAY DIM 1. The slab is coronal
%      (ImageOrientationPatient = [1,0,0,0,0,-1]), so B0_dir = [1;0;0], NOT the
%      [0;0;1] pipeline_01 hardcodes for the axial brain. Confirmed empirically:
%      the two tube layers have geometric factors of opposite sign (-0.071 and
%      +0.092) and their measured fields do move in opposite directions.
%
%   3. NON-BRAIN GEOMETRY. V-SHARP has only ever run on brains here. The phantom
%      is a 14.5 x 7 cm cylinder, so the erosion eats a much larger fraction. The
%      surviving mask is reported rather than assumed, and the tube cores are
%      checked for survival explicitly.

    if nargin < 1 || isempty(outdir), outdir = fullfile('results','gd'); end
    addpath(fullfile(pwd,'pipeline','utils'));
    S = load(fullfile(outdir,'mid86_for_matlab.mat'));

    mag = double(S.mag); phs = double(S.phs);
    te  = double(S.te_ms(:)).' * 1e-3;              % s
    msk = logical(S.mask);
    cores = double(S.cores);
    vox = double(S.voxel_mm(:)).';
    B0 = double(S.B0_T); b0dir = double(S.B0_dir(:));
    N = size(msk);
    gyro = 42.577e6;
    LET = 'ABCDEF';

    fprintf('grid %dx%dx%d | %d echoes | B0 %.4f T | B0_dir [%g %g %g]\n', ...
            N, numel(te), B0, b0dir);
    fprintf('mask %d voxels (%.1f%% of FOV)\n', nnz(msk), 100*nnz(msk)/numel(msk));

    % ================= 1. unwrap each echo ===============================
    fprintf('\n-- unwrapping %d echoes --\n', numel(te));
    uph = zeros([N numel(te)]);
    for e = 1:numel(te)
        uph(:,:,:,e) = laplacian_unwrap_3d(phs(:,:,:,e), msk);
        fprintf('   echo %d (TE %.2f ms) done\n', e, te(e)*1e3);
    end

    % ================= 2. field fits, odd / even / joint ==================
    % Weighted by |S|^2 as elsewhere in the project. Note sigma is NOT constant
    % across echoes here (bandwidth ramps 219->357 Hz/px) but the ramp is
    % monotone and spans only 1.6x, so the weighting error is a few percent of
    % variance -- far smaller than the polarity term this split removes.
    odd = 1:2:numel(te); even = 2:2:numel(te);
    f_odd  = fit_field(uph, mag, te, odd,  msk, gyro, B0);
    f_even = fit_field(uph, mag, te, even, msk, gyro, B0);
    f_all  = fit_field(uph, mag, te, 1:numel(te), msk, gyro, B0);
    f_avg  = 0.5*(f_odd + f_even);

    d_oe = abs(f_odd - f_even); d_aj = abs(f_all - f_avg);
    fprintf('\nBIPOLAR DIAGNOSTIC (inside mask)\n');
    fprintf('   mean |f_odd - f_even| = %.2f ppb   (median %.2f)\n', ...
            1e3*mean(d_oe(msk)), 1e3*median(d_oe(msk)));
    fprintf('   mean |f_joint - f_avg| = %.2f ppb  (median %.2f)\n', ...
            1e3*mean(d_aj(msk)), 1e3*median(d_aj(msk)));
    fprintf('   -> using the odd/even AVERAGE as the field map\n');

    % ================= 3. V-SHARP =========================================
    fprintf('\n-- V-SHARP background removal --\n');
    [lf, msk2] = vsharp_filter(f_avg, msk, vox, 10, 1, 1);
    kept = nnz(msk2)/nnz(msk);
    fprintf('   mask after erosion: %d voxels (%.1f%% of input)\n', nnz(msk2), 100*kept);
    for i = 1:6
        c = cores == i;
        surv = nnz(c & msk2)/max(nnz(c),1);
        fprintf('   tube %s core surviving V-SHARP: %5.1f%%\n', LET(i), 100*surv);
    end
    if kept < 0.25
        fprintf(2,'   *** WARNING: V-SHARP removed >75%% of the phantom.\n');
    end

    % ================= 4. MEDI ============================================
    fprintf('\n-- MEDI dipole inversion --\n');
    D = double(dipole_kernel_3d(N(1),N(2),N(3),vox,b0dir));
    W = double(msk2);
    mag1 = mag(:,:,:,1); mag1 = mag1/max(mag1(:));
    lam = 3e-4;
    t = tic;
    chi = medi_qsm(lf, D, W, msk2, msk2, mag1, vox, lam, 200, 1e-4, false, 0.1, 10, Inf);
    fprintf('   solve %.1f min | chi std %.4f ppm\n', toc(t)/60, std(chi(msk2)));

    % ================= 5. chi per tube ====================================
    % Reference to tube A (0 mM): chemically identical minus the Gd, so the agar
    % and wall contributions cancel. The SLOPE is invariant to this choice; only
    % the intercept moves (plan B8).
    chi = double(chi);
    ref = median(chi(cores == 1 & msk2));
    fprintf('\n%-5s %7s %10s %10s %10s %9s\n','tube','[Gd]','chi ppm','vs tube A','expected','n vox');
    fprintf('%s\n', repmat('-',1,58));
    gd = double(S.gd_mM(:)); res = zeros(6,3);
    for i = 1:6
        c = cores == i & msk2;
        v = median(chi(c)) - ref;
        res(i,:) = [gd(i), v, nnz(c)];
        fprintf('%-5s %7.3f %10.4f %10.4f %10.4f %9d\n', ...
                LET(i), gd(i), median(chi(c)), v, 0.34*gd(i), nnz(c));
    end

    ok = res(:,3) > 50;
    A = [ones(nnz(ok),1), res(ok,1)];
    p = A \ res(ok,2);
    pred = A*p;
    r2 = 1 - sum((res(ok,2)-pred).^2)/max(sum((res(ok,2)-mean(res(ok,2))).^2), eps);
    fprintf('\nchi vs [Gd]: slope %.4f ppm/mM  intercept %+.4f ppm  r2 %.4f  (n=%d)\n', ...
            p(2), p(1), r2, nnz(ok));
    fprintf('  expected 0.34 ppm/mM (Curie-corrected to the measured 18.7 C)\n');
    fprintf('  ratio to expected: %.2fx\n', p(2)/0.34);
    fprintf('\nDISCRIMINATOR chi-slope / R2*-slope = %.4f ppm/Hz (literature 0.34/5.09 = 0.0668)\n', p(2)/15.77);
    fprintf('  concentration error scales BOTH slopes -> ratio preserved\n');
    fprintf('  pipeline error moves chi only -> ratio shifts\n');

    save(fullfile(outdir,'gd_chi_result.mat'), 'chi','lf','f_avg','f_odd','f_even', ...
         'f_all','msk2','cores','res','p','r2','lam','b0dir','-v7.3');
    fprintf('\nwrote %s\n', fullfile(outdir,'gd_chi_result.mat'));
end

% =========================================================================
function f = fit_field(uph, mag, te, idx, msk, gyro, B0)
% |S|^2-weighted straight-line fit of unwrapped phase vs TE -> ppm
    N = size(msk);
    y = reshape(uph(:,:,:,idx), [], numel(idx));
    w = reshape(mag(:,:,:,idx), [], numel(idx)).^2;
    t = te(idx); t = t(:).';
    X = repmat(t, size(y,1), 1);
    Sw = sum(w,2); Swx = sum(w.*X,2); Swy = sum(w.*y,2);
    Swxx = sum(w.*X.^2,2); Swxy = sum(w.*X.*y,2);
    den = Sw.*Swxx - Swx.^2;
    bad = ~isfinite(den) | abs(den) < eps;
    den(bad) = 1;
    slope = (Sw.*Swxy - Swx.*Swy)./den;
    slope(bad) = 0;
    f = reshape(slope, N) / (2*pi*gyro*B0) * 1e6 .* double(msk);
end
