function test_r2star_weighted()
% TEST_R2STAR_WEIGHTED  Magnitude^2-weighted log-linear R2* fit beats unweighted OLS.
%
%  The log transform is heteroscedastic: var(ln S) ~ sigma^2 / S^2, so late
%  (low-signal) echoes carry far more log-domain noise. Unweighted OLS gives
%  them equal weight and inflates the variance of R2*. The BLUE weight is
%  w = S^2.
%
%  pipeline_01 already mag^2-weights its FIELD MAP fit but not its R2* fit --
%  this test pins down the corrected behaviour.
%
%  Run: matlab -batch "addpath('pipeline/utils','pipeline/tests'); test_r2star_weighted"

    rng(11);

    TE      = [4 12 20 28 36] * 1e-3;   % s, MID254's echo train
    S0_true = 1000;
    R2_true = 30;                       % Hz, ~deep grey matter
    SNR     = 19;                       % measured MID254 per-echo SNR
    sigma   = S0_true / SNR;
    Ntrial  = 500;

    clean = S0_true * exp(-R2_true * TE);            % [1 x Necho]
    noisy = repmat(clean, Ntrial, 1) + sigma * randn(Ntrial, numel(TE));
    noisy = max(noisy, 1e-6);                        % magnitudes are positive

    [r2_ols, s0_ols] = fit_r2star_wls(noisy, TE, false);
    [r2_wls, s0_wls] = fit_r2star_wls(noisy, TE, true);

    sd_ols  = std(r2_ols);
    sd_wls  = std(r2_wls);
    bias_ols = mean(r2_ols) - R2_true;
    bias_wls = mean(r2_wls) - R2_true;
    improvement = 100 * (1 - sd_wls / sd_ols);

    fprintf('  true R2* = %.1f Hz | SNR = %d | %d trials\n', R2_true, SNR, Ntrial);
    fprintf('  %-10s %10s %10s %10s\n', 'estimator', 'mean', 'bias', 'SD');
    fprintf('  %-10s %10.3f %10.3f %10.3f\n', 'OLS', mean(r2_ols), bias_ols, sd_ols);
    fprintf('  %-10s %10.3f %10.3f %10.3f\n', 'WLS', mean(r2_wls), bias_wls, sd_wls);
    fprintf('  SD reduction: %.1f%%\n', improvement);

    % 1. weighting must reduce variance
    assert(sd_wls < sd_ols, ...
        'WLS SD (%.4f) is not below OLS SD (%.4f) -- weighting is not helping.', ...
        sd_wls, sd_ols);

    % 2. and by a non-trivial margin at this SNR
    assert(improvement > 3, ...
        'SD reduction only %.1f%% -- expected a meaningful gain.', improvement);

    % 3. neither estimator may be badly biased
    assert(abs(bias_wls) < 0.15 * R2_true, ...
        'WLS bias %.3f Hz is too large relative to true %.1f Hz.', bias_wls, R2_true);

    % 4. S0 must also come back sensibly
    assert(abs(mean(s0_wls) - S0_true) < 0.15 * S0_true, ...
        'WLS S0 mean %.1f far from true %.1f.', mean(s0_wls), S0_true);

    % 5. noiseless data must be recovered near-exactly by both
    [r2_c_ols, ~] = fit_r2star_wls(clean, TE, false);
    [r2_c_wls, ~] = fit_r2star_wls(clean, TE, true);
    assert(abs(r2_c_ols - R2_true) < 1e-8 && abs(r2_c_wls - R2_true) < 1e-8, ...
        'Noiseless recovery failed: OLS %.6f, WLS %.6f (true %.1f).', ...
        r2_c_ols, r2_c_wls, R2_true);

    % 6. REGRESSION: unweighted mode must reproduce the legacy per-voxel loop
    %    (projection-matrix form) that this vectorised fit replaced in
    %    pipeline_01 STEP 3, so the refactor is provably behaviour-preserving.
    A_legacy    = [ones(numel(TE),1), -TE(:)];
    proj_legacy = (A_legacy' * A_legacy) \ A_legacy';
    r2_legacy = zeros(Ntrial,1); s0_legacy = zeros(Ntrial,1); gof_legacy = zeros(Ntrial,1);
    for vi = 1:Ntrial
        logS  = log(max(noisy(vi,:).', 1e-10));
        beta  = proj_legacy * logS;
        s0_legacy(vi)  = exp(beta(1));
        r2_legacy(vi)  = beta(2);
        logS_p = A_legacy * beta;
        SS_res = sum((logS - logS_p).^2);
        SS_tot = sum((logS - mean(logS)).^2);
        gof_legacy(vi) = max(0, 1 - SS_res / max(SS_tot, eps));
    end
    [r2_new, s0_new, gof_new] = fit_r2star_wls(noisy, TE, false);
    dr2  = max(abs(r2_new  - r2_legacy));
    ds0  = max(abs(s0_new  - s0_legacy) ./ max(s0_legacy, eps));
    dgof = max(abs(gof_new - gof_legacy));
    fprintf('  legacy-equivalence: max|dR2*| = %.3e, max rel|dS0| = %.3e, max|dgof| = %.3e\n', ...
            dr2, ds0, dgof);
    assert(dr2 < 1e-8 && ds0 < 1e-10 && dgof < 1e-10, ...
        'Vectorised OLS does not reproduce the legacy loop (dR2*=%.3e, dS0=%.3e, dgof=%.3e).', ...
        dr2, ds0, dgof);

    fprintf('PASS: mag^2-weighted R2* fit reduces variance and stays unbiased.\n');

end
