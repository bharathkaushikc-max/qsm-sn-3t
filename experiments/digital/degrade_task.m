function res = degrade_task(idx, outdir, opts)
%DEGRADE_TASK  Run one row of degrade_config through the validated solver.
%
%   degrade_task(idx, outdir)          run row idx, write <outdir>/task_NNN.mat
%   degrade_task(idx, outdir, opts)    opts.verify_field_fit  = true
%                                      opts.max_iter          = override (pilots)
%
%   Runs to completion or throws, so `matlab -batch` exits non-zero on failure.
%
%   Physics notes that are load-bearing:
%     * The field is synthesised in PPM. The ppm field is B0-INVARIANT (the
%       dipole kernel depends on the DIRECTION of B0, never its magnitude), so
%       B0 enters only where phase is formed: phi = 2*pi*gamma*B0*f_ppm*1e-6*TE.
%     * R2* scales ~linearly with B0 (Peters 2007, PMID 17459640), so the
%       simulated decay is scaled with B0 too. Without this the 7T conditions
%       would keep 3T signal at echoes chosen for 7T and the noise would be wrong.
%     * Noise is injected at the COMPLEX SIGNAL level per echo, not added to the
%       field map. Field-level injection skips the steps that generate correlated
%       streak structure and would make precision look better than it is.
%     * B0_dir is [0;0;1] for the Challenge phantom (axial). The coronal
%       correction needed for the Gd phantom must NOT be carried across here.

    if nargin < 3, opts = struct(); end
    verify_fit = isfield(opts,'verify_field_fit') && opts.verify_field_fit;
    max_iter   = 200;
    if isfield(opts,'max_iter'), max_iter = opts.max_iter; end

    t_task = tic;
    root   = fullfile(pwd, 'data', 'qsm_challenge2');
    assert(exist(root,'dir')==7, 'challenge data not found at %s (run from project root)', root);
    addpath(genpath(fullfile(root,'functions4challenge')));
    addpath(fullfile(pwd,'pipeline','utils'));

    C = degrade_config();
    assert(idx >= 1 && idx <= numel(C), 'idx %d outside 1..%d', idx, numel(C));
    c = C(idx);

    if ~exist(outdir,'dir'), mkdir(outdir); end
    out_mat = fullfile(outdir, sprintf('task_%03d.mat', idx));
    if exist(out_mat,'file')
        fprintf('  [%03d] %s already done, skipping\n', idx, c.label);
        res = []; return
    end

    fprintf('=== [%03d] %s | ds=%d | B0=%.4f T | SNR1=%g | lam=%.0e | seed=%g ===\n', ...
            idx, c.label, c.ds, c.B0, c.snr, c.lambda, c.seed);

    % ---------------------------------------------------------------- geometry
    [chiT, msk, sn_roi, vox] = load_condition(root, c.sim, c.ds);
    N = size(chiT);
    fprintf('    grid %dx%dx%d | mask %d vox | SN ROI %d vox\n', N, nnz(msk), nnz(sn_roi));

    D      = double(dipole_kernel_3d(N(1), N(2), N(3), vox, [0;0;1]));
    f_true = real(ifftn(D .* fftn(chiT)));                       % ppm

    % --------------------------------------------------------- forward + noise
    if c.det
        f_meas    = f_true;
        rng_state = [];
        sig_ppb   = 0;
    else
        rng(c.seed, 'twister');
        rng_state = rng();
        [f_meas, sig_ppb] = synth_field(f_true, msk, c, N, verify_fit);
        fprintf('    synthesised field noise = %.3f ppb\n', sig_ppb);
    end

    % ------------------------------------------------------------------ solve
    W  = double(msk);
    t_solve = tic;
    chi = medi_qsm(f_meas, D, W, msk, msk, 1000*double(msk), vox, ...
                   c.lambda, max_iter, 1e-4, false, 0.1, 10, Inf);
    solve_s = toc(t_solve);

    % ------------------------------------------------------------------ score
    v   = double(chi);  v   = v   - mean(v(msk));
    gtv = chiT;         gtv = gtv - mean(gtv(msk));

    res              = struct();
    res.sn_true      = mean(gtv(sn_roi));            % resolution-matched GT
    res.sn_recon     = mean(v(sn_roi));
    res.sn_bias_ppb  = 1e3 * (res.sn_recon - res.sn_true);   % PRIMARY statistic
    res.sn_recovery  = 100 * res.sn_recon / res.sn_true;     % auxiliary only
    res.sn_nvox      = nnz(sn_roi);
    res.sn_recon_sd  = std(v(sn_roi));
    res.chi_std      = std(v(msk));
    res.field_sd_ppb = sig_ppb;
    res.solve_s      = solve_s;

    if exist('compute_rmse_detrend_v1','file') == 2
        [res.rmse, res.rmse_detrend, res.P] = compute_rmse_detrend_v1(v, gtv, msk);
    else
        [res.rmse, res.rmse_detrend, res.P] = deal(NaN);
    end

    % --------------------------------------------------------------- provenance
    params = struct('lambda',c.lambda,'mu',0.1,'n_cg',10,'merit_flag',false, ...
        'edge_k',Inf,'max_iter',max_iter,'tol',1e-4,'voxel_mm',vox,'grid',N, ...
        'B0_T',c.B0,'B0_dir',[0;0;1],'TE_s',c.TE,'snr1',c.snr,'cond_id',c.id, ...
        'label',c.label,'sim',c.sim,'rep',c.rep,'seed',c.seed, ...
        'deterministic',c.det,'config_row',idx,'generator','twister');
    prov = build_provenance(params, pwd);
    prov.rng_state   = rng_state;
    prov.max_threads = maxNumCompThreads();
    prov.task_s      = toc(t_task);

    S = struct('idx',idx,'cfg',c,'res',res,'params',params,'prov',prov);
    if c.save_vol, S.chi = single(chi); S.mask = msk; end

    % Atomic publish: a run killed part-way through save() would otherwise leave
    % a truncated .mat that a completeness scan counts as success.
    tmp = [out_mat '.tmp'];
    save(tmp, '-struct', 'S', '-v7.3');
    movefile(tmp, out_mat, 'f');

    fprintf('    SN true %.4f | recon %.4f | bias %+.1f ppb | RMSE %.2f%% | %.0f s\n', ...
            res.sn_true, res.sn_recon, res.sn_bias_ppb, res.rmse, solve_s);
end

% =========================================================================
function [chiT, msk, sn_roi, vox] = load_condition(root, sim, ds)
    gt = load_nii(fullfile(root,'Stage1',[sim 'GT'],'Chi.nii.gz'));
    mk = load_nii(fullfile(root,'Stage1', sim,     'MaskBrainExtracted.nii.gz'));
    sg = load_nii(fullfile(root,'Stage1',[sim 'GT'],'Segmentation.nii.gz'));
    L  = load(fullfile(root,'Stage1',[sim 'GT'],'label.mat'));

    chi1 = double(gt.img); m1 = double(mk.img); S1 = round(double(sg.img));
    clear gt mk sg

    sn_idx = NaN;
    for k = 1:numel(L.label)
        if strcmpi(strtrim(char(L.label(k).name)),'SNandSTN'), sn_idx = k; break; end
    end
    assert(~isnan(sn_idx), 'SNandSTN label not found');

    if ds == 1
        chiT = chi1; msk = m1 > 0.5; SS = S1; vox = [1 1 1];
    else
        sz   = 2*floor(size(chi1)/2);
        chiT = box2(chi1(1:sz(1),1:sz(2),1:sz(3)));
        msk  = box2(m1(1:sz(1),1:sz(2),1:sz(3))) > 0.5;
        SS   = S1(1:2:sz(1)-1, 1:2:sz(2)-1, 1:2:sz(3)-1);  % labels are codes:
        vox  = [2 2 2];                                    % nearest-neighbour
    end
    chiT   = chiT .* double(msk);
    sn_roi = (SS == sn_idx) & msk;
    assert(nnz(sn_roi) >= 5, 'SN ROI collapsed to %d voxels', nnz(sn_roi));
end

function V = box2(V)
    V = 0.125*( V(1:2:end-1,1:2:end-1,1:2:end-1) + V(2:2:end,1:2:end-1,1:2:end-1) ...
              + V(1:2:end-1,2:2:end,  1:2:end-1) + V(2:2:end,2:2:end,  1:2:end-1) ...
              + V(1:2:end-1,1:2:end-1,2:2:end)   + V(2:2:end,1:2:end-1,2:2:end)   ...
              + V(1:2:end-1,2:2:end,  2:2:end)   + V(2:2:end,2:2:end,  2:2:end) );
end

% =========================================================================
function [f_meas, sig_ppb] = synth_field(f_true, msk, c, N, verify)
% Complex multi-echo synthesis, then the same |S|^2-weighted phase-vs-TE fit the
% pipeline uses. Storage is restricted to mask voxels; the randn draws are made
% over the FULL grid in echo order so a seed reproduces a defined realisation.

    gyro  = 42.577e6;                    % Hz/T
    TE    = c.TE(:).';
    Ne    = numel(TE);
    % noise_cal pins the ABSOLUTE scale on C5's measured 2.70 ppb field noise;
    % c.snr sets the RELATIVE scale between conditions. See degrade_config.
    sigma = 1000 / c.snr * c.noise_cal;  % S0 = 1000
    S0    = 1000 * double(msk);
    R2s   = 20 * (c.B0/2.89) * double(msk);   % R2* scales ~linearly with B0

    mi = find(msk);
    P  = zeros(numel(mi), Ne);
    W2 = zeros(numel(mi), Ne);

    for e = 1:Ne
        amp = S0 .* exp(-R2s * TE(e));
        ph  = 2*pi*gyro*c.B0 * f_true * 1e-6 * TE(e);
        z   = amp .* exp(1i*ph) + sigma*(randn(N) + 1i*randn(N))/sqrt(2);
        ze  = z(mi);
        P(:,e)  = angle(ze);
        W2(:,e) = abs(ze).^2;
    end
    clear amp ph z ze

    % Weighted straight-line fit, vectorised. Algebraically identical to the
    % prior script's per-voxel  b = (A'*(w.*A)) \ (A'*(w.*y)).
    y = unwrap(P, [], 2);
    x = repmat(TE, numel(mi), 1);
    w = W2;
    Sw = sum(w,2);  Swx = sum(w.*x,2);  Swy = sum(w.*y,2);
    Swxx = sum(w.*x.^2,2);  Swxy = sum(w.*x.*y,2);
    den = Sw.*Swxx - Swx.^2;
    bad = ~isfinite(den) | abs(den) < eps;
    den(bad) = 1;
    slope = (Sw.*Swxy - Swx.*Swy) ./ den;
    slope(bad) = 0;

    if verify
        % Re-run the ORIGINAL loop on a subset and require agreement. This
        % project does not adopt a rewritten estimator on assertion.
        A = [ones(Ne,1), TE(:)];
        k = randperm(numel(mi), min(2000, numel(mi)));
        rf = zeros(numel(k),1);
        for j = 1:numel(k)
            wj = W2(k(j),:).';
            b  = (A'*(wj.*A)) \ (A'*(wj.*unwrap(P(k(j),:)).'));
            rf(j) = b(2);
        end
        d = max(abs(rf - slope(k)) ./ max(abs(rf), eps));
        fprintf('    VERIFY field fit: max rel diff vs loop = %.3e (n=%d)\n', d, numel(k));
        assert(d < 1e-9, 'vectorised field fit differs from the loop by %.3e', d);
    end

    f_meas     = zeros(N);
    f_meas(mi) = slope / (2*pi*gyro*c.B0) * 1e6;
    sig_ppb    = 1e3 * std(f_meas(mi) - f_true(mi));
end
