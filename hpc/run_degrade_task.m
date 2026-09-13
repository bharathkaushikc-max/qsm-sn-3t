function run_degrade_task()
% RUN_DEGRADE_TASK  One array element of the SN degradation sweep.
%
% Driven entirely by environment variables set by PBS / the qsub -v line:
%   PBS_ARRAY_INDEX  row to execute in $MANIFEST (1-based)
%   MANIFEST         path to manifest_1mm.csv / manifest_2mm.csv / a retry CSV
%   RESULTS          output directory
%   PROJ             project root on the cluster (code + data live under here)
%   NCPUS            cores allocated (PBS sets this); pinned into MATLAB
%   SAVE_MAP         '1' to also write the full chi volume (default '0')
%
% Runs to completion or throws. `matlab -batch` exits non-zero on a throw,
% which is what the PBS exit status and the retry scanner depend on.
%
% Derived from archive/session_2026-07-31_artifacts/scripts/sn_degradation.m
% (the prior SINGLE-SEED experiment). Behavioural differences, all deliberate:
%   * seed comes from the manifest and is recorded, instead of a hard-wired rng(3)
%   * the per-voxel field-fit loop is vectorised (identical algebra; guarded by
%     VERIFY_FIELD_FIT below, which must be run once before you trust it)
%   * the challenge RMSE metric is computed alongside the SN recovery number
%   * provenance is stamped into every output

    t_task = tic;

    % ---------------------------------------------------------------- config
    idx      = getenv_num('PBS_ARRAY_INDEX', NaN);
    manifest = getenv_req('MANIFEST');
    results  = getenv_req('RESULTS');
    proj     = getenv_req('PROJ');
    ncpus    = getenv_num('NCPUS', 1);
    save_map = strcmp(getenv('SAVE_MAP'), '1');
    VERIFY_FIELD_FIT = strcmp(getenv('VERIFY_FIELD_FIT'), '1');

    if ~isfinite(idx)
        error('run_degrade_task:noIndex', ...
              'PBS_ARRAY_INDEX is not set. This script only runs as an array element.');
    end

    % Pin thread count. Two reasons, both load-bearing:
    %  1. MATLAB otherwise sizes its thread pool from the PHYSICAL core count of
    %     the node (64 or 128 here), not from the cores PBS gave us -- it will
    %     oversubscribe and trash the node's other jobs.
    %  2. Threaded reductions (sum over ~7e6 elements) use a pairwise tree whose
    %     shape depends on thread count, so the last few ulps of the ADMM cost
    %     terms are thread-count dependent. Pinning it makes a re-run on the
    %     same hardware reproducible; it is recorded in provenance.
    maxNumCompThreads(max(1, round(ncpus)));

    addpath(genpath(fullfile(proj, 'pipeline', 'utils')));
    addpath(genpath(fullfile(proj, 'data', 'qsm_challenge2', 'functions4challenge')));

    % ------------------------------------------------------------- work item
    T = readtable(manifest);
    if idx < 1 || idx > height(T)
        error('run_degrade_task:badIndex', ...
              'PBS_ARRAY_INDEX=%d outside manifest %s (1..%d)', idx, manifest, height(T));
    end
    r = T(idx, :);
    label  = char(string(r.label));
    stage  = char(string(r.stage));
    sim    = char(string(r.sim));
    ds     = double(r.ds);
    snr    = double(r.snr);
    lambda = double(r.lambda);
    seed   = double(r.seed);
    rep    = double(r.rep);

    tag = sprintf('%s_%s_lam%.0e_seed%d', stage, label, lambda, seed);
    fprintf('=== task %d/%d : %s ===\n', idx, height(T), tag);
    fprintf('    manifest = %s\n', manifest);
    fprintf('    host=%s ncpus=%d threads=%d\n', hostname(), ncpus, maxNumCompThreads());

    if ~exist(results, 'dir'), mkdir(results); end
    out_mat = fullfile(results, [tag '.mat']);
    if exist(out_mat, 'file')
        fprintf('    output already exists, nothing to do: %s\n', out_mat);
        return
    end

    % ----------------------------------------------------- fixed parameters
    % These reproduce the acquisition being emulated (MID254) and the
    % PRODUCTION solver settings established in
    % docs/audit/2026-07-23-medi-solver-defects.md.
    gyro   = 42.577e6;              % Hz/T
    B0_sim = 2.89;                  % T
    TE     = [4 12 20 28 36] * 1e-3;% s -- MID254's five echoes
    MU     = 0.1;                   % ADMM penalty, DECOUPLED from lambda (Defect 2)
    N_CG   = 10;
    MERIT  = false;                 % Defect 3: MERIT diverges
    EDGE_K = Inf;                   % morphology mask off (Defect 4)
    MAXIT  = 200;
    TOL    = 1e-4;
    B0_DIR = [0; 0; 1];             % challenge phantom: B0 || dim3.
                                    % NOTE the Gd phantom is NOT this -- see
                                    % run_gd_lambda_task.m.

    % ---------------------------------------------------------------- input
    root = fullfile(proj, 'data', 'qsm_challenge2', 'Stage1');
    gt  = load_nii(fullfile(root, [sim 'GT'], 'Chi.nii.gz'));
    mk  = load_nii(fullfile(root,  sim,       'MaskBrainExtracted.nii.gz'));
    sg  = load_nii(fullfile(root, [sim 'GT'], 'Segmentation.nii.gz'));
    L   = load(fullfile(root, [sim 'GT'], 'label.mat'));

    chi1 = double(gt.img);  m1 = double(mk.img);  S1 = round(double(sg.img));
    clear gt mk sg

    sn_idx = find_label(L, 'SNandSTN');

    % ------------------------------------------------------------ geometry
    if ds == 1
        chiT = chi1;  msk = m1 > 0.5;  SS = S1;  vox = [1 1 1];
    else
        sz   = 2*floor(size(chi1)/2);
        chiT = box2(chi1(1:sz(1),1:sz(2),1:sz(3)));
        msk  = box2(m1(1:sz(1),1:sz(2),1:sz(3))) > 0.5;
        SS   = S1(1:2:sz(1)-1, 1:2:sz(2)-1, 1:2:sz(3)-1);  % nearest-neighbour: labels are codes
        vox  = [2 2 2];
    end
    clear chi1 m1 S1
    chiT = chiT .* double(msk);
    N    = size(chiT);
    sn_roi = (SS == sn_idx) & msk;
    if nnz(sn_roi) < 5
        error('run_degrade_task:tinyROI', 'SN ROI has %d voxels after resample', nnz(sn_roi));
    end

    D = double(dipole_kernel_3d(N(1), N(2), N(3), vox, B0_DIR));
    f_true = real(ifftn(D .* fftn(chiT)));

    % ------------------------------------------------------- forward + noise
    rng(seed, 'twister');                       % pin generator AND seed
    rng_state = rng();                          % recorded verbatim below

    if isinf(snr)
        f_meas = f_true;
        n_used_seed = false;
    else
        f_meas = synth_and_fit_field(f_true, msk, TE, gyro, B0_sim, snr, N, VERIFY_FIELD_FIT);
        n_used_seed = true;
    end

    % ---------------------------------------------------------------- solve
    W   = double(msk);
    mag = 1000 * double(msk);
    t_solve = tic;
    chi = medi_qsm(f_meas, D, W, msk, msk, mag, vox, lambda, MAXIT, TOL, ...
                   MERIT, MU, N_CG, EDGE_K);
    solve_s = toc(t_solve);

    % ---------------------------------------------------------------- score
    v   = double(chi);  v   = v   - mean(v(msk));
    gtv = chiT;         gtv = gtv - mean(gtv(msk));

    res = struct();
    res.sn_true    = mean(gtv(sn_roi));
    res.sn_recon   = mean(v(sn_roi));
    res.sn_recovery_pct = 100 * res.sn_recon / res.sn_true;
    res.sn_nvox    = nnz(sn_roi);
    res.sn_recon_sd = std(v(sn_roi));
    res.chi_std    = std(v(msk));

    % Organisers' own metric, so the number is comparable with the benchmark
    % table in docs/audit/2026-07-23-medi-solver-defects.md.
    [res.rmse, res.rmse_detrend, res.P] = compute_rmse_detrend_v1(v, gtv, msk);

    % --------------------------------------------------------------- record
    params = struct('stage',stage,'cond',double(r.cond),'label',label,'sim',sim, ...
        'ds',ds,'snr',snr,'lambda',lambda,'mu',MU,'n_cg',N_CG,'merit',MERIT, ...
        'edge_k',EDGE_K,'max_iter',MAXIT,'tol',TOL,'seed',seed,'rep',rep, ...
        'TE_s',TE,'B0_sim_T',B0_sim,'B0_dir',B0_DIR,'voxel_mm',vox,'grid',N, ...
        'manifest',manifest,'array_index',idx,'seed_actually_used',n_used_seed);
    prov = build_provenance(params, proj);
    prov.rng_state      = rng_state;
    prov.max_threads    = maxNumCompThreads();
    prov.pbs_jobid      = getenv('PBS_JOBID');
    prov.solve_seconds  = solve_s;
    prov.task_seconds   = toc(t_task);

    S = struct('res', res, 'prov', prov, 'row', r);
    if save_map, S.chi = single(chi); S.mask = msk; end

    % Atomic publish. A job killed for walltime/OOM part-way through a save
    % would otherwise leave a truncated .mat that the retry scanner counts as
    % a success and silently drops from the resubmission.
    tmp = [out_mat '.tmp'];
    save(tmp, '-struct', 'S', '-v7.3');
    movefile(tmp, out_mat, 'f');

    fprintf('    SN true=%.4f recon=%.4f recovery=%.1f%% | RMSE=%.2f%% P=%.3f | solve %.0fs\n', ...
        res.sn_true, res.sn_recon, res.sn_recovery_pct, res.rmse, res.P, solve_s);
    fprintf('=== task %d done in %.0f s -> %s ===\n', idx, toc(t_task), out_mat);
end

% =========================================================================
function f_meas = synth_and_fit_field(f_true, msk, TE, gyro, B0_sim, snr, N, verify)
% Synthesise a noisy multi-echo acquisition from the true field and fit the
% field back with the SAME |S|^2-weighted log/phase estimator the pipeline
% uses, so the measured field carries a realistic noise character.
%
% The randn draws are made over the FULL grid, in echo order, exactly as the
% prior single-seed script did -- so a given seed reproduces that script's
% noise realisation. Only the STORAGE is restricted to mask voxels.

    Ne    = numel(TE);
    sigma = 1000 / snr;
    S0    = 1000 * double(msk);
    R2s   = 20   * double(msk);

    mi = find(msk);
    P  = zeros(numel(mi), Ne);
    W2 = zeros(numel(mi), Ne);

    for e = 1:Ne
        amp = S0 .* exp(-R2s * TE(e));
        ph  = 2*pi*gyro*B0_sim * f_true * 1e-6 * TE(e);
        z   = amp .* exp(1i*ph) + sigma*(randn(N) + 1i*randn(N))/sqrt(2);
        ze  = z(mi);
        P(:,e)  = angle(ze);
        W2(:,e) = abs(ze).^2;
    end
    clear amp ph z ze

    % Weighted straight-line fit of unwrapped phase vs TE, vectorised.
    % Algebraically identical to the prior script's per-voxel
    %     b = (A'*(w.*A)) \ (A'*(w.*y)),  A = [1 TE]
    % which is the standard closed form also used in fit_r2star_wls.m.
    y  = unwrap(P, [], 2);
    x  = repmat(TE(:).', numel(mi), 1);
    w  = W2;
    Sw   = sum(w,          2);
    Swx  = sum(w .* x,     2);
    Swy  = sum(w .* y,     2);
    Swxx = sum(w .* x.^2,  2);
    Swxy = sum(w .* x .* y,2);
    den  = Sw .* Swxx - Swx.^2;
    bad  = ~isfinite(den) | abs(den) < eps;
    den(bad) = 1;
    slope = (Sw .* Swxy - Swx .* Swy) ./ den;
    slope(bad) = 0;

    if verify
        % Run the ORIGINAL loop on a random subset and require agreement.
        % Do this once, on one task, before trusting the vectorised path --
        % this project does not adopt a rewritten estimator on assertion.
        A  = [ones(Ne,1), TE(:)];
        k  = randperm(numel(mi), min(2000, numel(mi)));
        rf = zeros(numel(k),1);
        for j = 1:numel(k)
            b = (A' * (W2(k(j),:)' .* A)) \ (A' * (W2(k(j),:)' .* unwrap(P(k(j),:))'));
            rf(j) = b(2);
        end
        d = max(abs(rf - slope(k)) ./ max(abs(rf), eps));
        fprintf('    VERIFY field fit: max relative difference vs loop = %.3e (n=%d)\n', d, numel(k));
        if d > 1e-9
            error('run_degrade_task:fieldFitMismatch', ...
                  'Vectorised field fit differs from the loop by %.3e', d);
        end
    end

    f_meas = zeros(N);
    f_meas(mi) = slope / (2*pi*gyro*B0_sim) * 1e6;
end

% =========================================================================
function V = box2(V)
% 2x2x2 box average (matches the prior script's decimation exactly).
    V = 0.125*( V(1:2:end-1,1:2:end-1,1:2:end-1) + V(2:2:end,1:2:end-1,1:2:end-1) ...
              + V(1:2:end-1,2:2:end,  1:2:end-1) + V(2:2:end,2:2:end,  1:2:end-1) ...
              + V(1:2:end-1,1:2:end-1,2:2:end)   + V(2:2:end,1:2:end-1,2:2:end)   ...
              + V(1:2:end-1,2:2:end,  2:2:end)   + V(2:2:end,2:2:end,  2:2:end) );
end

function i = find_label(L, name)
    i = NaN;
    for k = 1:numel(L.label)
        if strcmpi(strtrim(char(L.label(k).name)), name), i = k; return; end
    end
    error('run_degrade_task:noLabel', 'label "%s" not found', name);
end

function v = getenv_num(k, d)
    s = getenv(k);
    if isempty(s), v = d; else, v = str2double(s); end
end

function v = getenv_req(k)
    v = getenv(k);
    if isempty(v), error('run_degrade_task:env', 'environment variable %s is not set', k); end
end

function h = hostname()
    [~, h] = system('hostname'); h = strtrim(h);
end
