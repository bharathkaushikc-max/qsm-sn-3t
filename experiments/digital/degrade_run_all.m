function degrade_run_all(outdir)
%DEGRADE_RUN_ALL  Gate (d), an idempotence check, then all 53 sweep rows.
%
%   matlab -batch "addpath('pipeline/experiments'); degrade_run_all('results/degrade')"
%
%   Gate (d) is a HARD STOP: it pins the absolute noise scale that every other
%   condition is derived from, so nothing downstream is meaningful if it fails.
%
%   Gate (f) (B0-invariance) is NOT run here, deliberately. It is provable by
%   inspection and a solve would be theatre: medi_qsm's signature carries no B0
%   argument at all, and the kernel is dipole_kernel_3d(..., B0_dir) which takes
%   a DIRECTION. The magnitude of B0 therefore cannot reach the inversion by any
%   code path; it appears only in the forward phase synthesis. Structural proof
%   beats an empirical one here, and it is why "7T clean" is absent from the
%   condition table (docs/plan_degradation_and_pipeline10.md §A1).
%
%   Gates (a) and (b) are separate and still outstanding -- see the notes at the
%   end of this file.

    if nargin < 1 || isempty(outdir), outdir = fullfile('results','degrade'); end
    if ~exist(outdir,'dir'), mkdir(outdir); end

    t0   = tic;
    root = fullfile(pwd,'data','qsm_challenge2');
    addpath(genpath(fullfile(root,'functions4challenge')));
    addpath(fullfile(pwd,'pipeline','utils'));
    addpath(fullfile(pwd,'pipeline','experiments'));

    C = degrade_config();
    fprintf('\n########## DEGRADATION SWEEP : %d rows ##########\n', numel(C));
    fprintf('started %s | threads %d\n', datestr(now,'yyyy-mm-dd HH:MM:SS'), maxNumCompThreads());

    % ================= GATE (d) — HARD STOP =============================
    fprintf('\n---- GATE (d) noise calibration (hard stop) ----\n');
    c5 = C(find(strcmp({C.label},'2mm_3T'),1));
    sd = calib_field_sd(root, c5);
    fprintf('  C5 realised field noise = %.4f ppb   (target 2.70 +/- 0.05)\n', sd);
    if abs(sd - 2.70) >= 0.05
        error('degrade_run_all:gateD', ...
              'GATE (d) FAILED: %.4f ppb vs 2.70 +/- 0.05. The absolute noise scale is wrong; every condition downstream would be mis-scaled. Stopping.', sd);
    end
    fprintf('  GATE (d) PASS\n');
    % Derived, reported, never an input:
    fprintf('  implied per-echo SNR at TE=0 (per-component) = %.2f\n', ...
            c5.snr*sqrt(2)/c5.noise_cal);

    % ================= sweep ============================================
    fprintf('\n---- solving %d rows ----\n', numel(C));
    failed = [];
    for i = 1:numel(C)
        try
            degrade_task(i, outdir);
        catch e
            failed(end+1) = i; %#ok<AGROW>
            fprintf(2,'  [%03d] FAILED: %s\n', i, e.message);
        end
        fprintf('    ---- %d/%d done, %.2f h elapsed ----\n', i, numel(C), toc(t0)/3600);
    end

    % ================= idempotence (informational) ======================
    % Re-solve row 1 and compare. Not a hard stop: MATLAB's threaded reductions
    % use a pairwise tree whose shape depends on thread count, so the last ulps
    % of the ADMM cost terms can differ. A LARGE difference means hidden state.
    fprintf('\n---- idempotence re-solve of row 1 ----\n');
    tmpdir = fullfile(outdir,'_idem');
    if ~exist(tmpdir,'dir'), mkdir(tmpdir); end
    try
        degrade_task(1, tmpdir);
        a = load(fullfile(outdir,'task_001.mat'),'res');
        b = load(fullfile(tmpdir,'task_001.mat'),'res');
        d = abs(a.res.sn_recon - b.res.sn_recon);
        fprintf('  |Delta SN recon| = %.3e ppm  %s\n', d, ternary(d < 1e-9,'(bit-stable)','(NON-DETERMINISTIC - investigate)'));
    catch e
        fprintf(2,'  idempotence check failed to run: %s\n', e.message);
    end

    % ================= summary ==========================================
    fprintf('\n########## SUMMARY ##########\n');
    done = dir(fullfile(outdir,'task_*.mat'));
    fprintf('  %d/%d outputs written | %.2f h total\n', numel(done), numel(C), toc(t0)/3600);
    if ~isempty(failed)
        fprintf(2,'  FAILED ROWS: %s\n', mat2str(failed));
    end
    missing = setdiff(1:numel(C), cellfun(@(n) sscanf(n,'task_%d.mat'), {done.name}));
    if ~isempty(missing)
        fprintf(2,'  MISSING ROWS: %s\n', mat2str(missing));
    else
        fprintf('  all rows present\n');
    end
    fprintf('finished %s\n', datestr(now,'yyyy-mm-dd HH:MM:SS'));
end

% =========================================================================
function sd = calib_field_sd(root, c)
% Field-noise realisation at this condition. No inversion: synthesis + fit only.
    gt = load_nii(fullfile(root,'Stage1',[c.sim 'GT'],'Chi.nii.gz'));
    mk = load_nii(fullfile(root,'Stage1', c.sim,     'MaskBrainExtracted.nii.gz'));
    chi1 = double(gt.img); m1 = double(mk.img); clear gt mk
    sz = 2*floor(size(chi1)/2);
    b2 = @(V) 0.125*( V(1:2:end-1,1:2:end-1,1:2:end-1)+V(2:2:end,1:2:end-1,1:2:end-1) ...
                    + V(1:2:end-1,2:2:end,1:2:end-1)  +V(2:2:end,2:2:end,1:2:end-1) ...
                    + V(1:2:end-1,1:2:end-1,2:2:end)  +V(2:2:end,1:2:end-1,2:2:end) ...
                    + V(1:2:end-1,2:2:end,2:2:end)    +V(2:2:end,2:2:end,2:2:end) );
    chiT = b2(chi1(1:sz(1),1:sz(2),1:sz(3)));
    msk  = b2(m1(1:sz(1),1:sz(2),1:sz(3))) > 0.5;
    chiT = chiT .* double(msk);
    N = size(chiT);
    D = double(dipole_kernel_3d(N(1),N(2),N(3),[2 2 2],[0;0;1]));
    f_true = real(ifftn(D .* fftn(chiT)));

    rng(c.seed,'twister');
    gyro = 42.577e6; TE = c.TE(:).'; Ne = numel(TE);
    sigma = 1000/c.snr*c.noise_cal;
    S0 = 1000*double(msk); R2s = 20*(c.B0/2.89)*double(msk);
    mi = find(msk); P = zeros(numel(mi),Ne); W2 = zeros(numel(mi),Ne);
    for e = 1:Ne
        z = (S0.*exp(-R2s*TE(e))) .* exp(1i*2*pi*gyro*c.B0*f_true*1e-6*TE(e)) ...
            + sigma*(randn(N)+1i*randn(N))/sqrt(2);
        ze = z(mi); P(:,e) = angle(ze); W2(:,e) = abs(ze).^2;
    end
    y = unwrap(P,[],2); x = repmat(TE,numel(mi),1); w = W2;
    Sw=sum(w,2); Swx=sum(w.*x,2); Swy=sum(w.*y,2);
    Swxx=sum(w.*x.^2,2); Swxy=sum(w.*x.*y,2);
    den = Sw.*Swxx - Swx.^2; den(abs(den)<eps)=1;
    fm = ((Sw.*Swxy - Swx.*Swy)./den)/(2*pi*gyro*c.B0)*1e6;
    sd = 1e3*std(fm - f_true(mi));
end

function s = ternary(c,a,b)
    if c, s = a; else, s = b; end
end

% =========================================================================
% STILL OUTSTANDING (run separately, both need a different setup):
%   Gate (a)  re-run archive/session_2026-07-31_artifacts/scripts/sn_degradation.m
%             verbatim under the current fixed solver. Does 96.5/85.6/84.9/93.5/75.0
%             reproduce? Write the outcome down EITHER WAY -- if it does not, those
%             numbers fall under the blanket retraction too.
%   Gate (b)  Challenge 2.0 Sim1 inversion-only RMSE must read 37.7% at
%             lambda=3e-4, mu=0.1, MERIT off, edge_k=Inf, 200 iter. This uses the
%             challenge's OWN provided field map (Stage1/Sim1/Frequency.nii.gz),
%             not a forward-simulated one, so it needs its own loader and a units
%             check on that file. Any drift here invalidates everything.
