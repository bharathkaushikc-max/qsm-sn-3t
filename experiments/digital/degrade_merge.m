function degrade_merge(outdir)
%DEGRADE_MERGE  Aggregate the sweep into per-condition statistics and run the
%   pre-registered dominance test.
%
%   matlab -batch "addpath('pipeline/experiments'); degrade_merge('results/degrade')"
%
%   Reports, per condition: mean bias (ppb) vs the resolution-matched GT, the
%   across-seed SD of the ROI mean, total error sqrt(bias^2+SD^2), the implied
%   N_eff, and d_min = 2.8*SD (the smallest SN chi difference detectable at 80%
%   power). Plan reference: docs/plan_degradation_and_pipeline10.md §A3, §A5.

    if nargin < 1 || isempty(outdir), outdir = fullfile('results','degrade'); end
    addpath(fullfile(pwd,'pipeline','experiments'));

    f = dir(fullfile(outdir,'task_*.mat'));
    assert(~isempty(f), 'no task files in %s', outdir);
    R = struct('label',{},'id',{},'rep',{},'bias',{},'recon',{},'true',{}, ...
               'rmse',{},'sd_roi',{},'nvox',{},'field',{},'lambda',{});
    for k = 1:numel(f)
        S = load(fullfile(outdir,f(k).name));
        R(end+1) = struct('label',S.cfg.label,'id',S.cfg.id,'rep',S.cfg.rep, ...
            'bias',S.res.sn_bias_ppb,'recon',S.res.sn_recon,'true',S.res.sn_true, ...
            'rmse',S.res.rmse,'sd_roi',S.res.sn_recon_sd,'nvox',S.res.sn_nvox, ...
            'field',S.res.field_sd_ppb,'lambda',S.params.lambda); %#ok<AGROW>
    end
    fprintf('loaded %d rows\n\n', numel(R));

    labs = unique({R.label}, 'stable');
    fprintf('%-18s %3s %9s %8s %8s %8s %9s %8s %8s %9s\n', ...
        'condition','n','bias ppb','SD ppb','total','recov %','field ppb','N_eff','d_min','RMSE %');
    fprintf('%s\n', repmat('-',1,104));

    ST = struct();
    for i = 1:numel(labs)
        m = strcmp({R.label}, labs{i});
        b = [R(m).bias];  rc = [R(m).recon];  tr = [R(m).true];
        sdv = [R(m).sd_roi];  nv = [R(m).nvox];
        n = numel(b);
        mb = mean(b);
        sd = (n > 1) * std(b);                       % across-seed SD of the ROI mean
        tot = sqrt(mb^2 + sd^2);
        rec = 100*mean(rc)/mean(tr);
        % N_eff: how many INDEPENDENT samples the ROI behaves like
        if sd > 0, neff = (1e3*mean(sdv)/sd)^2; else, neff = NaN; end
        dmin = 2.8*sd;                               % 80% power, alpha .05, two-sample
        fprintf('%-18s %3d %9.2f %8.2f %8.2f %8.1f %9.2f %8.0f %8.2f %9.1f\n', ...
            labs{i}, n, mb, sd, tot, rec, mean([R(m).field]), neff, dmin, mean([R(m).rmse]));
        ST.(matlab.lang.makeValidName(labs{i})) = struct('b',b,'mb',mb,'sd',sd, ...
            'tot',tot,'n',n,'nvox',mean(nv));
    end

    fprintf('\n(N_eff = (voxelwise SD in ROI / across-seed SD of the ROI mean)^2.\n');
    fprintf(' d_min = 2.8*SD = smallest detectable SN chi difference at 80%% power.)\n');

    % ================= pre-registered dominance test =====================
    fprintf('\n===== PRE-REGISTERED TEST (plan A5) =====\n');
    need = {'x1mm_3T','x2mm_3T','x1mm_3T_matched','x1mm_clean'};
    have = all(cellfun(@(s) isfield(ST,s), need));
    if ~have
        fprintf('  condition labels missing; available: %s\n', strjoin(fieldnames(ST)',', '));
        return
    end
    C2 = ST.x1mm_3T;          % 1mm, SNR 2.375   (constant scan time)
    C5 = ST.x2mm_3T;          % 2mm, SNR 19      (MID254 operating point)
    C7 = ST.x1mm_3T_matched;  % 1mm, SNR 19      (matched-SNR resolution control)
    C1 = ST.x1mm_clean;

    % Total error is the fair comparator: bias alone ignores the variance that
    % actually limits detectability, and SD alone ignores regularisation shrinkage.
    d_res_matched = C5.tot - C7.tot;   % pure RESOLUTION (SNR held at 19)
    d_snr_1mm     = C2.tot - C7.tot;   % pure SNR        (resolution held at 1mm)
    d_res_scantim = C5.tot - C2.tot;   % resolution at constant SCAN TIME (confounded)

    fprintf('  total error (ppb): 1mm/SNR19 %.2f | 2mm/SNR19 %.2f | 1mm/SNR2.375 %.2f | 1mm clean %.2f\n', ...
        C7.tot, C5.tot, C2.tot, C1.tot);
    fprintf('  D_res  (resolution, SNR matched at 19) = %+.2f ppb\n', d_res_matched);
    fprintf('  D_snr  (SNR, resolution matched at 1mm) = %+.2f ppb\n', d_snr_1mm);
    fprintf('  D_res  (resolution at constant scan time, CONFOUNDED) = %+.2f ppb\n', d_res_scantim);

    if abs(d_snr_1mm) > 1e-9
        Rratio = abs(d_res_matched)/abs(d_snr_1mm);
        fprintf('\n  R = |D_res| / |D_snr| = %.2f\n', Rratio);
    else
        Rratio = Inf; fprintf('\n  R = Inf (D_snr indistinguishable from zero)\n');
    end

    % Seed-paired bootstrap CI on R. Conditions have independent noise streams,
    % so resample seeds within each condition (not paired across, which the plan
    % forbids for resolution contrasts).
    rng(20260806,'twister');
    nb = 20000; boots = zeros(nb,1);
    for k = 1:nb
        t5 = bsamp(C5.b); t7 = bsamp(C7.b); t2 = bsamp(C2.b);
        dr = t5 - t7; ds = t2 - t7;
        if abs(ds) < 1e-9, boots(k) = NaN; else, boots(k) = abs(dr)/abs(ds); end
    end
    boots = boots(isfinite(boots));
    ci = quantile(boots, [0.025 0.975]);
    fprintf('  seed-paired bootstrap 95%% CI on R: [%.2f, %.2f]  (n=%d resamples)\n', ...
        ci(1), ci(2), numel(boots));

    fprintf('\n  FALSIFICATION CLAUSES:\n');
    fprintf('   (a) CI contains 1?                         %s\n', yn(ci(1) <= 1 && ci(2) >= 1));
    fprintf('   (b) |D_snr| > |D_res|/3 ?                  %s\n', yn(abs(d_snr_1mm) > abs(d_res_matched)/3));
    fprintf('   (c) D_res consistent with 0?               %s\n', yn(abs(d_res_matched) < 1.0));
    fprintf('  Prediction was R > 5 with CI excluding 1 -> %s\n', ...
        ternary(Rratio > 5 && ci(1) > 1, 'SUPPORTED', 'NOT SUPPORTED'));

    save(fullfile(outdir,'summary.mat'), 'ST', 'R');
    fprintf('\nwrote %s\n', fullfile(outdir,'summary.mat'));
end

function t = bsamp(v)
    t = sqrt(mean(v(randi(numel(v),1,numel(v))))^2 + std(v(randi(numel(v),1,numel(v))))^2);
end
function s = yn(c), if c, s='YES  <-- FIRES'; else, s='no'; end, end
function s = ternary(c,a,b), if c, s=a; else, s=b; end, end
