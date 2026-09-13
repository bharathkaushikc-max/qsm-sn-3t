function make_manifest(out_dir)
% MAKE_MANIFEST  Build the work manifests for the degradation sweep array jobs.
%
%   make_manifest('Z:\home\qsm\manifests')
%
% WHY A MANIFEST AND NOT ARITHMETIC ON PBS_ARRAY_INDEX:
%   PBS Pro's -J only accepts a contiguous range (optionally with a step) --
%   it CANNOT take an arbitrary list of indices. If 6 of 82 subjobs fail you
%   cannot say "-J 3,17,44,...". The manifest indirection solves this: the
%   array index is nothing but a ROW NUMBER into a CSV. To retry the failures
%   you write a new CSV containing only the failed rows and submit -J 1-6.
%   See make_retry_manifest.m.
%
% Two manifests are produced because 1 mm and 2 mm tasks differ ~8x in cost
% and must not share a walltime/memory request (RCS guidance: "set the
% resources to what is needed for a job but do not over specify").
%
% Columns (order is load-bearing -- run_degrade_task.m reads by name, but
% keep them stable so old result files stay interpretable):
%   task     row number == PBS_ARRAY_INDEX
%   stage    'pilot' (lambda selection, 1 seed) | 'prod' (multi-seed)
%   cond     condition id 1..6
%   label    human-readable condition name
%   sim      'Sim1' | 'Sim2'
%   ds       downsample factor: 1 => 1 mm, 2 => 2 mm
%   snr      per-echo SNR; Inf => noiseless (deterministic)
%   lambda   MEDI regularisation
%   seed     RNG seed, RECORDED here and re-recorded in the output
%   rep      replicate number within the condition (1..N_SEEDS)

    if nargin < 1 || isempty(out_dir), out_dir = pwd; end
    if ~exist(out_dir, 'dir'), mkdir(out_dir); end

    % ---------------------------------------------------------------------
    % EDIT HERE. Everything downstream is derived.
    % ---------------------------------------------------------------------
    N_SEEDS = 20;                                   % replicates per NOISY condition
    LAMBDAS = [1e-5 3e-5 1e-4 3e-4 1e-3];           % pilot grid (5 values)
    SIM     = 'Sim1';                               % add a Sim2 block to double up

    % 2 (resolution) x 3 (noise) factorial. Rows with snr==Inf are
    % deterministic -> exactly ONE run, no seed sweep (a seed sweep of a
    % noiseless forward model would just re-measure the same number 20 times).
    %      cond label          ds   snr
    C = { 1, '1mm_clean',       1,  Inf
          2, '1mm_snr19',       1,  19
          3, '1mm_snr6p7',      1,  6.7
          4, '2mm_clean',       2,  Inf
          5, '2mm_snr19',       2,  19
          6, '2mm_snr6p7',      2,  6.7 };

    % Production lambda per condition. Filled in AFTER the pilot stage from
    % merge_degrade_results.m; the placeholders below are the audit-doc values
    % (3e-5 noiseless / 3e-4 noisy, docs/audit/2026-07-23-medi-solver-defects.m).
    LAMBDA_PROD = containers.Map( ...
        {'1mm_clean','1mm_snr19','1mm_snr6p7','2mm_clean','2mm_snr19','2mm_snr6p7'}, ...
        { 3e-5,       3e-4,       3e-4,        3e-5,       3e-4,       3e-4 });

    % ---------------------------------------------------------------------
    rows = struct('stage',{},'cond',{},'label',{},'sim',{},'ds',{}, ...
                  'snr',{},'lambda',{},'seed',{},'rep',{});

    % ---- Stage A: lambda pilot. One seed, every lambda, every condition. ---
    for c = 1:size(C,1)
        for li = 1:numel(LAMBDAS)
            rows(end+1) = mkrow('pilot', C{c,1}, C{c,2}, SIM, C{c,3}, C{c,4}, ...
                                LAMBDAS(li), seed_for(C{c,1}, 1), 1); %#ok<AGROW>
        end
    end

    % ---- Stage B: production. Fixed lambda, N seeds on the noisy rows. ----
    for c = 1:size(C,1)
        n = N_SEEDS;
        if isinf(C{c,4}), n = 1; end                % deterministic
        for r = 1:n
            rows(end+1) = mkrow('prod', C{c,1}, C{c,2}, SIM, C{c,3}, C{c,4}, ...
                                LAMBDA_PROD(C{c,2}), seed_for(C{c,1}, r), r); %#ok<AGROW>
        end
    end

    T = struct2table(rows);

    % Split by resolution and renumber task = row index within each manifest.
    for ds = [1 2]
        S = T(T.ds == ds, :);
        S.task = (1:height(S)).';
        S = movevars(S, 'task', 'Before', 1);
        f = fullfile(out_dir, sprintf('manifest_%dmm.csv', ds));
        writetable(S, f);
        fprintf('%s : %d tasks  (pilot %d / prod %d)  -> submit  #PBS -J 1-%d\n', ...
            f, height(S), sum(strcmp(S.stage,'pilot')), sum(strcmp(S.stage,'prod')), height(S));
    end
end

function s = mkrow(stage, cond, label, sim, ds, snr, lambda, seed, rep)
    s = struct('stage',{stage},'cond',cond,'label',{label},'sim',{sim}, ...
               'ds',ds,'snr',snr,'lambda',lambda,'seed',seed,'rep',rep);
end

function s = seed_for(cond, rep)
% Deterministic, collision-free, and READABLE: seed 2019 == condition 2, rep 19.
% Independent streams per condition. True common-random-numbers across
% resolutions is NOT achievable here -- the 1 mm and 2 mm grids consume a
% different number of randn draws, so the streams diverge after the first
% echo whatever seed you use. Do not claim paired noise across resolutions.
    s = 1000*cond + rep;
end
