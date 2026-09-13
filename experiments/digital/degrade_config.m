function C = degrade_config()
%DEGRADE_CONFIG  Work table for the quantified degradation curve.
%
%   Conditions and rationale: docs/plan_degradation_and_pipeline10.md §A1-A4.
%   One struct element per solve. The index into C is the unit of work, so the
%   same table drives a local serial run and (later) a PBS array job.
%
%   Deliberate differences from the prior single-seed experiment
%   (archive/session_2026-07-31_artifacts/scripts/sn_degradation.m):
%     * field strength is now a condition axis (it was fixed at 2.89 T)
%     * lambda is FROZEN at 3e-4 for every curve point; the old script hardcoded
%       3e-5 clean / 3e-4 noisy, which made its clean-vs-noisy contrast partly a
%       lambda contrast and is why its numbers are unquotable as a curve
%     * seeds are recorded per row instead of a single hard-wired rng(3)
%     * "7T clean" is ABSENT by design: the ppm forward model has no B0-magnitude
%       dependence, so it is bit-identical to "3T clean". Gate (f) proves this
%       once rather than paying for it in every condition.

    N_SEEDS = 10;          % plan A3: set by SD-estimation precision, not power
    LAMBDA  = 3e-4;        % plan A4: frozen. Do not tune per condition.
    SIM     = 'Sim1';

    % --- Noise calibration: anchor on FIELD noise, not per-echo SNR ---------
    % "Per-echo SNR 19" is convention-dependent and must not be the anchor.
    % The project's measured 19 came from an UNWEIGHTED log-fit residual
    % (sigma_lnS = R2star*sqrt((1-R2gof)*SumSq/(N-2))), i.e. an echo-AVERAGED
    % magnitude SNR. The simulator instead injects sigma*(randn+1i*randn)/sqrt(2)
    % -- per-component SD sigma/sqrt(2), so per-component SNR is 19*sqrt(2) --
    % and then decays the signal with R2*, which reweights the phase fit and
    % down-weights the highest-leverage late echoes. Those two effects only
    % partially cancel: uncalibrated, C5 (2mm/3T = MID254's actual operating
    % point) simulated 2.891 ppb against the project's MEASURED 2.70 ppb, 7.4% high.
    % Verified by hand: decay-aware weighted-LS with this convention predicts
    % 2.879 ppb, matching the simulator to 0.4% -- so the simulator is internally
    % consistent and it was the analytic target that was mis-specified.
    %
    % Resolution: field noise in ppb is what actually drives chi noise, so make
    % that the anchor. The PHYSICS sets the ratios between conditions (voxel
    % volume, B0, TE span); the MEASUREMENT sets the absolute scale. One global
    % factor pinned on C5 therefore calibrates every condition consistently.
    %   K = 2.70 / 2.891 = 0.9339
    % Gate (d) asserts C5 realises 2.70 +/- 0.05 ppb. Per-echo SNR becomes a
    % DERIVED, reported quantity -- never an input.
    NOISE_CAL = 2.70 / 2.891;

    TE_3T = [4 12 20 28 36] * 1e-3;   % s, MID254's echo train
    TE_7T = [2  5  8 11 14] * 1e-3;   % s, shortened because T2* ~halves at 7T

    % id  label              ds   B0(T)   TE      SNR1    (SNR1=Inf -> deterministic)
    K = { 1, '1mm_clean',      1, 2.8900, TE_3T, Inf
          2, '1mm_3T',         1, 2.8900, TE_3T, 2.375
          3, '1mm_7T',         1, 7.0000, TE_7T, 5.7500
          4, '2mm_clean',      2, 2.8900, TE_3T, Inf
          5, '2mm_3T',         2, 2.8900, TE_3T, 19.000
          6, '2mm_7T',         2, 7.0000, TE_7T, 46.000
          7, '1mm_3T_matched', 1, 2.8900, TE_3T, 19.000 };

    C = struct('id',{},'label',{},'sim',{},'ds',{},'B0',{},'TE',{}, ...
               'snr',{},'noise_cal',{},'lambda',{},'seed',{},'rep',{},'det',{},'save_vol',{});

    for k = 1:size(K,1)
        det_k = isinf(K{k,6});
        n     = N_SEEDS;
        if det_k, n = 1; end            % a seed sweep of a noiseless forward
                                        % model just re-measures one number
        for r = 1:n
            C(end+1) = struct( ...
                'id',       K{k,1}, ...
                'label',    K{k,2}, ...
                'sim',      SIM, ...
                'ds',       K{k,3}, ...
                'B0',       K{k,4}, ...
                'TE',       K{k,5}, ...
                'snr',      K{k,6}, ...
                'noise_cal',NOISE_CAL, ...
                'lambda',   LAMBDA, ...
                'seed',     seed_for(K{k,1}, r, det_k), ...
                'rep',      r, ...
                'det',      det_k, ...
                'save_vol', (r == 1)); %#ok<AGROW>  keep one volume per condition
        end
    end

    % Off-curve diagnostic: quantifies regularisation headroom at 1mm clean.
    % Reported as a footnote, NEVER plotted on the curve (plan A4).
    C(end+1) = struct('id',99,'label','1mm_clean_lam3e-5','sim',SIM,'ds',1, ...
                      'B0',2.8900,'TE',TE_3T,'snr',Inf,'noise_cal',NOISE_CAL, ...
                      'lambda',3e-5,'seed',NaN,'rep',1,'det',true,'save_vol',true);

    assert(numel(C) == 53, ...
        'degrade_config: expected 53 rows, built %d - an off-by-one here shifts every seed', ...
        numel(C));
end

function s = seed_for(id, rep, det_k)
% Readable and collision-free: 2007 == condition 2, replicate 7.
% Independent of lambda by construction, so that if a lambda comparison is ever
% run the noise realisation is held fixed and the comparison stays paired.
% NOTE: common random numbers across RESOLUTIONS are not achievable -- the 1mm
% and 2mm grids consume different numbers of randn draws, so the streams diverge
% after the first echo whatever seed is used. Do not claim paired noise across
% resolutions (plan A3).
    if det_k
        s = NaN;                       % deterministic: no seed is used
    else
        s = 1000*id + rep;
    end
end
