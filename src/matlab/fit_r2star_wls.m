function [R2star, S0, gof] = fit_r2star_wls(mag, TE, use_weights)
% FIT_R2STAR_WLS  Log-linear R2* fit, optionally magnitude^2-weighted.
%
%  [R2star, S0, gof] = fit_r2star_wls(mag, TE, use_weights)
%
%  Fits  ln S(TE) = ln S0 - R2* * TE  by (weighted) least squares.
%
%  Input:
%    mag         - [Nvox x Necho] magnitudes (a single [1 x Necho] row is fine)
%    TE          - [1 x Necho] echo times [s]
%    use_weights - true  -> w = S^2  (weighted; the BLUE choice, see below)
%                  false -> w = 1    (plain OLS; legacy behaviour)
%
%  Output:
%    R2star - [Nvox x 1] relaxation rate [Hz]. NOT clipped: the caller applies
%             its own physiological bounds.
%    S0     - [Nvox x 1] extrapolated TE=0 amplitude
%    gof    - [Nvox x 1] UNWEIGHTED R^2 of the log-domain fit. Deliberately
%             unweighted so it stays directly comparable with values stored by
%             earlier runs (and so the SNR-from-gof derivation remains valid).
%
%  Why weighting:
%    The log transform is heteroscedastic. For magnitude noise sigma,
%    var(ln S) ~ sigma^2 / S^2, so late low-signal echoes carry far more
%    log-domain noise. Unweighted OLS gives them equal leverage and inflates
%    var(R2*). The optimal (BLUE) weight is w = 1/var = S^2/sigma^2 ~ S^2.
%
%    pipeline_01 already applies exactly this w = |S|^2 weighting to its FIELD
%    MAP fit; applying it to R2* removes an internal inconsistency.
%
%  Ref: Veraart et al., NeuroImage 2013;81:335-346 (weighted log-linear fitting).
%  Test: pipeline/tests/test_r2star_weighted.m

    if nargin < 3, use_weights = true; end

    TE = TE(:).';                      % [1 x Necho]
    mag = max(double(mag), 1e-10);     % magnitudes are positive; guard log(0)
    if isvector(mag) && size(mag,1) == numel(TE) && size(mag,2) == 1
        mag = mag.';                   % accept a column of echoes
    end

    y = log(mag);                      % [Nvox x Necho]
    x = repmat(TE, size(mag,1), 1);

    if use_weights
        w = mag.^2;
    else
        w = ones(size(mag));
    end

    % Closed-form weighted straight-line fit, vectorised over voxels.
    Sw   = sum(w,        2);
    Swx  = sum(w .* x,   2);
    Swy  = sum(w .* y,   2);
    Swxx = sum(w .* x.^2, 2);
    Swxy = sum(w .* x .* y, 2);

    denom = Sw .* Swxx - Swx.^2;
    bad = ~isfinite(denom) | abs(denom) < eps;
    denom(bad) = 1;                    % avoid 0/0; results zeroed below

    slope     = (Sw  .* Swxy - Swx .* Swy)  ./ denom;   % = -R2*
    intercept = (Swy .* Swxx - Swx .* Swxy) ./ denom;   % = ln S0

    R2star = -slope;
    S0     = exp(intercept);

    R2star(bad) = 0;
    S0(bad)     = 0;

    if nargout > 2
        y_fit  = intercept + slope .* x;
        SS_res = sum((y - y_fit).^2, 2);
        SS_tot = sum((y - mean(y, 2)).^2, 2);
        gof = max(0, 1 - SS_res ./ max(SS_tot, eps));
        gof(bad) = 0;
    end

end
