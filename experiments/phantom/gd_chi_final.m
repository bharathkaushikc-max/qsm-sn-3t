function gd_chi_final(outdir)
%GD_CHI_FINAL  The working recipe, applied to the real phantom.
%
%   matlab -batch "addpath('pipeline/experiments'); gd_chi_final('results/gd')"
%
%   RECIPE, and why each step is what it is:
%     TEMPORAL unwrap along TE   - NOT Laplacian. Laplacian unwrapping
%           reconstructs phase from its Laplacian, and a uniform field inside a
%           cylinder is harmonic (Laplacian zero), so it discards exactly the
%           signal we are measuring. Measured on synthetic: it introduced 7 ppb
%           of field error and flipped tube F's sign (+0.423 -> -0.315 ppm).
%           Temporal unwrapping works echo-to-echo and preserves spatial structure.
%     ODD/EVEN split field fit   - bipolar readout; measured odd/even discrepancy
%           in the real data is 31.7 ppb against a 31 ppb full-scale tube signal.
%     POLYNOMIAL background      - NOT V-SHARP, for the same harmonic reason.
%           V-SHARP recovered the known local field with 4.10 ppb error against
%           5.85 ppb of signal and cut chi recovery to 27%.
%     INTERNAL-FIELD chi         - no dipole inversion. Inside a cylinder the
%           field is (dchi/6)(3cos^2 theta - 1), so chi follows from geometry.
%
%   The synthetic control runs first. If it does not reproduce r2 ~0.99, the
%   recipe is not working and the real numbers below are meaningless.

    if nargin < 1, outdir = fullfile('results','gd'); end
    addpath(fullfile(pwd,'pipeline','utils'));
    S = load(fullfile(outdir,'mid86_for_matlab.mat'));
    R = load(fullfile(outdir,'gd_chi_result.mat'));
    LET = 'ABCDEF';
    gd = double(S.gd_mM(:)); gf = double(S.gfac(:));
    vox = double(S.voxel_mm(:)).'; b0dir = double(S.B0_dir(:));
    te = double(S.te_ms(:)).'*1e-3; B0 = double(S.B0_T); gyro = 42.577e6;
    msk = R.msk2; cores = R.cores; N = size(msk);
    mag = double(S.mag);

    %% ---------- synthetic control -----------------------------------
    fprintf('======== CONTROL: synthetic, truth known ========\n');
    cyl = jsondecode(fileread(fullfile(outdir,'tube_cylfit.json')));
    chi_true = zeros(N);
    [X,Y,Z] = ndgrid(1:N(1),1:N(2),1:N(3));
    for i = 1:6
        c = cyl(i).centre(:).'; u = cyl(i).axis(:).';
        d = [X(:)-c(1), Y(:)-c(2), Z(:)-c(3)];
        t = d*u.'; perp = sqrt(max(sum(d.^2,2)-t.^2,0));
        chi_true((perp<=7.4) & (abs(t)<=cyl(i).half_len_mm)) = 0.34*cyl(i).gd;
    end
    chi_true = chi_true .* double(msk);
    D = double(dipole_kernel_3d(N(1),N(2),N(3),vox,b0dir));
    f_loc = real(ifftn(D .* fftn(chi_true)));
    bg = 0.60*((X-N(1)/2)/N(1) + 0.6*((Y-N(2)/2)/N(2)).^2 - 0.4*(Z-N(3)/2)/N(3));
    f_tot = (f_loc + bg) .* double(msk);
    phs_s = zeros([N numel(te)]);
    for e = 1:numel(te)
        phs_s(:,:,:,e) = angle(exp(1i*2*pi*gyro*B0*f_tot*1e-6*te(e)));
    end
    fprintf('  synthetic background: total field std %.1f ppb (real data: %.1f)\n', ...
            1e3*std(f_tot(msk)), 1e3*std(R.f_avg(msk)));
    [ms, ps, r2s] = recipe(phs_s, mag, te, msk, cores, gd, gf, gyro, B0, LET, f_tot);
    fprintf('  CONTROL chi slope %+.4f (want 0.34) r2 %.3f\n', ps(2), r2s);
    if r2s < 0.8
        fprintf(2,'  *** CONTROL FAILED - real numbers below are not meaningful ***\n');
    end

    %% ---------- real data --------------------------------------------
    fprintf('\n======== REAL DATA ========\n');
    [mr, pr, r2r] = recipe(double(S.phs), mag, te, msk, cores, gd, gf, gyro, B0, LET, []);

    fprintf('\n%-5s %7s %11s %11s %9s\n','tube','[Gd]','measured','expected','ratio');
    fprintf('%s\n', repmat('-',1,48));
    for i = 1:6
        ex = 0.34*gd(i);
        if ex > 0
            fprintf('%-5s %7.3f %11.4f %11.4f %9.2f\n', LET(i), gd(i), mr(i), ex, mr(i)/ex);
        else
            fprintf('%-5s %7.3f %11.4f %11.4f %9s\n', LET(i), gd(i), mr(i), ex, '-');
        end
    end
    fprintf('\nREAL chi vs [Gd]: slope %+.4f ppm/mM (expect 0.34)  intercept %+.4f  r2 %.3f\n', ...
            pr(2), pr(1), r2r);
    fprintf('  ratio to expected: %.2fx\n', pr(2)/0.34);
    fprintf('  chi-slope / R2*-slope = %.4f ppm/Hz  (literature 0.34/5.09 = 0.0668)\n', pr(2)/15.77);

    % SN-matched tube: at 0.25 mM, expected chi 0.085 ppm vs the digital SN's 0.0904
    fprintf('\nSN-MATCHED POINT (tube D, 0.25 mM -> 0.085 ppm; digital SN is 0.0904 ppm)\n');
    fprintf('  measured %.4f ppm, i.e. %.1f%% of expected\n', mr(4), 100*mr(4)/(0.34*0.25));

    save(fullfile(outdir,'gd_chi_final.mat'),'mr','pr','r2r','ms','ps','r2s','gd','gf');
    fprintf('\nwrote %s\n', fullfile(outdir,'gd_chi_final.mat'));
end

% =====================================================================
function [meas, p, r2] = recipe(phs, mag, te, msk, cores, gd, gf, gyro, B0, LET, f_known)
    N = size(msk); ne = numel(te);
    % TEMPORAL unwrap along the echo dimension, over ALL echoes (dTE 5 ms keeps
    % the step below pi); odd/even subsets are taken AFTER unwrapping, because
    % their 10 ms spacing would alias on its own.
    uph = unwrap(phs, [], 4);
    fo = fitf(uph, mag, te, 1:2:ne, msk, gyro, B0);
    fe = fitf(uph, mag, te, 2:2:ne, msk, gyro, B0);
    f  = 0.5*(fo + fe);
    d  = abs(fo - fe);
    fprintf('  odd/even discrepancy %.1f ppb | field std %.1f ppb\n', ...
            1e3*mean(d(msk)), 1e3*std(f(msk)));
    if ~isempty(f_known)
        e = f(msk) - f_known(msk);
        fprintf('  field error vs truth: std %.2f ppb, bias %+.2f ppb\n', 1e3*std(e), 1e3*mean(e));
    end

    % polynomial background over the agar, tubes excluded
    tubes = cores > 0;
    [dx,dy,dz] = ndgrid(-6:6,-6:6,-6:6);
    zone = convn(double(tubes), double(dx.^2+dy.^2+dz.^2<=36), 'same') > 0.5;
    agar = msk & ~zone;
    ia = find(agar); [x,y,z] = ind2sub(N, ia);
    x=(x-N(1)/2)/N(1); y=(y-N(2)/2)/N(2); z=(z-N(3)/2)/N(3);
    A=[ones(size(x)) x y z x.^2 y.^2 z.^2 x.*y x.*z y.*z x.^3 y.^3 z.^3];
    b = A \ f(ia);
    im=find(msk); [xa,ya,za]=ind2sub(N,im);
    xa=(xa-N(1)/2)/N(1); ya=(ya-N(2)/2)/N(2); za=(za-N(3)/2)/N(3);
    Aa=[ones(size(xa)) xa ya za xa.^2 ya.^2 za.^2 xa.*ya xa.*za ya.*za xa.^3 ya.^3 za.^3];
    fb = zeros(N); fb(im) = f(im) - Aa*b;
    fprintf('  after polynomial removal: residual std %.2f ppb\n', 1e3*std(fb(msk)));

    ref = median(fb(cores==1 & msk)); if ~isfinite(ref), ref = 0; end
    meas = nan(6,1);
    for i = 1:6
        c = cores==i & msk;
        if nnz(c) > 100, meas(i) = (median(fb(c)) - ref)/gf(i); end
    end
    ok = isfinite(meas);
    Q = [ones(nnz(ok),1) gd(ok)];
    p = Q \ meas(ok);
    r2 = 1 - sum((meas(ok)-Q*p).^2)/max(sum((meas(ok)-mean(meas(ok))).^2), eps);
end

function f = fitf(uph, mag, te, idx, msk, gyro, B0)
    N = size(msk);
    y = reshape(uph(:,:,:,idx), [], numel(idx));
    w = reshape(mag(:,:,:,idx), [], numel(idx)).^2;
    t = te(idx); t = t(:).';
    Xm = repmat(t, size(y,1), 1);
    Sw=sum(w,2); Swx=sum(w.*Xm,2); Swy=sum(w.*y,2);
    Swxx=sum(w.*Xm.^2,2); Swxy=sum(w.*Xm.*y,2);
    den = Sw.*Swxx - Swx.^2; bad=~isfinite(den)|abs(den)<eps; den(bad)=1;
    s = (Sw.*Swxy - Swx.*Swy)./den; s(bad)=0;
    f = reshape(s, N)/(2*pi*gyro*B0)*1e6 .* double(msk);
end
