function gd_phase_synth(outdir)
%GD_PHASE_SYNTH  Test the last untested link: wrapped phase -> field map.
%
%   matlab -batch "addpath('pipeline/experiments'); gd_phase_synth('results/gd')"
%
%   Every synthetic test so far built the FIELD analytically and fed it straight
%   to V-SHARP, so the chain from wrapped phase through Laplacian unwrapping and
%   the phase-vs-TE fit has never been checked against a known answer. It is now
%   the only untested link, and the evidence points at it: the measured bipolar
%   odd/even discrepancy is 31.7 ppb, larger than tube F's entire 31 ppb signal.
%
%   Four cases, each starting from the SAME known chi:
%     1 clean phase, no wrapping           - is the fit itself sound?
%     2 wrapped phase                      - does Laplacian unwrapping survive?
%     3 wrapped + bipolar error            - does the odd/even split rescue it?
%     4 wrapped + bipolar, JOINT 8-echo fit- what the naive fit would have given
%
%   Background removal is the polynomial fit (V-SHARP is excluded: it was shown
%   to destroy 73% of the signal on this geometry). Chi comes from the cylinder
%   internal-field relation, so no dipole inversion is involved.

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

    % ---- known truth --------------------------------------------------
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
    f_local = real(ifftn(D .* fftn(chi_true)));
    bg = 0.15*((X-N(1)/2)/N(1) + 0.6*((Y-N(2)/2)/N(2)).^2 - 0.4*(Z-N(3)/2)/N(3));
    f_total = (f_local + bg) .* double(msk);
    fprintf('known: local field std %.2f ppb | with background %.2f ppb\n', ...
            1e3*std(f_local(msk)), 1e3*std(f_total(msk)));

    % ---- bipolar error: alternating, linear along readout -------------
    % scaled so the resulting odd/even FIELD discrepancy matches the 31.7 ppb
    % measured in the real data
    xr = (Y - N(2)/2);                       % readout runs along array dim2
    bwr = [219 239 260 280 299 322 338 357]; bwr = bwr/bwr(1);
    alpha = 2.2e-4;                          % rad per mm at echo 1, tuned below

    pred = 1e3*0.34*gd.*gf;
    names = {'1 clean, no wrap','2 wrapped','3 wrapped+bipolar (odd/even)', ...
             '4 wrapped+bipolar (JOINT 8)'};
    for cse = 1:4
        ph = zeros([N numel(te)]);
        for e = 1:numel(te)
            p = 2*pi*gyro*B0*f_total*1e-6*te(e);
            if cse >= 3
                p = p + ((-1)^(e-1)) * alpha * bwr(e) * xr;
            end
            if cse >= 2, p = angle(exp(1i*p)); end     % wrap
            ph(:,:,:,e) = p;
        end

        if cse >= 2
            for e = 1:numel(te)
                ph(:,:,:,e) = laplacian_unwrap_3d(ph(:,:,:,e), msk);
            end
        end

        if cse == 4
            f = fitf(ph, mag, te, 1:8, msk, gyro, B0);
        else
            f = 0.5*(fitf(ph,mag,te,1:2:8,msk,gyro,B0) + fitf(ph,mag,te,2:2:8,msk,gyro,B0));
        end
        if cse == 3
            fo = fitf(ph,mag,te,1:2:8,msk,gyro,B0); fe = fitf(ph,mag,te,2:2:8,msk,gyro,B0);
            dd = abs(fo-fe);
            fprintf('\n  [case 3] injected odd/even discrepancy = %.1f ppb (real data: 31.7)\n', ...
                    1e3*mean(dd(msk)));
        end

        % field error vs truth, then polynomial background removal and chi
        err = f(msk) - f_total(msk);
        meas = chi_from_poly(f, msk, cores, gf);
        ok = isfinite(meas);
        Q = [ones(nnz(ok),1) gd(ok)];
        pc = Q \ meas(ok);
        r2 = 1 - sum((meas(ok)-Q*pc).^2)/max(sum((meas(ok)-mean(meas(ok))).^2), eps);
        fprintf('\n%-30s field err %6.2f ppb | chi slope %+.4f (want 0.34) r2 %.3f\n', ...
                names{cse}, 1e3*std(err), pc(2), r2);
        fprintf('   per tube ppm:');
        for i = 1:6
            fprintf('  %s %+.3f', LET(i), meas(i));
        end
        fprintf('   (true:');
        for i = 1:6
            fprintf(' %+.3f', 0.34*gd(i));
        end
        fprintf(')\n');
    end

    fprintf('\n======== READ THIS ========\n');
    fprintf('If case 1 and 2 recover ~0.34 the unwrap and fit are SOUND.\n');
    fprintf('If case 3 also recovers it, the odd/even split handles the bipolar error\n');
    fprintf('  and the real-data failure is something else in the acquisition.\n');
    fprintf('If case 3 fails where 2 succeeded, the bipolar error is the culprit and\n');
    fprintf('  the odd/even split is NOT sufficient at this amplitude.\n');
end

function f = fitf(uph, mag, te, idx, msk, gyro, B0)
    N = size(msk);
    y = reshape(uph(:,:,:,idx), [], numel(idx));
    w = reshape(mag(:,:,:,idx), [], numel(idx)).^2;
    t = te(idx); t = t(:).';
    Xm = repmat(t, size(y,1), 1);
    Sw=sum(w,2); Swx=sum(w.*Xm,2); Swy=sum(w.*y,2);
    Swxx=sum(w.*Xm.^2,2); Swxy=sum(w.*Xm.*y,2);
    den = Sw.*Swxx - Swx.^2; bad = ~isfinite(den)|abs(den)<eps; den(bad)=1;
    s = (Sw.*Swxy - Swx.*Swy)./den; s(bad)=0;
    f = reshape(s, N)/(2*pi*gyro*B0)*1e6 .* double(msk);
end

function meas = chi_from_poly(F, msk, cores, gf)
    N = size(msk);
    tubes = cores > 0;
    [dx,dy,dz] = ndgrid(-6:6,-6:6,-6:6);
    zone = convn(double(tubes), double(dx.^2+dy.^2+dz.^2<=36), 'same') > 0.5;
    agar = msk & ~zone;
    idx = find(agar); [x,y,z] = ind2sub(N, idx);
    x=(x-N(1)/2)/N(1); y=(y-N(2)/2)/N(2); z=(z-N(3)/2)/N(3);
    A=[ones(size(x)) x y z x.^2 y.^2 z.^2 x.*y x.*z y.*z x.^3 y.^3 z.^3];
    b = A \ F(idx);
    ia=find(msk); [xa,ya,za]=ind2sub(N,ia);
    xa=(xa-N(1)/2)/N(1); ya=(ya-N(2)/2)/N(2); za=(za-N(3)/2)/N(3);
    Aa=[ones(size(xa)) xa ya za xa.^2 ya.^2 za.^2 xa.*ya xa.*za ya.*za xa.^3 ya.^3 za.^3];
    Fb=zeros(N); Fb(ia)=F(ia)-Aa*b;
    ref = median(Fb(cores==1 & msk)); if ~isfinite(ref), ref=0; end
    meas = nan(6,1);
    for i=1:6
        c = cores==i & msk;
        if nnz(c) > 100, meas(i) = (median(Fb(c))-ref)/gf(i); end
    end
end
