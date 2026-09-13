function degrade_gates()
%DEGRADE_GATES  Cheap regression gates (c) and (d) plus a timing pilot.
%
%   Run from the project root:
%     matlab -batch "addpath('pipeline/experiments'); degrade_gates"
%
%   Gate (c): ground-truth SN constants reproduce (no solver, pure resampling).
%   Gate (d): the noise model reproduces the project's MEASURED field noise.
%   Pilot   : measures 2mm and 1mm solve time on this machine, which is what the
%             local-vs-HPC comparison and every walltime estimate depend on.
%
%   Plan reference: docs/plan_degradation_and_pipeline10.md §A6, §A8.

    root = fullfile(pwd,'data','qsm_challenge2');
    addpath(genpath(fullfile(root,'functions4challenge')));
    addpath(fullfile(pwd,'pipeline','utils'));
    addpath(fullfile(pwd,'pipeline','experiments'));

    fprintf('\n================ GATE (c): ground-truth constants ================\n');
    for ds = [1 2]
        [chiT, msk, sn_roi, vox] = local_load(root, 'Sim1', ds);
        gtv = chiT - mean(chiT(msk));
        m   = mean(gtv(sn_roi));
        exp_v = 0.0904; if ds==2, exp_v = 0.0839; end
        fprintf('  %d mm : SN GT mean = %.4f ppm  (expect %.4f)  %s | ROI %d vox | vox %g mm\n', ...
            ds, m, exp_v, tick(abs(m-exp_v) < 5e-4), nnz(sn_roi), vox(1));
    end

    fprintf('\n================ GATE (d): noise-model calibration ===============\n');
    % Closed form, from the project's own measured per-echo SNR of 19.
    TE    = [4 12 20 28 36]*1e-3;  B0 = 2.89;  gyro = 42.577e6;  snr = 19;
    sumsq = sum((TE - mean(TE)).^2);
    sig_w = (1/snr) / sqrt(sumsq);
    sig_a = 1e3 * sig_w / (2*pi*gyro*B0*1e-6);
    fprintf('  analytic: sigma_phi=1/%g=%.5f rad | SumSq=%.3e s^2 | sigma_w=%.4f rad/s\n', ...
            snr, 1/snr, sumsq, sig_w);
    fprintf('  analytic field noise = %.3f ppb   (project MEASURED 2.70 ppb)  %s\n', ...
            sig_a, tick(abs(sig_a-2.70) < 0.05));

    % Empirical: run the actual simulator at C5's operating point (2mm/3T/SNR19).
    C = degrade_config();
    c5 = C(find(strcmp({C.label},'2mm_3T'), 1));
    [chiT, msk, ~, vox] = local_load(root,'Sim1',c5.ds);
    N = size(chiT);
    D = double(dipole_kernel_3d(N(1),N(2),N(3),vox,[0;0;1]));
    f_true = real(ifftn(D .* fftn(chiT)));
    rng(c5.seed,'twister');
    sd = local_synth_sd(f_true, msk, c5, N);
    fprintf('  simulated field noise = %.3f ppb   (must be 2.70 +/- 0.05)      %s\n', ...
            sd, tick(abs(sd-2.70) < 0.05));

    fprintf('\n================ PILOT: solve timing on this machine =============\n');
    fprintf('  threads = %d\n', maxNumCompThreads());
    for ds = [2 1]
        [chiT, msk, ~, vox] = local_load(root,'Sim1',ds);
        N = size(chiT);
        D = double(dipole_kernel_3d(N(1),N(2),N(3),vox,[0;0;1]));
        f = real(ifftn(D .* fftn(chiT)));
        t = tic;
        evalc('medi_qsm(f, D, double(msk), msk, msk, 1000*double(msk), vox, 3e-4, 200, 1e-4, false, 0.1, 10, Inf);');
        el = toc(t);
        fprintf('  %d mm (%dx%dx%d, %d mask vox) : 200-iter solve = %.1f s (%.2f min)\n', ...
                ds, N, nnz(msk), el, el/60);
    end
    fprintf('\ndone\n');
end

function s = tick(ok)
    if ok, s = 'PASS'; else, s = '*** FAIL ***'; end
end

function [chiT, msk, sn_roi, vox] = local_load(root, sim, ds)
    gt = load_nii(fullfile(root,'Stage1',[sim 'GT'],'Chi.nii.gz'));
    mk = load_nii(fullfile(root,'Stage1', sim,     'MaskBrainExtracted.nii.gz'));
    sg = load_nii(fullfile(root,'Stage1',[sim 'GT'],'Segmentation.nii.gz'));
    L  = load(fullfile(root,'Stage1',[sim 'GT'],'label.mat'));
    chi1 = double(gt.img); m1 = double(mk.img); S1 = round(double(sg.img));
    sn_idx = NaN;
    for k = 1:numel(L.label)
        if strcmpi(strtrim(char(L.label(k).name)),'SNandSTN'), sn_idx = k; break; end
    end
    if ds == 1
        chiT = chi1; msk = m1 > 0.5; SS = S1; vox = [1 1 1];
    else
        sz = 2*floor(size(chi1)/2);
        b2 = @(V) 0.125*( V(1:2:end-1,1:2:end-1,1:2:end-1)+V(2:2:end,1:2:end-1,1:2:end-1) ...
                        + V(1:2:end-1,2:2:end,1:2:end-1)  +V(2:2:end,2:2:end,1:2:end-1) ...
                        + V(1:2:end-1,1:2:end-1,2:2:end)  +V(2:2:end,1:2:end-1,2:2:end) ...
                        + V(1:2:end-1,2:2:end,2:2:end)    +V(2:2:end,2:2:end,2:2:end) );
        chiT = b2(chi1(1:sz(1),1:sz(2),1:sz(3)));
        msk  = b2(m1(1:sz(1),1:sz(2),1:sz(3))) > 0.5;
        SS   = S1(1:2:sz(1)-1, 1:2:sz(2)-1, 1:2:sz(3)-1);
        vox  = [2 2 2];
    end
    chiT = chiT .* double(msk);
    sn_roi = (SS == sn_idx) & msk;
end

function sd = local_synth_sd(f_true, msk, c, N)
    gyro = 42.577e6; TE = c.TE(:).'; Ne = numel(TE);
    sigma = 1000/c.snr*c.noise_cal; S0 = 1000*double(msk);
    R2s = 20*(c.B0/2.89)*double(msk);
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
    slope = (Sw.*Swxy - Swx.*Swy)./den;
    fm = slope/(2*pi*gyro*c.B0)*1e6;
    sd = 1e3*std(fm - f_true(mi));
end
