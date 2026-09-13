function degrade_figures(outdir)
%DEGRADE_FIGURES  Corrected N_eff + the degradation-curve figures.
%
%   matlab -batch "addpath('pipeline/experiments'); degrade_figures('results/degrade')"
%
%   N_EFF, CORRECTED. The first attempt used the SD of chi WITHIN the ROI as the
%   voxelwise numerator, which is wrong: that quantity contains the genuine
%   anatomical variation of chi across the SN, not just noise. It returned
%   N_eff = 648 for a 184-voxel ROI, i.e. better-than-independent averaging,
%   which is impossible and was the tell.
%
%   The right numerator is the voxelwise NOISE. Each condition saved its rep-1
%   chi volume, and the matching noiseless condition on the same grid is also
%   saved, so
%       noise_voxel(r) = chi_noisy_rep1(r) - chi_clean(r)
%   isolates the noise-induced perturbation directly (the deterministic
%   regularisation bias cancels in the subtraction). Then
%       N_eff = ( SD_voxel[noise] / SD_acrossSeed[ROI mean] )^2
%   which is bounded above by the voxel count when the noise is independent, and
%   falls below it exactly to the degree the noise is spatially correlated --
%   which is the thing being measured.

    if nargin < 1 || isempty(outdir), outdir = fullfile('results','degrade'); end
    L = load(fullfile(outdir,'summary.mat'));   % ST, R
    R = L.R;
    labs = unique({R.label},'stable');

    % ---- gather per-condition stats + the rep-1 volumes -------------------
    S = struct();
    for i = 1:numel(labs)
        m = strcmp({R.label}, labs{i});
        b = [R(m).bias];
        key = matlab.lang.makeValidName(labs{i});
        S.(key) = struct('label',labs{i},'n',numel(b),'bias',mean(b), ...
            'sd',(numel(b)>1)*std(b),'recov',100*mean([R(m).recon])/mean([R(m).true]), ...
            'rmse',mean([R(m).rmse]),'field',mean([R(m).field]), ...
            'nvox',mean([R(m).nvox]),'ds',NaN,'chi',[],'mask',[]);
        idx = find(m & ([R.rep]==1), 1);
        if ~isempty(idx)
            fn = fullfile(outdir, sprintf('task_%03d.mat', find(m,1) + 0));
        end
    end

    % load rep-1 volumes by scanning the files (robust to ordering)
    f = dir(fullfile(outdir,'task_*.mat'));
    vols = struct();
    for k = 1:numel(f)
        d = load(fullfile(outdir,f(k).name));
        if isfield(d,'chi') && d.cfg.rep == 1
            key = matlab.lang.makeValidName(d.cfg.label);
            vols.(key) = struct('chi',double(d.chi),'mask',logical(d.mask), ...
                                'ds',d.cfg.ds,'label',d.cfg.label);
        end
    end
    fprintf('rep-1 volumes available for: %s\n\n', strjoin(fieldnames(vols)',', '));

    % ---- corrected N_eff --------------------------------------------------
    clean1 = 'x1mm_clean'; clean2 = 'x2mm_clean';
    fprintf('%-18s %8s %10s %12s %10s %10s\n', ...
        'condition','ROI vox','SD_mean','SD_voxNoise','N_eff','vox/N_eff');
    fprintf('%s\n', repmat('-',1,72));
    keys = fieldnames(S);
    for i = 1:numel(keys)
        k = keys{i};
        S.(k).neff = NaN;
        if S.(k).sd <= 0 || ~isfield(vols,k), continue; end
        base = clean1; if vols.(k).ds == 2, base = clean2; end
        if ~isfield(vols, base), continue; end
        a = vols.(k); c = vols.(base);
        if ~isequal(size(a.chi), size(c.chi)), continue; end
        roi = a.mask & c.mask;
        noise = a.chi(roi) - c.chi(roi);          % bias cancels; noise remains
        sd_vox = 1e3*std(noise);                  % ppb
        neff = (sd_vox / S.(k).sd)^2;
        S.(k).neff = neff; S.(k).sd_vox = sd_vox;
        fprintf('%-18s %8.0f %10.2f %12.2f %10.1f %10.1f\n', ...
            S.(k).label, S.(k).nvox, S.(k).sd, sd_vox, neff, S.(k).nvox/neff);
    end
    fprintf(['\nvox/N_eff is the spatial-correlation penalty: 1 = independent voxels,\n' ...
             'higher = streak noise correlated over that many voxels.\n']);

    % ---- FIGURES ----------------------------------------------------------
    ord = {'x1mm_clean','x1mm_3T_matched','x1mm_7T','x1mm_3T', ...
           'x2mm_clean','x2mm_3T','x2mm_7T'};
    ord = ord(ismember(ord, fieldnames(S)));
    % Display names: no underscores (they render as LaTeX subscripts otherwise)
    disp_nm = containers.Map( ...
        {'x1mm_clean','x1mm_3T_matched','x1mm_7T','x1mm_3T','x2mm_clean','x2mm_3T','x2mm_7T'}, ...
        {'1 mm clean','1 mm 3T (SNR 19)','1 mm 7T (SNR 5.8)','1 mm 3T (SNR 2.4)', ...
         '2 mm clean','2 mm 3T (SNR 19)','2 mm 7T (SNR 46)'});
    nm   = cellfun(@(k) disp_nm(k), ord, 'uni', 0);
    bias = cellfun(@(k) S.(k).bias, ord);
    sdv  = cellfun(@(k) S.(k).sd,   ord);
    rec  = cellfun(@(k) S.(k).recov,ord);
    rms  = cellfun(@(k) S.(k).rmse, ord);
    fld  = cellfun(@(k) S.(k).field, ord);
    nef  = cellfun(@(k) S.(k).neff, ord);
    nvx  = cellfun(@(k) S.(k).nvox, ord);
    is1  = contains(nm,'1 mm');
    GT1 = 90.4; GT2 = 83.9;                 % resolution-matched GT, ppb
    gt  = GT1*is1 + GT2*(~is1);

    fig = figure('Position',[80 80 1300 950],'Color','w');
    try, theme(fig,'light'); catch, end     % force light axes for print

    x = 1:numel(ord);
    ax = gobjects(1,4);

    % (a) the curve: recovery, error bars = across-seed SD expressed in %
    ax(1) = subplot(2,2,1); hold on; grid on
    e1 = errorbar(x(is1),  rec(is1),  100*sdv(is1)./gt(is1),  'o-','LineWidth',1.7, ...
                  'MarkerFaceColor','w','MarkerSize',7,'DisplayName','1 mm');
    e2 = errorbar(x(~is1), rec(~is1), 100*sdv(~is1)./gt(~is1),'s-','LineWidth',1.7, ...
                  'MarkerFaceColor','w','MarkerSize',7,'DisplayName','2 mm');
    yl = yline(96.5,'--','\lambda = 3e-5  (the retracted 96.5%)', ...
               'LabelHorizontalAlignment','left','FontSize',9);
    yl.Annotation.LegendInformation.IconDisplayStyle = 'off';   % keep out of legend
    ylabel('SN \chi recovery (%)'); title('(a) Degradation curve  (\lambda = 3e-4 frozen)');
    legend([e1 e2],'Location','east'); ylim([70 100]);

    % (b) bias vs noise - the headline: bias dominates everywhere
    ax(2) = subplot(2,2,2);
    bh = bar(x, [abs(bias)' sdv'], 'grouped'); grid on
    bh(1).FaceColor=[0.85 0.33 0.10]; bh(2).FaceColor=[0.00 0.45 0.74];
    set(gca,'YScale','log');
    ylim([0.2 60]);                          % headroom: bars were clipping at 20
    ylabel('ppb  (log scale)'); title('(b) |bias| dwarfs across-seed SD');
    legend({'|bias|','across-seed SD'},'Location','northoutside','Orientation','horizontal');

    % (c) spatial-correlation penalty vs field noise - the new result
    ax(3) = subplot(2,2,3); hold on; grid on
    pen = nvx ./ nef;
    ok = isfinite(pen);
    scatter(fld(ok & is1),  pen(ok & is1),  110,'o','filled','DisplayName','1 mm');
    scatter(fld(ok & ~is1), pen(ok & ~is1), 110,'s','filled','DisplayName','2 mm');
    for i = find(ok)
        text(fld(i)+0.7, pen(i), nm{i}, 'FontSize',8, 'Interpreter','none');
    end
    set(gca,'YScale','log');
    xlabel('field noise (ppb)'); ylabel('voxels per independent sample  (log)');
    title('(c) Correlation penalty WORSENS as noise falls');
    legend('Location','northeast'); xlim([-2 34]); ylim([2 120]);

    % (d) volume-wise RMSE - what the ROI mean hides
    ax(4) = subplot(2,2,4);
    barh(x, rms, 'FaceColor',[0.47 0.67 0.19]); grid on
    set(gca,'XScale','log','YDir','reverse');
    xlim([20 900]);                          % 37.9 and 38.2 fell off the old floor
    xlabel('whole-volume RMSE (%)  (log scale)');
    title('(d) The ROI mean hides a destroyed map');
    xl = xline(100,'--','no better than a blank map','FontSize',9);
    xl.Annotation.LegendInformation.IconDisplayStyle = 'off';

    % shared categorical labels, interpreter off so underscores stay literal
    for a = [ax(1) ax(2)]
        set(a,'XTick',x,'XTickLabel',nm,'XTickLabelRotation',28, ...
              'TickLabelInterpreter','none','FontSize',9);
    end
    set(ax(4),'YTick',x,'YTickLabel',nm,'TickLabelInterpreter','none','FontSize',9);

    exportgraphics(fig, fullfile(outdir,'fig_degradation.png'), 'Resolution',150);
    fprintf('\nwrote %s\n', fullfile(outdir,'fig_degradation.png'));

    save(fullfile(outdir,'summary_neff.mat'), 'S');
end
