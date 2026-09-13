function [local_field, new_mask] = vsharp_filter(total_field, mask, voxel_size, ...
        max_radius, min_radius, radius_step)
% VSHARP_FILTER  Variable-radius SHARP background field removal
%
%  Implements the Variable Sophisticated Harmonic Artifact Reduction for
%  Phase data (V-SHARP) algorithm (Li et al., NMR Biomed 2011) to remove
%  background magnetic field contributions from the total field map.
%
%  Theory:
%    Background fields are harmonic inside the brain (Laplacian = 0).
%    For harmonic functions, the Spherical Mean Value (SMV) property holds:
%      f_bg(r) = (1/|S|) * integral_S f_bg(r') dS'
%
%    Applying SMV to the total field:
%      SMV{f_total} = SMV{f_local} + f_bg
%      => f_total - SMV{f_total} = f_local - SMV{f_local}
%      => (I - SMV){f_total} = (I - SMV){f_local}
%
%    The local field is recovered by deconvolution, made robust via
%    the variable-radius strategy which iterates from large to small
%    radii to progressively fill boundary voxels.
%
%  SMV kernel in Fourier domain for sphere of radius R:
%    H(k) = 3[sin(kR) - kR*cos(kR)] / (kR)^3
%
%  Input:
%    total_field  - Total unwrapped field [ppm] [Nx, Ny, Nz]
%    mask         - Binary brain mask [Nx, Ny, Nz]
%    voxel_size   - Voxel dimensions [mm] (1 x 3)
%    max_radius   - Maximum SMV sphere radius [mm]
%    min_radius   - Minimum SMV sphere radius [mm]
%    radius_step  - Radius step size [mm]
%
%  Output:
%    local_field  - Local tissue field [ppm] [Nx, Ny, Nz]
%    new_mask     - Updated mask after V-SHARP boundary erosion [Nx, Ny, Nz]

    [Nx, Ny, Nz] = size(total_field);

    fprintf('    V-SHARP: radii = %d to %d mm (step=%d)\n', max_radius, min_radius, radius_step);

    local_field = zeros(Nx, Ny, Nz, 'single');
    new_mask    = false(Nx, Ny, Nz);

    % Radii from largest to smallest
    radii = max_radius:-radius_step:min_radius;
    if radii(end) ~= min_radius
        radii = [radii, min_radius];
    end

    % Precompute k-space grid (used for all radii)
    kx = single(ifftshift(-floor(Nx/2):ceil(Nx/2)-1)) / Nx;
    ky = single(ifftshift(-floor(Ny/2):ceil(Ny/2)-1)) / Ny;
    kz = single(ifftshift(-floor(Nz/2):ceil(Nz/2)-1)) / Nz;
    [KX, KY, KZ] = ndgrid(kx, ky, kz);

    % kR depends on voxel-scaled k and radius R
    % Physical k: KX_phys = KX / voxel_size(1), etc.
    % But for SMV kernel we need: |k| * R in consistent units
    % Since kx is in cycles/voxel, convert to cycles/mm:
    KX_mm = KX / voxel_size(1);
    KY_mm = KY / voxel_size(2);
    KZ_mm = KZ / voxel_size(3);
    K_abs = sqrt(KX_mm.^2 + KY_mm.^2 + KZ_mm.^2);  % cycles/mm

    % ------------------------------------------------------------------
    %  CORRECTED V-SHARP (2 Jul 2026) — standard two-part algorithm:
    %    Part 1: build the (I - H) filtered field with VARIABLE radius
    %            (small radius near boundary -> less erosion). This is the
    %            deconvolution NUMERATOR, NOT normalised by mask coverage.
    %    Part 2: a SINGLE truncated k-space deconvolution by (1 - H) using
    %            the LARGEST radius kernel, restoring the low-frequency
    %            content the previous version dropped (Schweser 2011; Wu 2012).
    %
    %  The previous version divided (I-H)f by the mask-SMV coverage and
    %  never deconvolved by (1 - H) -> output was a high-pass-filtered field
    %  (compressed chi dynamic range). This is the fix for that audit finding.
    %  UNVERIFIED: requires a MATLAB rerun of pipeline_01 to confirm the chi
    %  range expands before relying on it.
    % ------------------------------------------------------------------
    total_field_d = double(total_field);
    mask_d = double(mask);

    TRUNC_THR = 0.05;   % TSVD threshold on |1 - H| (k-space deconvolution)

    assigned = false(Nx, Ny, Nz);
    delta    = zeros(Nx, Ny, Nz);   % variable-radius (I - H) f numerator
    H_max    = [];                  % largest-radius kernel (radii sorted big->small)

    for r_idx = 1:numel(radii)
        R = radii(r_idx);  % mm

        % SMV kernel in Fourier domain
        % H(k) = 3[sin(2*pi*|k|*R) - 2*pi*|k|*R*cos(2*pi*|k|*R)] / (2*pi*|k|*R)^3
        kR = 2 * pi * K_abs * R;  % dimensionless
        H = ones(Nx, Ny, Nz);     % H(0) = 1
        nonzero = kR > eps;
        H(nonzero) = 3 * (sin(kR(nonzero)) - kR(nonzero) .* cos(kR(nonzero))) ./ (kR(nonzero).^3);

        if r_idx == 1
            H_max = H;  % first radius is the largest -> use for final deconvolution
        end

        % (I - H) f  numerator for this radius (NOT normalised)
        f_smv = real(ifftn(fftn(total_field_d .* mask_d) .* H));
        d_R   = total_field_d .* mask_d - f_smv;

        % SMV-valid interior for this radius
        mask_smv = real(ifftn(fftn(mask_d) .* H));
        mask_r   = mask_smv > 0.999;

        % Fill only the shell newly valid at this (smaller) radius
        new_voxels = mask_r & ~assigned;
        if any(new_voxels(:))
            delta(new_voxels) = d_R(new_voxels);
            assigned = assigned | new_voxels;
        end

        fprintf('      R=%2d mm: %6d new voxels (total assigned: %d)\n', ...
            R, nnz(new_voxels), nnz(assigned));
    end

    % The V-SHARP valid mask is the union of all assigned voxels
    new_mask = assigned & mask;

    % Part 2: single truncated deconvolution by (1 - H_max)
    one_minus_H = 1 - H_max;
    recip = zeros(Nx, Ny, Nz);
    keep  = abs(one_minus_H) >= TRUNC_THR;   % truncate ill-conditioned low-k (and DC)
    recip(keep) = 1 ./ one_minus_H(keep);

    local_d = real(ifftn(fftn(delta .* double(new_mask)) .* recip));
    local_field = single(local_d .* double(new_mask));

    fprintf('    V-SHARP: %d/%d brain voxels retained (%.0f%%)\n', ...
        nnz(new_mask), nnz(mask), 100*nnz(new_mask)/max(nnz(mask),1));

end
