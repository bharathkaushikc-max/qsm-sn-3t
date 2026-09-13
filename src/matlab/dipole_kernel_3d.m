function D = dipole_kernel_3d(Nx, Ny, Nz, voxel_size, B0_dir)
% DIPOLE_KERNEL_3D  Compute 3D magnetic dipole kernel in k-space for QSM
%
%  The dipole kernel describes the relationship between a point source
%  of magnetic susceptibility and the induced field perturbation:
%
%    delta_B(r) / B0 = D(r) * chi(r)   (convolution)
%
%  In the Fourier domain, for B0 along direction (bx, by, bz):
%
%    D(k) = 1/3 - (bx*kx + by*ky + bz*kz)^2 / (kx^2 + ky^2 + kz^2)
%
%  For the standard case B0 || z-axis:
%    D(k) = 1/3 - kz^2 / (kx^2 + ky^2 + kz^2)
%
%  The dipole kernel has a zero cone at the "magic angle" (54.7 degrees
%  from B0), which is the fundamental source of the ill-conditioned
%  inverse problem in QSM and the origin of streaking artifacts.
%
%  Input:
%    Nx, Ny, Nz - Matrix dimensions
%    voxel_size - Voxel dimensions [mm] (1 x 3)
%    B0_dir     - B0 field direction unit vector [3 x 1]
%               Default: [0; 0; 1] (head-first supine)
%
%  Output:
%    D - 3D dipole kernel in k-space [Nx, Ny, Nz]

    if nargin < 5 || isempty(B0_dir)
        B0_dir = [0; 0; 1];
    end

    % Normalize B0 direction
    B0_dir = B0_dir(:) / norm(B0_dir);

    % k-space coordinates (cycles/voxel, properly centered)
    kx = single(ifftshift(-floor(Nx/2):ceil(Nx/2)-1)) / Nx;
    ky = single(ifftshift(-floor(Ny/2):ceil(Ny/2)-1)) / Ny;
    kz = single(ifftshift(-floor(Nz/2):ceil(Nz/2)-1)) / Nz;

    % Scale by voxel size to get physical k-space coordinates
    % (so the dipole kernel accounts for anisotropic voxels)
    kx = kx / voxel_size(1);
    ky = ky / voxel_size(2);
    kz = kz / voxel_size(3);

    [KX, KY, KZ] = ndgrid(kx, ky, kz);

    % k-space magnitude squared
    K2 = KX.^2 + KY.^2 + KZ.^2;

    % Dot product of k-vector with B0 direction
    k_dot_B0 = KX * B0_dir(1) + KY * B0_dir(2) + KZ * B0_dir(3);

    % Dipole kernel: D(k) = 1/3 - (k . B0)^2 / |k|^2
    D = single(1/3 - k_dot_B0.^2 ./ K2);

    % Handle DC component (k = 0): set to 0
    D(K2 == 0) = 0;

end
