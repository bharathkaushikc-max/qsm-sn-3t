function phase_unwrapped = laplacian_unwrap_3d(phase_wrapped, mask)
% LAPLACIAN_UNWRAP_3D  3D Laplacian phase unwrapping (Schofield & Zhu, 2003)
%
%  Performs 3D phase unwrapping using the Laplacian-based method which is
%  robust to noise and does not require path-following, making it
%  particularly suitable for large 3D volumes from multi-echo MRI.
%
%  Theory:
%    The Laplacian of the true (unwrapped) phase can be computed directly
%    from the wrapped phase using the identity:
%
%      nabla^2(phi_true) = cos(phi) * nabla^2(sin(phi))
%                        - sin(phi) * nabla^2(cos(phi))
%
%    This eliminates the 2*pi*n wrapping term because the Laplacian of a
%    step function is a delta function (localized at wrap boundaries).
%
%    The unwrapped phase is then recovered by solving the Poisson equation:
%      nabla^2(phi_unwrapped) = rhs
%
%    in the Fourier domain using the eigenvalues of the discrete Laplacian.
%
%  Reference:
%    Schofield & Zhu, "Fast phase unwrapping algorithm for
%    interferometric applications", Opt Lett 2003
%
%  Input:
%    phase_wrapped - Wrapped phase [Nx, Ny, Nz] (radians, range [-pi, pi])
%    mask          - Binary mask [Nx, Ny, Nz]
%
%  Output:
%    phase_unwrapped - Unwrapped phase [Nx, Ny, Nz] (radians)

    [Nx, Ny, Nz] = size(phase_wrapped);
    phi = double(phase_wrapped);

    % =====================================================================
    %  COMPUTE LAPLACIAN OF TRUE PHASE FROM WRAPPED PHASE
    % =====================================================================
    % Using the identity:
    %   nabla^2(phi) = cos(phi)*nabla^2(sin(phi)) - sin(phi)*nabla^2(cos(phi))

    cos_phi = cos(phi);
    sin_phi = sin(phi);

    % Discrete Laplacian using central differences (6-connected)
    lap_cos = discrete_laplacian_3d(cos_phi);
    lap_sin = discrete_laplacian_3d(sin_phi);

    % Laplacian of the true unwrapped phase
    lap_true = cos_phi .* lap_sin - sin_phi .* lap_cos;

    clear cos_phi sin_phi lap_cos lap_sin;

    % =====================================================================
    %  SOLVE POISSON EQUATION IN FOURIER DOMAIN
    % =====================================================================
    % nabla^2(phi_unwrapped) = lap_true
    %
    % In Fourier domain: eigenvalues of discrete Laplacian with periodic BC:
    %   lambda(kx,ky,kz) = 2*cos(2*pi*kx/Nx) + 2*cos(2*pi*ky/Ny)
    %                    + 2*cos(2*pi*kz/Nz) - 6
    %
    % Solution: F{phi} = F{lap_true} / lambda

    % Compute eigenvalues of the discrete Laplacian operator
    kx = (0:Nx-1)' / Nx;
    ky = (0:Ny-1)' / Ny;
    kz = (0:Nz-1)' / Nz;

    [KX, KY, KZ] = ndgrid(kx, ky, kz);

    lambda = 2*cos(2*pi*KX) + 2*cos(2*pi*KY) + 2*cos(2*pi*KZ) - 6;

    % Avoid division by zero at DC (k=0)
    lambda(1,1,1) = 1;  % Will be zeroed out after division

    % FFT solve
    F_lap = fftn(lap_true);
    F_phi = F_lap ./ lambda;

    % Set DC component (global phase offset) from original wrapped phase
    F_phi(1,1,1) = 0;

    phase_unwrapped = real(ifftn(F_phi));

    % Apply mask
    phase_unwrapped = single(phase_unwrapped .* double(mask));

end


function lap = discrete_laplacian_3d(f)
% Compute the 3D discrete Laplacian using 6-connected central differences
%   lap(i,j,k) = f(i+1,j,k) + f(i-1,j,k) + f(i,j+1,k)
%              + f(i,j-1,k) + f(i,j,k+1) + f(i,j,k-1) - 6*f(i,j,k)
%
% Uses periodic boundary conditions (consistent with FFT-based solver)

    lap = -6 * f ...
        + circshift(f, [1, 0, 0])  + circshift(f, [-1, 0, 0]) ...
        + circshift(f, [0, 1, 0])  + circshift(f, [0, -1, 0]) ...
        + circshift(f, [0, 0, 1])  + circshift(f, [0, 0, -1]);
end
