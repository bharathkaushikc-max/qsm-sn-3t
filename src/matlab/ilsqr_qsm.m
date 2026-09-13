function chi = ilsqr_qsm(local_field, D, W, mask, voxel_size, lambda, max_iter, tol)
% ILSQR_QSM  Iterative LSQR QSM with Tikhonov regularization
%
%  Solves the regularized dipole inversion problem:
%
%    min_chi  || W * (D*chi - field) ||_2^2  +  lambda * || G*chi ||_2^2
%
%  where:
%    W      = data weighting matrix (SNR-based)
%    D      = dipole convolution operator (Fourier domain)
%    field  = local field map [ppm]
%    G      = 3D gradient operator (first-order Tikhonov)
%    lambda = regularization parameter
%
%  Uses the Conjugate Gradient (CG) method on the normal equations:
%    (D'W'WD + lambda*G'G) chi = D'W'W*field
%
%  Reference:
%    Li et al., "Quantitative susceptibility mapping of human brain
%    reflects spatial variation in tissue composition", NeuroImage 2011
%
%  Input:
%    local_field - Local tissue field [ppm] [Nx, Ny, Nz]
%    D           - Dipole kernel in k-space [Nx, Ny, Nz]
%    W           - Data weights [Nx, Ny, Nz]
%    mask        - Binary brain mask [Nx, Ny, Nz]
%    voxel_size  - Voxel dimensions [mm] (1 x 3)
%    lambda      - Regularization parameter
%    max_iter    - Maximum CG iterations
%    tol         - Relative convergence tolerance
%
%  Output:
%    chi - Susceptibility map [ppm] [Nx, Ny, Nz]

    [Nx, Ny, Nz] = size(local_field);
    field = double(local_field);
    W = double(W);

    fprintf('    iLSQR: CG solver, lambda=%.4f\n', lambda);

    % =====================================================================
    %  OPERATOR DEFINITIONS
    % =====================================================================
    % Forward model:  A*chi = W * ifftn(D .* fftn(chi))
    % Normal eq:      (A'A + lambda*G'G) chi = A' * W * field

    % Dipole forward operator: field = ifftn(D .* fftn(chi))
    apply_dipole = @(x) real(ifftn(double(D) .* fftn(x)));

    % Weighted forward: W * D * chi
    apply_A = @(x) W .* apply_dipole(x .* double(mask));

    % Adjoint: D' * W' * x = ifftn(conj(D) .* fftn(W .* x))
    apply_At = @(x) real(ifftn(conj(double(D)) .* fftn(W .* x))) .* double(mask);

    % Gradient operator G and its adjoint (Laplacian = -G'G)
    % G'G = -nabla^2 (negative Laplacian)
    % In Fourier domain: eigenvalues of -nabla^2 =
    %   6 - 2*cos(2*pi*kx/Nx) - 2*cos(2*pi*ky/Ny) - 2*cos(2*pi*kz/Nz)
    kx = single(ifftshift(-floor(Nx/2):ceil(Nx/2)-1)) / Nx;
    ky = single(ifftshift(-floor(Ny/2):ceil(Ny/2)-1)) / Ny;
    kz = single(ifftshift(-floor(Nz/2):ceil(Nz/2)-1)) / Nz;
    [KX, KY, KZ] = ndgrid(kx, ky, kz);

    lap_eigenvalues = 6 - 2*cos(2*pi*KX) - 2*cos(2*pi*KY) - 2*cos(2*pi*KZ);

    apply_GtG = @(x) real(ifftn(double(lap_eigenvalues) .* fftn(x)));

    % Normal equations operator: (A'A + lambda*G'G)
    apply_normal = @(x) apply_At(apply_A(x)) + lambda * apply_GtG(x) .* double(mask);

    % Right-hand side: A' * W * field
    rhs = apply_At(W .* field);

    % =====================================================================
    %  CONJUGATE GRADIENT SOLVER
    % =====================================================================
    chi = zeros(Nx, Ny, Nz);
    r = rhs;  % Initial residual (chi_0 = 0)
    p = r;
    rsold = sum(r(:).^2);

    fprintf('    CG iteration: ');
    for iter = 1:max_iter
        Ap = apply_normal(p);
        alpha = rsold / max(sum(p(:) .* Ap(:)), eps);

        chi = chi + alpha * p;
        r = r - alpha * Ap;

        rsnew = sum(r(:).^2);
        rel_residual = sqrt(rsnew / max(rsold, eps));

        if mod(iter, 20) == 0 || iter == 1
            fprintf('\n      Iter %3d: residual = %.6e', iter, sqrt(rsnew));
        end

        if rel_residual < tol && iter > 5
            fprintf('\n    Converged at iteration %d (residual = %.6e)\n', iter, sqrt(rsnew));
            break;
        end

        beta = rsnew / max(rsold, eps);
        p = r + beta * p;
        rsold = rsnew;
    end

    if iter == max_iter
        fprintf('\n    Reached max iterations (%d)\n', max_iter);
    end

    chi = single(chi) .* single(mask);

end
