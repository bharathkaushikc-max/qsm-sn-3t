function chi = medi_qsm(local_field, D, W, mask, mask_eroded, magnitude, ...
        voxel_size, lambda, max_iter, tol, merit_flag, mu_in, n_cg_in, edge_k_in)
%
%  Optional (trailing) parameters:
%    mu_in    - ADMM penalty. Default lambda*10 (legacy). NOTE: tying mu to
%               lambda cripples the inner-CG conditioning at small lambda; pass
%               an explicit, lambda-independent mu for well-conditioned solves.
%    n_cg_in  - inner CG iterations for the chi sub-problem. Default 10.
%    edge_k_in- morphology edge-mask threshold multiplier: a voxel is an "edge"
%               (no gradient penalty) when |grad| > median + edge_k*std. Default 1.
%               Inf disables the mask (M=1 everywhere -> plain TV).
% MEDI_QSM  Morphology Enabled Dipole Inversion for QSM
%
%  Implements the MEDI algorithm (Liu et al., MRM 2012) which uses
%  anatomical edge information from the magnitude image to guide the
%  regularization of the QSM dipole inversion problem.
%
%  Minimization problem:
%
%    min_chi  || W * (D*chi - field) ||_2^2  +  lambda * || M * G * chi ||_1
%
%  where:
%    W      = data fidelity weights (SNR/noise weighting)
%    D      = dipole convolution (Fourier domain)
%    field  = local field [ppm]
%    M      = binary edge mask from magnitude gradient (=0 at edges, =1 elsewhere)
%    G      = 3D gradient operator (finite differences)
%    lambda = regularization parameter
%    ||.||_1 = L1 norm (promotes piecewise constant susceptibility)
%
%  The L1-regularized problem is solved using ADMM / Split-Bregman.
%
%  MERIT (Model Error Reduction through Iterative Tuning):
%    Iteratively down-weights voxels with large data residuals to reduce
%    the impact of model errors (e.g., near boundaries, sinuses).
%
%  References:
%    Liu et al., "Morphology enabled dipole inversion (MEDI) from a
%    single-angle acquisition", MRM 2012
%    Liu et al., NI 2013 (MERIT extension)
%
%  Input:
%    local_field  - Local tissue field [ppm] [Nx, Ny, Nz]
%    D            - Dipole kernel in k-space [Nx, Ny, Nz]
%    W            - Data fidelity weights [Nx, Ny, Nz]
%    mask         - Binary brain mask [Nx, Ny, Nz]
%    mask_eroded  - Eroded mask for regularization [Nx, Ny, Nz]
%    magnitude    - First echo magnitude [Nx, Ny, Nz]
%    voxel_size   - Voxel dimensions [mm] (1 x 3)
%    lambda       - MEDI regularization parameter (typical: 100-5000)
%    max_iter     - Maximum ADMM iterations
%    tol          - Convergence tolerance (relative change)
%    merit_flag   - Enable MERIT iterative reweighting (boolean)
%
%  Output:
%    chi - Susceptibility map [ppm] [Nx, Ny, Nz]

    [Nx, Ny, Nz] = size(local_field);
    field = double(local_field);
    W = double(W);
    mag = double(magnitude);
    D_d = double(D);
    mask = logical(mask);
    mask_eroded = logical(mask_eroded);

    fprintf('    MEDI: lambda=%.0f | MERIT=%d | max_iter=%d\n', lambda, merit_flag, max_iter);

    % =====================================================================
    %  1. COMPUTE MORPHOLOGY-BASED EDGE MASK (M)
    % =====================================================================
    % The edge mask M = 1 where magnitude gradient is SMALL (uniform tissue)
    % and M = 0 at tissue boundaries (where susceptibility jumps are expected)

    fprintf('    Computing magnitude gradient edge mask...\n');

    mag_norm = mag / max(mag(:));

    % 3D gradient of normalized magnitude
    [gx, gy, gz] = gradient_3d(mag_norm, voxel_size);
    grad_mag = sqrt(gx.^2 + gy.^2 + gz.^2);

    % Threshold at median gradient value within brain
    if nargin < 14 || isempty(edge_k_in), edge_k = 1; else, edge_k = edge_k_in; end
    grad_brain = grad_mag(mask);
    edge_thresh = median(grad_brain) + edge_k * std(grad_brain);

    % M = 1 at non-edges, 0 at edges (inverse of edge map)
    M = single(grad_mag <= edge_thresh);
    M = M .* single(mask);

    fprintf('    Edge mask: %d/%d brain voxels are non-edge (%.0f%%)\n', ...
        nnz(M & mask), nnz(mask), 100*nnz(M & mask)/max(nnz(mask),1));

    % =====================================================================
    %  2. OPERATOR DEFINITIONS
    % =====================================================================
    % Dipole forward/adjoint
    apply_D  = @(x) real(ifftn(D_d .* fftn(x)));
    apply_Dt = @(x) real(ifftn(conj(D_d) .* fftn(x)));

    % 3D gradient operator G = [Gx; Gy; Gz] (forward differences) and its
    % adjoint G'. Adjointness is verified by pipeline/tests/test_grad_adjoint.m
    % -- ADMM requires the true transpose here or the chi sub-problem is solved
    % with an inconsistent sign.
    [apply_G, apply_Gt] = grad_ops_3d();

    % Laplacian eigenvalues for CG sub-problem
    kx = single(ifftshift(-floor(Nx/2):ceil(Nx/2)-1)) / Nx;
    ky = single(ifftshift(-floor(Ny/2):ceil(Ny/2)-1)) / Ny;
    kz = single(ifftshift(-floor(Nz/2):ceil(Nz/2)-1)) / Nz;
    [KX, KY, KZ] = ndgrid(kx, ky, kz);
    lap_eig = double(6 - 2*cos(2*pi*KX) - 2*cos(2*pi*KY) - 2*cos(2*pi*KZ));

    % =====================================================================
    %  3. ADMM / SPLIT-BREGMAN ITERATION
    % =====================================================================
    % Augmented Lagrangian:
    %   L(chi, d, b) = ||W(D*chi - f)||_2^2
    %                + lambda * ||M * d||_1
    %                + mu/2 * ||d - G*chi - b||_2^2
    %
    % Updates:
    %   chi: solve (D'W^2D + mu*G'G) chi = D'W^2 f + mu*G'(d-b)
    %   d:   soft thresholding shrink(G*chi+b, lambda*M/mu)
    %   b:   b = b + G*chi - d

    if nargin < 12 || isempty(mu_in), mu = lambda * 10; else, mu = mu_in; end
    if nargin < 13 || isempty(n_cg_in), n_cg = 10; else, n_cg = n_cg_in; end

    chi = zeros(Nx, Ny, Nz);
    d   = zeros(Nx, Ny, Nz, 3);
    b   = zeros(Nx, Ny, Nz, 3);

    % W^2 for data term
    W2 = W .* W;

    % Precompute D'W^2 f
    DtW2f = apply_Dt(W2 .* field) .* double(mask);

    % MERIT weights (initialized to 1)
    merit_W = ones(Nx, Ny, Nz);
    chi_prev = zeros(Nx, Ny, Nz);

    fprintf('    ADMM iterations:\n');

    for iter = 1:max_iter
        % -----------------------------------------------------------------
        % Chi sub-problem: (D'W^2D + mu*G'G) chi = D'W^2 f + mu*G'(d-b)
        % Solved using CG (inner loop)
        % -----------------------------------------------------------------
        rhs = DtW2f .* merit_W + mu * apply_Gt(d - b);
        rhs = rhs .* double(mask);

        chi = cg_solve(chi, rhs, D_d, W2 .* merit_W, mu, lap_eig, mask, n_cg);

        % -----------------------------------------------------------------
        % d sub-problem: L1 soft thresholding
        % d = shrink(G*chi + b, lambda*M/mu)
        % -----------------------------------------------------------------
        G_chi = apply_G(chi);
        v = G_chi + b;

        threshold = lambda / mu;
        M_3d = repmat(M, [1 1 1 3]);  % Edge mask applied to gradient

        % Soft thresholding (proximal operator of L1 norm)
        d = sign(v) .* max(abs(v) - threshold * M_3d, 0);

        % -----------------------------------------------------------------
        % b update (dual variable / Bregman parameter)
        % -----------------------------------------------------------------
        b = b + G_chi - d;

        % -----------------------------------------------------------------
        % Monitor convergence
        % -----------------------------------------------------------------
        residual_data = apply_D(chi .* double(mask)) - field;
        data_cost = sum((W(:) .* residual_data(:)).^2);
        reg_cost = sum(abs(M_3d(:) .* G_chi(:)));
        total_cost = data_cost + lambda * reg_cost;

        if mod(iter, 10) == 0 || iter == 1
            fprintf('      Iter %3d: data=%.4e  reg=%.4e  total=%.4e\n', ...
                iter, data_cost, reg_cost, total_cost);
        end

        % -----------------------------------------------------------------
        % MERIT: Model Error Reduction Through Iterative Tuning
        % -----------------------------------------------------------------
        if merit_flag && iter > 5 && mod(iter, 5) == 0
            % Down-weight voxels with large residuals (model errors)
            res_std = std(residual_data(mask));
            merit_W = double(abs(residual_data) <= 2 * res_std);
            merit_W = merit_W .* double(mask);

            n_downweighted = nnz(mask) - nnz(merit_W & mask);
            if mod(iter, 10) == 0
                fprintf('      MERIT: %d voxels down-weighted\n', n_downweighted);
            end
        end

        % Convergence check
        if iter > 10
            chi_change = norm(chi(:) - chi_prev(:)) / max(norm(chi(:)), eps);
            if chi_change < tol
                fprintf('    Converged at iteration %d (change=%.6e)\n', iter, chi_change);
                break;
            end
        end
        chi_prev = chi;
    end

    if iter == max_iter
        fprintf('    Reached max iterations (%d)\n', max_iter);
    end

    chi = single(chi) .* single(mask);

end


% =========================================================================
%  CG SOLVER FOR CHI SUB-PROBLEM
% =========================================================================
function x = cg_solve(x0, rhs, D, W2, mu, lap_eig, mask, n_cg)
% Solve (D'W2D + mu*G'G) x = rhs using CG (limited iterations)

    apply_system = @(x) cg_lhs(x, D, W2, mu, lap_eig, mask);

    x = x0;
    r = rhs - apply_system(x);
    p = r;
    rsold = sum(r(:).^2);

    for k = 1:n_cg
        Ap = apply_system(p);
        alpha = rsold / max(sum(p(:) .* Ap(:)), eps);
        x = x + alpha * p;
        r = r - alpha * Ap;
        rsnew = sum(r(:).^2);
        if sqrt(rsnew) < 1e-10, break; end
        p = r + (rsnew / max(rsold, eps)) * p;
        rsold = rsnew;
    end
end


function y = cg_lhs(x, D, W2, mu, lap_eig, mask)
% Apply (D'W2D + mu*G'G) to x
    Dx = real(ifftn(double(D) .* fftn(x .* double(mask))));
    DtW2Dx = real(ifftn(conj(double(D)) .* fftn(W2 .* Dx)));

    % G'G = negative Laplacian (in Fourier domain: lap_eig)
    GtGx = real(ifftn(double(lap_eig) .* fftn(x)));

    y = (DtW2Dx + mu * GtGx) .* double(mask);
end


% =========================================================================
%  3D GRADIENT (CENTRAL DIFFERENCES)
% =========================================================================
function [gx, gy, gz] = gradient_3d(f, voxel_size)
% Compute 3D gradient with central differences and voxel scaling
    gx = (circshift(f, [-1 0 0]) - circshift(f, [1 0 0])) / (2 * voxel_size(1));
    gy = (circshift(f, [0 -1 0]) - circshift(f, [0 1 0])) / (2 * voxel_size(2));
    gz = (circshift(f, [0 0 -1]) - circshift(f, [0 0 1])) / (2 * voxel_size(3));
end
