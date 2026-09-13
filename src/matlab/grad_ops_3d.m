function [apply_G, apply_Gt] = grad_ops_3d()
% GRAD_OPS_3D  Forward-difference 3D gradient operator and its adjoint.
%
%  [apply_G, apply_Gt] = grad_ops_3d()
%
%  apply_G(x)  : [Nx Ny Nz]   -> [Nx Ny Nz 3]   forward differences
%  apply_Gt(d) : [Nx Ny Nz 3] -> [Nx Ny Nz]     transpose of apply_G
%
%  Periodic (circular) boundary conditions, consistent with the FFT-based
%  operators used elsewhere in the QSM solver.
%
%  apply_Gt MUST satisfy the adjoint identity <G*x, d> == <x, G'*d>.
%  See pipeline/tests/test_grad_adjoint.m.

    % Forward differences:  (G*x)[i] = x[i+1] - x[i]
    apply_Gx = @(x) circshift(x, [-1, 0, 0]) - x;
    apply_Gy = @(x) circshift(x, [0, -1, 0]) - x;
    apply_Gz = @(x) circshift(x, [0, 0, -1]) - x;

    % Adjoint:  (G'*d)[i] = d[i-1] - d[i]
    % Derived by shifting the summation index in <G*x, d> = <x, G'*d>.
    apply_Gxt = @(d) circshift(d, [1, 0, 0]) - d;
    apply_Gyt = @(d) circshift(d, [0, 1, 0]) - d;
    apply_Gzt = @(d) circshift(d, [0, 0, 1]) - d;

    apply_G  = @(x) cat(4, apply_Gx(x), apply_Gy(x), apply_Gz(x));
    apply_Gt = @(d) apply_Gxt(d(:,:,:,1)) + apply_Gyt(d(:,:,:,2)) + apply_Gzt(d(:,:,:,3));

end
