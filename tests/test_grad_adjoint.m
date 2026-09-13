function test_grad_adjoint()
% TEST_GRAD_ADJOINT  Dot-product (adjoint) test for the 3D gradient operators.
%
%  The ADMM solver in medi_qsm.m requires apply_Gt to be the true adjoint
%  (matrix transpose) of apply_G. The defining identity is
%
%      <G*x, d>  ==  <x, G'*d>     for all x, d
%
%  If this fails the chi sub-problem is solved with an inconsistent sign and
%  ADMM no longer converges to the intended L1 minimiser.
%
%  Uses a non-cubic, non-power-of-2 volume so that an axis mix-up cannot
%  accidentally pass.
%
%  Run:  matlab -batch "addpath('pipeline/utils','pipeline/tests'); test_grad_adjoint"

    rng(42);

    sz = [8 9 10];

    [apply_G, apply_Gt] = grad_ops_3d();

    x = randn(sz);
    d = randn([sz 3]);

    Gx  = apply_G(x);     % [Nx Ny Nz 3]
    Gtd = apply_Gt(d);    % [Nx Ny Nz]

    lhs = sum(Gx(:) .* d(:));      % <G*x, d>
    rhs = sum(x(:)  .* Gtd(:));    % <x, G'*d>

    tol = 1e-10 * max(abs(lhs), 1);

    fprintf('  <G*x, d>  = %+.12g\n', lhs);
    fprintf('  <x, G''*d> = %+.12g\n', rhs);
    fprintf('  difference = %+.12g   (tolerance %.3g)\n', lhs - rhs, tol);
    if abs(lhs) > 0
        fprintf('  ratio <x,G''d>/<G*x,d> = %+.6f  (must be +1.000000)\n', rhs / lhs);
    end

    assert(abs(lhs - rhs) <= tol, ...
        ['ADJOINT TEST FAILED: <G*x,d> = %.12g but <x,G''*d> = %.12g.\n' ...
         '         apply_Gt is not the transpose of apply_G.'], lhs, rhs);

    fprintf('PASS: gradient adjoint identity holds.\n');

end
