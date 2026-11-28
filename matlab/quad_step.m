function x = quad_step(x, u, P, ext_force)
%QUAD_STEP Advance the 6-DOF quadcopter one control period (RK4, ZOH input).
%   x = [p(3); v(3); q(4) (w,x,y,z body->world); w(3) body rates; T(4) motor thrusts]
%   u = 4 motor commands in [0,1]. Mirrors python/quadrl/dynamics.py exactly.
if nargin < 4, ext_force = zeros(3,1); end
u = min(max(u(:), 0), 1);
Tc = u * P.T_max;
h = P.dt_phys;
for k = 1:round(P.dt / P.dt_phys)
    k1 = deriv(x, Tc, P, ext_force);
    k2 = deriv(x + 0.5*h*k1, Tc, P, ext_force);
    k3 = deriv(x + 0.5*h*k2, Tc, P, ext_force);
    k4 = deriv(x + h*k3, Tc, P, ext_force);
    x = x + h/6 * (k1 + 2*k2 + 2*k3 + k4);
    x(7:10) = x(7:10) / norm(x(7:10));
    % rigid floor at z = 0
    if x(3) < 0
        x(3) = 0;
        if x(6) < 0, x(6) = 0; end
        if sum(x(14:17)) < P.mass * P.g
            x(4:6) = 0; x(11:13) = 0;
        end
    end
end
end

function dx = deriv(x, Tc, P, ext_force)
v = x(4:6); q = x(7:10); w = x(11:13); T = x(14:17);
R = quat2rotm_wxyz(q);
acc = R(:,3) * sum(T) / P.mass - [0; 0; P.g] + (-P.drag .* v + ext_force) / P.mass;
wrench = P.mixer * T;
tau = wrench(2:4);
wdot = (tau - cross(w, P.J .* w)) ./ P.J;
qw = q(1); qx = q(2); qy = q(3); qz = q(4);
qdot = 0.5 * [-qx*w(1) - qy*w(2) - qz*w(3);
               qw*w(1) + qy*w(3) - qz*w(2);
               qw*w(2) - qx*w(3) + qz*w(1);
               qw*w(3) + qx*w(2) - qy*w(1)];
Tdot = (Tc - T) / P.tau_m;
dx = [v; acc; qdot; wdot; Tdot];
end
