function log = simulate_quad(ctrl, sc, P, net)
%SIMULATE_QUAD Closed-loop simulation of one scenario. ctrl = 'pid' | 'rl'.
if nargin < 4, net = []; end
N = round(sc.T / P.dt);
x = [sc.p0; zeros(3,1); eul2quat_wxyz(sc.eul0); sc.w0; ones(4,1) * P.mass*P.g/4];
if sc.p0(3) <= 0, x(14:17) = 0; end
log.t = (0:N-1)' * P.dt;
[log.p, log.v, log.eul, log.w, log.ref] = deal(zeros(N,3));
log.u = zeros(N,4);
log.crashed = false;
S = [];
Pplant = P; Pplant.mass = P.mass * sc.mass_scale;   % controllers keep the nominal model
for k = 1:N
    t = (k-1) * P.dt;
    ref = sc.ref(t);
    switch ctrl
        case 'pid', [u, S] = pid_step(S, x, ref, P);
        case 'rl',  [u, S] = rl_policy_step(S, x, ref, net);
    end
    R = quat2rotm_wxyz(x(7:10));
    log.p(k,:) = x(1:3); log.v(k,:) = x(4:6); log.eul(k,:) = rotm2eul_zyx(R);
    log.w(k,:) = x(11:13); log.u(k,:) = u; log.ref(k,:) = ref;
    x = quad_step(x, u, Pplant, sc.force(t));
    e = rotm2eul_zyx(quat2rotm_wxyz(x(7:10)));
    if any(abs(e(1:2)) > deg2rad(80)) || norm(x(1:3) - ref) > 5 || any(~isfinite(x))
        log.crashed = true;
    end
end
end
