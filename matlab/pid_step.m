function [u, S] = pid_step(S, x, p_ref, P)
%PID_STEP Cascaded PID baseline: position -> attitude -> rate -> mixer -> 4 motors.
%   S: controller state struct (init with S = struct() or []), mirrors python/quadrl/pid.py.
g = P.pid; dt = P.dt;
if isempty(S) || ~isfield(S, 'i_pos')
    S.i_pos = zeros(3,1); S.i_rate = zeros(3,1); S.prev_re = zeros(3,1);
end
p = x(1:3); v = x(4:6); R = quat2rotm_wxyz(x(7:10)); w = x(11:13);
yaw_ref = 0;
% ---- position loop
e = p_ref(:) - p;
izone = 0.5; if isfield(g, 'int_zone_pos'), izone = g.int_zone_pos; end
S.i_pos = min(max(S.i_pos + (abs(e) < izone) .* e * dt, -g.int_limit_pos), g.int_limit_pos);
a_des = g.pos_kp(:) .* e + g.pos_ki(:) .* S.i_pos - g.pos_kd(:) .* v;
a_des(3) = min(max(a_des(3), -0.8*P.g), g.max_acc_z);
amax = P.g * tand(g.max_tilt_deg);
nxy = norm(a_des(1:2));
a_des(1:2) = a_des(1:2) * min(1, amax / max(nxy, 1e-9));
% ---- thrust vector -> attitude setpoint
f = a_des + [0; 0; P.g];
ax =  cos(yaw_ref)*f(1) + sin(yaw_ref)*f(2);
ay = -sin(yaw_ref)*f(1) + cos(yaw_ref)*f(2);
pitch_d = atan2(ax, f(3));
roll_d  = atan2(-ay, sqrt(ax^2 + f(3)^2));
F = min(max(P.mass * dot(f, R(:,3)), 0), 4*P.T_max);
% ---- attitude loop
eul = rotm2eul_zyx(R);
att_err = [roll_d - eul(1); pitch_d - eul(2); wrapToPi_local(yaw_ref - eul(3))];
rate_d = min(max(g.att_kp(:) .* att_err, -g.max_rate(:)), g.max_rate(:));
% ---- rate loop
re = rate_d - w;
S.i_rate = min(max(S.i_rate + re*dt, -g.int_limit_rate), g.int_limit_rate);
dre = (re - S.prev_re) / dt; S.prev_re = re;
alpha = g.rate_kp(:) .* re + g.rate_ki(:) .* S.i_rate + g.rate_kd(:) .* dre;
tau = alpha .* P.J + cross(w, w .* P.J);
% ---- mixer
T = P.mixer \ [F; tau];
u = min(max(T / P.T_max, 0), 1);
end

function a = wrapToPi_local(a)
a = mod(a + pi, 2*pi) - pi;
end
