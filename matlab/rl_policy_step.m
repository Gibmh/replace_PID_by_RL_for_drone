function [u, S] = rl_policy_step(S, x, p_ref, net)
%RL_POLICY_STEP Trained PPO actor -> 4 motor commands (pure MATLAB forward pass).
%   net = rl_load_policy(); S = [] initially. Mirrors python/quadrl/env.py build_obs/RLAgent.
c = net.cfg;
if isempty(S) || ~isfield(S, 'last_a')
    S.last_a = zeros(4,1); S.i_err = zeros(3,1); S.prev_ref = p_ref(:);
else
    e_prev = S.prev_ref - x(1:3);
    S.i_err = min(max(S.i_err + (abs(e_prev) < 0.5) .* e_prev * net.dt, -c.int_clip), c.int_clip);
end
if any(p_ref(:) ~= S.prev_ref), S.i_err(:) = 0; end
S.prev_ref = p_ref(:);
obs = rl_build_obs(x, p_ref(:), S.last_a, S.i_err, c);
a = rl_forward(net, obs);
a = min(max(a, -1), 1);
S.last_a = a;
u = min(max(net.u_hover + c.action_scale * a, 0), 1);
end

function obs = rl_build_obs(x, ref, last_a, i_err, c)
p = x(1:3); v = x(4:6); R = quat2rotm_wxyz(x(7:10)); w = x(11:13);
e = ref - p;
n = norm(e);
e_coarse = e * min(1, c.pos_clip / max(n, 1e-9)) / c.pos_clip;
e_fine = min(max(e / c.pos_fine, -1), 1);
Rt = R'; % python reshape(-1,9) is row-major
obs = [e_coarse; e_fine; min(max(v / c.vel_scale, -3), 3); Rt(:); ...
       min(max(w / c.rate_scale, -3), 3); last_a];
if c.use_integral
    obs = [obs; i_err / c.int_clip];
end
end

function a = rl_forward(net, h)
h = single(h);
for i = 1:numel(net.W)
    h = tanh(net.W{i} * h + net.b{i});
end
a = double(net.Wout * h + net.bout);
end
