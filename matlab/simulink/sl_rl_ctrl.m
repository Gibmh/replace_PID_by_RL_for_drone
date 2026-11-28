function u = sl_rl_ctrl(x, ref, t)
%SL_RL_CTRL Simulink wrapper (extrinsic) around the exported PPO actor.
persistent net S
if isempty(net), net = rl_load_policy(); end
if t <= 0, S = []; end
[u, S] = rl_policy_step(S, x, ref, net);
end
