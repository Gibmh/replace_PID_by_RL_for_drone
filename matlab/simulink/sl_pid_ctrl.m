function u = sl_pid_ctrl(x, ref, t)
%SL_PID_CTRL Simulink wrapper (extrinsic) around the cascaded PID baseline.
persistent P S
if isempty(P), P = quad_load_params(); end
if t <= 0, S = []; end
[u, S] = pid_step(S, x, ref, P);
end
