function run_simulink(scen_name)
%RUN_SIMULINK Build (if needed) and simulate quad_rl_vs_pid.slx, plot RL vs PID,
%and check it reproduces the MATLAB-script simulation.
if nargin < 1, scen_name = 'waypoints'; end
here = fileparts(mfilename('fullpath'));
mroot = fileparts(here); root = fileparts(mroot);
addpath(here, mroot);
mdl = 'quad_rl_vs_pid';
if ~exist(fullfile(here, [mdl '.slx']), 'file'), build_simulink_model(); end
load_system(fullfile(here, [mdl '.slx']));
clear sl_rl_ctrl sl_pid_ctrl sl_plant sl_ref   % reset persistent controller state
P = quad_load_params(root); SC = get_scenarios();
id = find(strcmp({SC.name}, scen_name)); sc = SC(id);
assignin('base', 'scen_id', id);   % read by the model InitFcn (sl_init)
x0 = [sc.p0; zeros(3,1); eul2quat_wxyz(sc.eul0); sc.w0; ones(4,1)*P.mass*P.g/4];
if sc.p0(3) <= 0, x0(14:17) = 0; end
in = Simulink.SimulationInput(mdl);
in = in.setVariable('scen_id', id).setVariable('x0', x0).setVariable('Tsim', sc.T - P.dt);
for b = find_system(mdl, 'BlockType', 'Scope')'   % scripted run: no scope windows
    c = get_param(b{1}, 'ScopeConfiguration'); c.OpenAtSimulationStart = false;
end
in = in.setModelParameter('EnablePacing', 'off');   % batch run: as fast as possible
tic; out = sim(in); fprintf('Simulink sim (%s, %.0f s) took %.1f s\n', scen_name, sc.T, toc);

mk = @(X, U) struct('t', out.t_log(:), 'p', X(:,1:3), 'ref', squeeze(out.ref_log)', ...
    'eul', cell2mat(arrayfun(@(k) rotm2eul_zyx(quat2rotm_wxyz(X(k,7:10)'))', (1:size(X,1))', 'uni', 0)), ...
    'u', U, 'crashed', false);
Xr = squeeze(out.rl_x); Xp = squeeze(out.pid_x); Ur = squeeze(out.rl_u); Up = squeeze(out.pid_u);
if size(Xr,1) == 17, Xr = Xr'; Xp = Xp'; Ur = Ur'; Up = Up'; end
ref = squeeze(out.ref_log); if size(ref,1) == 3, ref = ref'; end
Lr = mk(Xr, Ur); Lr.ref = ref; Lp = mk(Xp, Up); Lp.ref = ref;

% compare with the plain MATLAB-script loop
Ls = simulate_quad('rl', sc, P, rl_load_policy(root));
n = min(size(Ls.p,1), size(Lr.p,1));
fprintf('max |p_simulink - p_script| (RL) = %.2e m\n', max(abs(Ls.p(1:n,:) - Lr.p(1:n,:)), [], 'all'));
mr = quad_metrics(Lr, sc, P.dt); mp = quad_metrics(Lp, sc, P.dt);
fprintf('Simulink  RL : ss_err=%.4f m  rmse=%.3f m  max_tilt=%.1f deg  du=%.5f\n', mr.ss_pos_err_m, mr.pos_rmse_m, mr.max_tilt_deg, mr.motor_du_mean);
fprintf('Simulink  PID: ss_err=%.4f m  rmse=%.3f m  max_tilt=%.1f deg  du=%.5f\n', mp.ss_pos_err_m, mp.pos_rmse_m, mp.max_tilt_deg, mp.motor_du_mean);

outdir = fullfile(root, 'results', 'simulink'); if ~exist(outdir, 'dir'), mkdir(outdir); end
f = figure('Visible', 'off', 'Position', [50 50 1400 800], 'Color', 'w');
try, theme(f, 'light'); catch, end
tl = tiledlayout(f, 3, 3, 'TileSpacing', 'compact');
title(tl, ['Simulink quad\_rl\_vs\_pid.slx — ' strrep(scen_name, '_', '\_')], 'FontWeight', 'bold');
lb = {'x [m]','y [m]','z [m]','roll [deg]','pitch [deg]','yaw [deg]'};
for k = 1:3
    nexttile; plot(Lp.t, ref(:,k), 'k--', Lp.t, Lp.p(:,k), Lr.t, Lr.p(:,k), 'LineWidth', 1.3); grid on; ylabel(lb{k});
    if k == 1, legend('ref','PID','RL'); end
end
for k = 1:3
    nexttile; plot(Lp.t, rad2deg(Lp.eul(:,k)), Lr.t, rad2deg(Lr.eul(:,k)), 'LineWidth', 1.2); grid on; ylabel(lb{k+3});
end
nexttile; plot(Lp.t, Up); ylim([0 1]); grid on; title('PID motors');
nexttile; plot(Lr.t, Ur); ylim([0 1]); grid on; title('RL motors'); legend('M1','M2','M3','M4');
nexttile; plot3(Lp.p(:,1), Lp.p(:,2), Lp.p(:,3), Lr.p(:,1), Lr.p(:,2), Lr.p(:,3), 'LineWidth', 1.3); grid on; view(35,25); title('3D');
exportgraphics(f, fullfile(outdir, [scen_name '_simulink.png']), 'Resolution', 120); close(f);
fprintf('Saved %s\n', fullfile(outdir, [scen_name '_simulink.png']));
close_system(mdl, 0);
end
