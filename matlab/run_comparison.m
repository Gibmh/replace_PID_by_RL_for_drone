function T = run_comparison(root)
%RUN_COMPARISON Simulate RL (exported PPO actor) vs cascaded PID in MATLAB on every
%scenario, save comparison figures + metrics table to results/matlab/.
%   matlab -batch "cd matlab; run_comparison"
if nargin < 1, root = fileparts(fileparts(mfilename('fullpath'))); end
addpath(fileparts(mfilename('fullpath')));
outdir = fullfile(root, 'results', 'matlab');
if ~exist(outdir, 'dir'), mkdir(outdir); end
P = quad_load_params(root);
net = rl_load_policy(root);
SC = get_scenarios();
rows = {};
logs = struct();
for i = 1:numel(SC)
    sc = SC(i);
    tic; Lp = simulate_quad('pid', sc, P);      tp = toc;
    tic; Lr = simulate_quad('rl',  sc, P, net); tr = toc;
    logs.(sc.name).pid = Lp; logs.(sc.name).rl = Lr;
    mp = quad_metrics(Lp, sc, P.dt); mr = quad_metrics(Lr, sc, P.dt);
    rows(end+1,:) = {sc.name, 'PID', mp.crashed, mp.ss_pos_err_m, mp.pos_rmse_m, mp.settle_time_s, ...
        mp.overshoot_m, mp.max_tilt_deg, mp.ss_tilt_deg, mp.ss_yaw_err_deg, mp.motor_du_mean, mp.motor_du_max, tp}; %#ok<AGROW>
    rows(end+1,:) = {sc.name, 'RL',  mr.crashed, mr.ss_pos_err_m, mr.pos_rmse_m, mr.settle_time_s, ...
        mr.overshoot_m, mr.max_tilt_deg, mr.ss_tilt_deg, mr.ss_yaw_err_deg, mr.motor_du_mean, mr.motor_du_max, tr}; %#ok<AGROW>
    plot_compare(Lp, Lr, sc, fullfile(outdir, [sc.name '.png']));
end
T = cell2table(rows, 'VariableNames', {'scenario','controller','crashed','ss_pos_err_m','pos_rmse_m', ...
    'settle_time_s','overshoot_m','max_tilt_deg','ss_tilt_deg','ss_yaw_err_deg','motor_du_mean','motor_du_max','sim_time_s'});
disp(T);
writetable(T, fullfile(outdir, 'metrics_matlab.csv'));
save(fullfile(outdir, 'logs_matlab.mat'), 'logs');

% ---- cross-check MATLAB vs Python closed loop (same policy, same plant)
pyf = fullfile(root, 'results', 'python', 'logs_python.mat');
if exist(pyf, 'file')
    py = load(pyf);
    fprintf('\nCross-check MATLAB vs Python trajectories (max |p_matlab - p_python|):\n');
    for i = 1:numel(SC)
        n = SC(i).name;
        for c = {'pid', 'rl'}
            key = sprintf('%s_%s_p', n, c{1});
            if isfield(py, key)
                d = max(abs(logs.(n).(c{1}).p - py.(key)), [], 'all');
                fprintf('  %-15s %-3s : %.2e m\n', n, upper(c{1}), d);
            end
        end
    end
end
% ---- optional: verify ONNX network (if the ONNX converter support package is installed)
if ~isempty(net.onnx)
    x0 = [0;0;0.5; zeros(3,1); 1;0;0;0; zeros(3,1); ones(4,1)];
    [u1, ~] = rl_policy_step([], x0, [0;0;1], net);
    fprintf('ONNX network imported OK (%s)\n', class(net.onnx));
end
fprintf('\nFigures + metrics saved in %s\n', outdir);
end

function plot_compare(Lp, Lr, sc, file)
f = figure('Visible', 'off', 'Position', [50 50 1500 950], 'Color', 'w');
try, theme(f, 'light'); catch, end   % R2025b defaults to the desktop theme
tl = tiledlayout(f, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, sprintf('RL (PPO, direct 4-motor) vs cascaded PID  —  %s', strrep(sc.name, '_', '\_')), 'FontWeight', 'bold');
lbl = {'x [m]', 'y [m]', 'z [m]'};
cR = [0.85 0.33 0.10]; cP = [0 0.45 0.74];
for k = 1:3
    nexttile; hold on; grid on;
    plot(Lp.t, Lp.ref(:,k), 'k--', 'LineWidth', 1);
    plot(Lp.t, Lp.p(:,k), 'Color', cP, 'LineWidth', 1.4);
    plot(Lr.t, Lr.p(:,k), 'Color', cR, 'LineWidth', 1.4);
    ylabel(lbl{k}); xlabel('t [s]');
    if k == 1, legend('reference', 'PID', 'RL', 'Location', 'best'); end
end
lbl = {'roll [deg]', 'pitch [deg]', 'yaw [deg]'};
for k = 1:3
    nexttile; hold on; grid on;
    plot(Lp.t, rad2deg(Lp.eul(:,k)), 'Color', cP, 'LineWidth', 1.2);
    plot(Lr.t, rad2deg(Lr.eul(:,k)), 'Color', cR, 'LineWidth', 1.2);
    yline(0, 'k:'); ylabel(lbl{k}); xlabel('t [s]');
end
mc = lines(4);
nexttile; hold on; grid on;
for j = 1:4, plot(Lp.t, Lp.u(:,j), 'Color', mc(j,:), 'LineWidth', 1); end
ylim([0 1]); ylabel('motor cmd u [0..1]'); xlabel('t [s]'); title('PID: 4 motors');
legend('M1','M2','M3','M4', 'Location', 'best', 'NumColumns', 2);
nexttile; hold on; grid on;
for j = 1:4, plot(Lr.t, Lr.u(:,j), 'Color', mc(j,:), 'LineWidth', 1); end
ylim([0 1]); ylabel('motor cmd u [0..1]'); xlabel('t [s]'); title('RL: 4 motors');
nexttile; hold on; grid on; view(35, 25);
plot3(Lp.p(:,1), Lp.p(:,2), Lp.p(:,3), 'Color', cP, 'LineWidth', 1.4);
plot3(Lr.p(:,1), Lr.p(:,2), Lr.p(:,3), 'Color', cR, 'LineWidth', 1.4);
plot3(Lp.ref(:,1), Lp.ref(:,2), Lp.ref(:,3), 'ko', 'MarkerFaceColor', 'k');
xlabel('x'); ylabel('y'); zlabel('z'); title('3D trajectory'); axis equal;
exportgraphics(f, file, 'Resolution', 130);
close(f);
end
