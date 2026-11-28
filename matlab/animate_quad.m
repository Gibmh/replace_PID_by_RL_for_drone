function animate_quad(src, varargin)
%ANIMATE_QUAD 3D animation of the PID drone and the RL drone flying side by side.
%   animate_quad('waypoints')           simulate the scenario (MATLAB script) and animate it
%   animate_quad(out)                   animate a Simulink run (out = output of quad_rl_vs_pid.slx)
%   Options (name/value):
%     'Speed', 1        playback speed (0.5 = slow motion)
%     'Save',  ''       'file.mp4' or 'file.gif' -> also write a video (relative paths go to results/animation)
%     'Scale', 2        drone drawing scale (1 = true size, arm 0.225 m)
%     'Name',  ''       title for a Simulink run (default: the scenario selected by scen_id)
%   Scenarios: takeoff_hover, waypoints, tilt_recovery, wind_gust, model_mismatch
here = fileparts(mfilename('fullpath')); root = fileparts(here);
addpath(here, fullfile(here, 'simulink'));
ip = inputParser;
ip.addParameter('Speed', 1); ip.addParameter('Save', ''); ip.addParameter('Scale', 2);
ip.addParameter('Name', ''); ip.addParameter('Fps', 30);
ip.parse(varargin{:}); o = ip.Results;
if nargin < 1, src = 'waypoints'; end
P = quad_load_params(root); SC = get_scenarios();

if ischar(src) || isstring(src)
    name = char(src); id = find(strcmp({SC.name}, name));
    if isempty(id), error('Unknown scenario "%s". Options: %s', name, strjoin({SC.name}, ', ')); end
    Lp = simulate_quad('pid', SC(id), P);
    Lr = simulate_quad('rl', SC(id), P, rl_load_policy(root));
    srcLbl = 'MATLAB';
elseif isa(src, 'Simulink.SimulationOutput')
    name = o.Name;
    if isempty(name)
        try, name = SC(evalin('base', 'scen_id')).name; catch, name = 'simulink'; end
    end
    [Lp, Lr] = from_simulink(src); srcLbl = 'Simulink';
else
    error('src must be a scenario name or a Simulink.SimulationOutput');
end
L = {Lp, Lr}; ttl = {'PID (cascaded)', 'RL (PPO, direct 4-motor)'};
col = {[0 0.45 0.74], [0.85 0.33 0.10]};
t = Lp.t; N = numel(t);

% ---------------- figure
saving = ~isempty(o.Save);
vis = 'on'; if saving && ~usejava('desktop'), vis = 'off'; end
f = figure('Name', ['RL vs PID - ' name], 'Color', 'w', 'Position', [60 60 1400 820], 'Visible', vis);
try, theme(f, 'light'); catch, end
tl = tiledlayout(f, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
allp = [Lp.p; Lr.p; Lp.ref];
lo = min(allp, [], 1) - 0.6; hi = max(allp, [], 1) + 0.6;
lo(3) = 0; hi(3) = max(hi(3), 1.6);
th = linspace(0, 2*pi, 25); rr = 0.065; m = P.mpos;
for i = 1:2
    ax = nexttile(tl, i, [2 1]); hold(ax, 'on'); grid(ax, 'on'); axis(ax, 'equal');
    xlim(ax, [lo(1) hi(1)]); ylim(ax, [lo(2) hi(2)]); zlim(ax, [lo(3) hi(3)]);
    view(ax, 35, 22); xlabel(ax, 'x [m]'); ylabel(ax, 'y [m]'); zlabel(ax, 'z [m]');
    patch(ax, [lo(1) hi(1) hi(1) lo(1)], [lo(2) lo(2) hi(2) hi(2)], [0 0 0 0], [0.92 0.92 0.92], ...
        'EdgeColor', 'none', 'FaceAlpha', 0.6);
    wp = unique(L{i}.ref, 'rows', 'stable');
    plot3(ax, wp(:,1), wp(:,2), wp(:,3), 'ko', 'MarkerSize', 7);
    G(i).ref = plot3(ax, nan, nan, nan, 'kp', 'MarkerSize', 16, 'MarkerFaceColor', [1 0.85 0]);
    G(i).trail = plot3(ax, nan, nan, nan, '-', 'Color', col{i}, 'LineWidth', 1.4);
    G(i).shadow = plot3(ax, nan, nan, nan, '.', 'Color', [0.5 0.5 0.5], 'MarkerSize', 18);
    G(i).tf = hgtransform('Parent', ax);
    % body-frame geometry: diagonal arms, 4 rotor disks, heading arrow (+x body = forward)
    plot3([m(1,1) m(2,1)], [m(1,2) m(2,2)], [0 0], '-', 'Color', col{i}, 'LineWidth', 3, 'Parent', G(i).tf);
    plot3([m(3,1) m(4,1)], [m(3,2) m(4,2)], [0 0], '-', 'Color', col{i}, 'LineWidth', 3, 'Parent', G(i).tf);
    plot3([0 0.14], [0 0], [0.01 0.01], 'r-', 'LineWidth', 3, 'Parent', G(i).tf);
    for j = 1:4
        G(i).rot(j) = patch(m(j,1) + rr*cos(th), m(j,2) + rr*sin(th), 0.012 + 0*th, 'w', ...
            'EdgeColor', 'k', 'Parent', G(i).tf);
        text(m(j,1)*1.45, m(j,2)*1.45, 0.03, sprintf('M%d', j), 'FontSize', 7, ...
            'HorizontalAlignment', 'center', 'Parent', G(i).tf);
    end
    G(i).ax = ax; G(i).title = title(ax, ttl{i}, 'Color', col{i});
end
for i = 1:2
    ax = nexttile(tl, 4 + i);
    G(i).bar = bar(ax, 1:4, zeros(1,4), 'FaceColor', 'flat');
    ylim(ax, [0 1]); grid(ax, 'on'); yline(ax, P.u_hover, 'k--', 'hover');
    xticks(ax, 1:4); xticklabels(ax, {'M1 FR', 'M2 RL', 'M3 FL', 'M4 RR'});
    ylabel(ax, 'motor cmd u'); title(ax, [ttl{i}(1:find([ttl{i} ' '] == ' ', 1) - 1) ' motors']);
end
hT = title(tl, '', 'FontWeight', 'bold');
ucol = @(u) (1 - u(:)) * [0.75 0.88 1] + u(:) * [0.95 0.15 0.05];   % rotor colour = command

% ---------------- playback / recording
skip = max(1, round(o.Speed / (o.Fps * P.dt)));
ks = [1:skip:N, N]; ks = unique(ks);
vw = []; gifFile = '';
if saving
    file = o.Save;
    if isempty(fileparts(file)), d = fullfile(root, 'results', 'animation'); if ~exist(d, 'dir'), mkdir(d); end; file = fullfile(d, file); end
    if endsWith(lower(file), '.gif'), gifFile = file; if exist(gifFile, 'file'), delete(gifFile); end
    else, vw = VideoWriter(file, 'MPEG-4'); vw.FrameRate = o.Speed / (skip * P.dt); open(vw); end
end
t0 = tic;
for k = ks
    if ~isvalid(f), return; end
    for i = 1:2
        Li = L{i}; p = Li.p(k,:); u = Li.u(k,:);
        R = eul2R(Li.eul(k,:));
        G(i).tf.Matrix = [R * o.Scale, p(:); 0 0 0 1];
        c = ucol(min(max(u, 0), 1));
        for j = 1:4, G(i).rot(j).FaceColor = c(j,:); end
        set(G(i).trail, 'XData', Li.p(1:k,1), 'YData', Li.p(1:k,2), 'ZData', Li.p(1:k,3));
        set(G(i).shadow, 'XData', p(1), 'YData', p(2), 'ZData', 0);
        set(G(i).ref, 'XData', Li.ref(k,1), 'YData', Li.ref(k,2), 'ZData', Li.ref(k,3));
        G(i).bar.YData = u; G(i).bar.CData = c;
        G(i).title.String = sprintf('%s    |e| = %.3f m   tilt = %.1f°', ttl{i}, ...
            norm(p - Li.ref(k,:)), rad2deg(norm(Li.eul(k,1:2))));
    end
    hT.String = sprintf('%s  (%s)     t = %5.2f s', strrep(name, '_', '\_'), srcLbl, t(k));
    if saving
        drawnow;
        fr = getframe(f);
        if isempty(gifFile)
            writeVideo(vw, fr);
        else
            [A, map] = rgb2ind(frame2im(fr), 128);
            if k == ks(1), imwrite(A, map, gifFile, 'gif', 'LoopCount', Inf, 'DelayTime', skip * P.dt / o.Speed);
            else, imwrite(A, map, gifFile, 'gif', 'WriteMode', 'append', 'DelayTime', skip * P.dt / o.Speed); end
        end
    else
        wait = t(k) / o.Speed - toc(t0);
        if wait > 0, pause(wait); else, drawnow limitrate; end
    end
end
if ~isempty(vw), close(vw); end
if saving, fprintf('Saved animation %s\n', file); end
end

function R = eul2R(e)
cr = cos(e(1)); sr = sin(e(1)); cp = cos(e(2)); sp = sin(e(2)); cy = cos(e(3)); sy = sin(e(3));
R = [cy -sy 0; sy cy 0; 0 0 1] * [cp 0 sp; 0 1 0; -sp 0 cp] * [1 0 0; 0 cr -sr; 0 sr cr];
end

function [Lp, Lr] = from_simulink(out)
t = out.t_log(:); n = numel(t);
fix = @(A) orient(squeeze(A), n);
ref = fix(out.ref_log);
mk = @(X, U) struct('t', t, 'p', X(:,1:3), 'ref', ref, 'u', U, ...
    'eul', cell2mat(arrayfun(@(k) rotm2eul_zyx(quat2rotm_wxyz(X(k,7:10)'))', (1:n)', 'uni', 0)));
Lp = mk(fix(out.pid_x), fix(out.pid_u));
Lr = mk(fix(out.rl_x), fix(out.rl_u));
end

function A = orient(A, n)
if size(A, 1) ~= n, A = A.'; end
end
