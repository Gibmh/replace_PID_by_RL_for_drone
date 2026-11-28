function mdl = build_simulink_model()
%BUILD_SIMULINK_MODEL Programmatically create quad_rl_vs_pid.slx:
%   Reference -> [RL controller | PID controller] -> 4 motor cmds -> 6-DOF plant -> Unit Delay (state)
%   Both closed loops run side-by-side in one model at 100 Hz (fixed-step discrete).
here = fileparts(mfilename('fullpath'));
mdl = 'quad_rl_vs_pid';
if bdIsLoaded(mdl), close_system(mdl, 0); end
f = fullfile(here, [mdl '.slx']);
if exist(f, 'file'), delete(f); end
new_system(mdl); load_system(mdl);
set_param(mdl, 'Solver', 'FixedStepDiscrete', 'FixedStep', '0.01', 'StopTime', 'Tsim', ...
    'SaveOutput', 'off', 'SaveTime', 'off', 'ReturnWorkspaceOutputs', 'on');

add_block('simulink/Sources/Clock', [mdl '/Clock'], 'Position', [30 40 60 70]);
add_block('simulink/Sources/Constant', [mdl '/scen_id'], 'Value', 'scen_id', 'Position', [30 110 80 140]);
addFcn(mdl, 'Reference', [150 50 260 130], ...
    sprintf(['function r = fcn(t, scen_id)\ncoder.extrinsic(''sl_ref'');\nr = zeros(3,1);\n' ...
             'r = sl_ref(t, scen_id);\n']));
add_line(mdl, 'Clock/1', 'Reference/1'); add_line(mdl, 'scen_id/1', 'Reference/2');

ctl = {'RL', 'sl_rl_ctrl', 150; 'PID', 'sl_pid_ctrl', 400};
for i = 1:2
    name = ctl{i,1}; fn = ctl{i,2}; y = ctl{i,3};
    addFcn(mdl, [name ' Controller'], [360 y 480 y+80], ...
        sprintf(['function u = fcn(x, ref, t)\ncoder.extrinsic(''%s'');\nu = zeros(4,1);\n' ...
                 'u = %s(x, ref, t);\n'], fn, fn));
    addFcn(mdl, [name ' Quadcopter 6DOF'], [580 y 700 y+80], ...
        sprintf(['function xn = fcn(x, u, t, scen_id)\ncoder.extrinsic(''sl_plant'');\nxn = zeros(17,1);\n' ...
                 'xn = sl_plant(x, u, t, scen_id);\n']));
    add_block('simulink/Discrete/Unit Delay', [mdl '/' name ' state'], 'InitialCondition', 'x0', ...
        'SampleTime', '0.01', 'Position', [780 y+20 830 y+60]);
    add_block('simulink/Sinks/To Workspace', [mdl '/' name '_x'], 'VariableName', [lower(name) '_x'], ...
        'SaveFormat', 'Array', 'Position', [880 y+20 950 y+50]);
    add_block('simulink/Sinks/To Workspace', [mdl '/' name '_u'], 'VariableName', [lower(name) '_u'], ...
        'SaveFormat', 'Array', 'Position', [580 y+100 650 y+130]);
    c = [name ' Controller']; p = [name ' Quadcopter 6DOF']; d = [name ' state'];
    add_line(mdl, [d '/1'], [c '/1'], 'autorouting', 'smart');
    add_line(mdl, 'Reference/1', [c '/2'], 'autorouting', 'smart');
    add_line(mdl, 'Clock/1', [c '/3'], 'autorouting', 'smart');
    add_line(mdl, [d '/1'], [p '/1'], 'autorouting', 'smart');
    add_line(mdl, [c '/1'], [p '/2'], 'autorouting', 'smart');
    add_line(mdl, 'Clock/1', [p '/3'], 'autorouting', 'smart');
    add_line(mdl, 'scen_id/1', [p '/4'], 'autorouting', 'smart');
    add_line(mdl, [p '/1'], [d '/1'], 'autorouting', 'smart');
    add_line(mdl, [d '/1'], [name '_x/1'], 'autorouting', 'smart');
    add_line(mdl, [c '/1'], [name '_u/1'], 'autorouting', 'smart');
end
add_block('simulink/Sinks/To Workspace', [mdl '/ref_log'], 'VariableName', 'ref_log', ...
    'SaveFormat', 'Array', 'Position', [360 40 430 70]);
add_line(mdl, 'Reference/1', 'ref_log/1', 'autorouting', 'smart');
add_block('simulink/Sinks/To Workspace', [mdl '/t_log'], 'VariableName', 't_log', ...
    'SaveFormat', 'Array', 'Position', [150 0 220 25]);
add_line(mdl, 'Clock/1', 't_log/1', 'autorouting', 'smart');

% ---- live viewing: RL vs PID overlaid on Scopes (position, attitude, motors)
addFcn(mdl, 'Signals', [1000 230 1120 400], strjoin({ ...
    'function [px, py, pz, roll, pitch, yaw] = fcn(xr, xp, ref)'
    '% rows: position = [ref; RL; PID] (m), attitude = [RL; PID] (deg)'
    'er = q2e(xr(7:10)); ep = q2e(xp(7:10));'
    'px = [ref(1); xr(1); xp(1)]; py = [ref(2); xr(2); xp(2)]; pz = [ref(3); xr(3); xp(3)];'
    'roll = [er(1); ep(1)]; pitch = [er(2); ep(2)]; yaw = [er(3); ep(3)];'
    'end'
    'function e = q2e(q)'
    'w = q(1); x = q(2); y = q(3); z = q(4);'
    ['e = [atan2(2*(y*z+w*x), 1-2*(x*x+y*y)); -asin(max(-1, min(1, 2*(x*z-w*y)))); ' ...
     'atan2(2*(x*y+w*z), 1-2*(y*y+z*z))] * (180/pi);']
    'end'}, newline));
add_line(mdl, 'RL state/1', 'Signals/1', 'autorouting', 'smart');
add_line(mdl, 'PID state/1', 'Signals/2', 'autorouting', 'smart');
add_line(mdl, 'Reference/1', 'Signals/3', 'autorouting', 'smart');
addScope(mdl, 'Position (ref, RL, PID)', [1200 220 1240 300], {'x [m]', 'y [m]', 'z [m]'}, ...
    {'ref', 'RL', 'PID'}, []);
addScope(mdl, 'Attitude (RL, PID)', [1200 330 1240 410], {'roll [deg]', 'pitch [deg]', 'yaw [deg]'}, ...
    {'RL', 'PID'}, []);
for k = 1:3
    add_line(mdl, sprintf('Signals/%d', k), sprintf('Position (ref, RL, PID)/%d', k), 'autorouting', 'smart');
    add_line(mdl, sprintf('Signals/%d', k+3), sprintf('Attitude (RL, PID)/%d', k), 'autorouting', 'smart');
end
addScope(mdl, 'Motors (RL | PID)', [1200 460 1240 520], {'RL: u1..u4', 'PID: u1..u4'}, ...
    {'M1', 'M2', 'M3', 'M4'}, [0 1]);
add_line(mdl, 'RL Controller/1', 'Motors (RL | PID)/1', 'autorouting', 'smart');
add_line(mdl, 'PID Controller/1', 'Motors (RL | PID)/2', 'autorouting', 'smart');

% ---- press-Run-and-watch: InitFcn sets scen_id/x0/Tsim, real-time pacing
set_param(mdl, 'InitFcn', ['addpath(fileparts(get_param(bdroot, ''FileName''))); sl_init;']);
set_param(mdl, 'EnablePacing', 'on', 'PacingRate', 1);
note = ['HOW TO RUN: set scen_id in the MATLAB workspace (1 takeoff_hover, 2 waypoints, ' ...
        '3 tilt_recovery, 4 wind_gust, 5 model_mismatch; default 2), press Run. ' ...
        'Scopes open automatically (real-time pacing). 3D animation afterwards: animate_quad(out)'];
a = Simulink.Annotation([mdl '/' note]); a.Position = [30 560 900 590]; a.FontSize = 12;
save_system(mdl, f);
fprintf('Saved %s\n', f);
end

function addFcn(mdl, name, pos, code)
blk = [mdl '/' name];
add_block('simulink/User-Defined Functions/MATLAB Function', blk, 'Position', pos);
rt = sfroot;
ch = rt.find('-isa', 'Stateflow.EMChart', 'Path', blk);
ch.Script = code;
end

function addScope(mdl, name, pos, titles, chans, ylims)
blk = [mdl '/' name];
add_block('simulink/Sinks/Scope', blk, 'Position', pos);
n = numel(titles);
c = get_param(blk, 'ScopeConfiguration');
c.NumInputPorts = num2str(n);
c.LayoutDimensions = [n 1];
c.OpenAtSimulationStart = true;
c.ShowLegend = true;
c.ShowGrid = true;
c.DataLogging = false; c.TimeSpanOverrunAction = 'Scroll';
c.MaximizeAxes = 'Off';
for k = 1:n
    c.ActiveDisplay = k;
    c.Title = titles{k};
    if ~isempty(ylims), c.YLimits = ylims; end
end
c.ActiveDisplay = 1;
names = repmat(chans, 1, n);
try, set_param(blk, 'ChannelNames', names); catch, end %#ok<NOCOM>
end
