function sl_init()
%SL_INIT Model InitFcn of quad_rl_vs_pid.slx: lets you just press Run.
%   Reads scen_id from the base workspace (number 1..5 or scenario name; default 2 = waypoints),
%   writes x0 / Tsim there, and resets the persistent state of the controller/plant wrappers.
here = fileparts(mfilename('fullpath')); mroot = fileparts(here); root = fileparts(mroot);
addpath(here, mroot);
P = quad_load_params(root); SC = get_scenarios();
id = 2;
if evalin('base', 'exist(''scen_id'', ''var'')'), id = evalin('base', 'scen_id'); end
if ischar(id) || isstring(id), id = find(strcmp({SC.name}, char(id))); end
if isempty(id) || id < 1 || id > numel(SC)
    error('scen_id must be 1..%d or one of: %s', numel(SC), strjoin({SC.name}, ', '));
end
sc = SC(id);
x0 = [sc.p0; zeros(3,1); eul2quat_wxyz(sc.eul0); sc.w0; ones(4,1) * P.mass * P.g / 4];
if sc.p0(3) <= 0, x0(14:17) = 0; end
assignin('base', 'scen_id', id);
assignin('base', 'x0', x0);
assignin('base', 'Tsim', sc.T - P.dt);
evalin('base', 'clear sl_rl_ctrl sl_pid_ctrl sl_plant sl_ref');
fprintf('quad_rl_vs_pid: scenario %d = %s (%.0f s)\n', id, sc.name, sc.T);
end
