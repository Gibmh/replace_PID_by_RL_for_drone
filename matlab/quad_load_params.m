function P = quad_load_params(root)
%QUAD_LOAD_PARAMS Read config/quad_params.json (+ pid_gains.json) into a struct.
%   Identical parameter source as the Python training code.
if nargin < 1, root = fileparts(fileparts(mfilename('fullpath'))); end
c = jsondecode(fileread(fullfile(root, 'config', 'quad_params.json')));
P.mass  = c.mass;
P.g     = c.gravity;
P.L     = c.arm_length;
P.J     = c.inertia(:);
P.kf    = c.thrust_coeff_kf;
P.c_tau = c.torque_to_thrust_ratio;
P.T_max = c.max_thrust_per_motor;
P.tau_m = c.motor_time_constant;
P.drag  = c.linear_drag(:);
d = c.arm_length / sqrt(2);
P.mpos  = c.motor_positions_xy * d;      % 4x2
P.spin  = c.motor_spin_dir(:);
P.dt    = c.control_dt;
P.dt_phys = c.physics_dt;
P.u_hover = P.mass * P.g / (4 * P.T_max);
% [F; tau_x; tau_y; tau_z] = mixer * T
P.mixer = [ones(1,4); P.mpos(:,2)'; -P.mpos(:,1)'; P.c_tau * P.spin'];
gf = fullfile(root, 'config', 'pid_gains.json');
if exist(gf, 'file')
    P.pid = jsondecode(fileread(gf));
else
    error('config/pid_gains.json not found - run python tune_pid.py first');
end
end
