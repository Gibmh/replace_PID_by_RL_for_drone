function net = rl_load_policy(root)
%RL_LOAD_POLICY Load exported PPO actor weights (models/export/policy_weights.mat).
%   Optionally also imports the ONNX file if the ONNX converter support package exists.
if nargin < 1, root = fileparts(fileparts(mfilename('fullpath'))); end
f = fullfile(root, 'models', 'export', 'policy_weights.mat');
if ~exist(f, 'file'), error('Missing %s - run python export_policy.py', f); end
d = load(f);
nl = double(d.n_hidden);
net.W = cell(1, nl); net.b = cell(1, nl);
for i = 1:nl
    net.W{i} = single(d.(sprintf('W%d', i)));
    net.b{i} = single(d.(sprintf('b%d', i)))';
end
net.Wout = single(d.Wout); net.bout = single(d.bout)';
net.u_hover = double(d.u_hover);
net.dt = double(d.dt);
cfg = jsondecode(char(d.cfg_json));
net.cfg = cfg;
net.cfg.use_integral = logical(cfg.use_integral);
net.onnx = [];
onnxf = fullfile(root, 'models', 'export', 'policy.onnx');
if exist('importNetworkFromONNX', 'file') == 2 && exist(onnxf, 'file')
    try
        net.onnx = importNetworkFromONNX(onnxf);
    catch err
        warning('ONNX import failed (%s); using native forward pass', err.message);
    end
end
end
