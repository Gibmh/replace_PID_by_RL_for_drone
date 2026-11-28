function m = quad_metrics(log, sc, dt)
%QUAD_METRICS Same definitions as python/quadrl/scenarios.py:metrics (single vehicle).
t = log.t; err = vecnorm(log.p - log.ref, 2, 2);
ss = []; settle = []; os = [];
for s = 1:size(sc.segments, 1)
    a = sc.segments(s,1); b = sc.segments(s,2);
    idx = t >= a - 1e-9 & t < b - 1e-9;
    tail = t >= b - 1 - 1e-9 & t < b - 1e-9;
    ss(end+1) = mean(err(tail)); %#ok<AGROW>
    es = err(idx);
    lastAbove = find(es > 0.10, 1, 'last');
    if isempty(lastAbove), settle(end+1) = 0; else, settle(end+1) = lastAbove * dt; end %#ok<AGROW>
    pi_ = log.p(idx,:); r0 = log.ref(find(idx,1),:); p0 = pi_(1,:);
    d0 = norm(r0 - p0);
    if d0 > 0.2
        proj = (pi_ - r0) * ((r0 - p0)' / d0);
        os(end+1) = max(max(proj), 0); %#ok<AGROW>
    else
        os(end+1) = 0; %#ok<AGROW>
    end
end
tilt = rad2deg(sqrt(log.eul(:,1).^2 + log.eul(:,2).^2));
du = abs(diff(log.u));
tailT = t >= t(end) + dt - 1 - 1e-9;
m = struct('crashed', log.crashed, 'ss_pos_err_m', mean(ss), 'pos_rmse_m', sqrt(mean(err.^2)), ...
    'settle_time_s', mean(settle), 'overshoot_m', mean(os), 'max_tilt_deg', max(tilt), ...
    'ss_tilt_deg', mean(tilt(tailT)), ...
    'ss_yaw_err_deg', mean(abs(rad2deg(mod(log.eul(tailT,3) + pi, 2*pi) - pi))), 'motor_du_mean', mean(du(:)), 'motor_du_max', max(du(:)));
end
