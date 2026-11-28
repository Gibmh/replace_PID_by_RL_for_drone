function S = get_scenarios()
%GET_SCENARIOS Test scenarios (identical to python/quadrl/scenarios.py).
mission = [0 0 0 1.0; 5 1 1 1.5; 10 -1 0.5 1.0; 15 0 0 1.2];
S(1).name = 'takeoff_hover'; S(1).T = 10; S(1).p0 = [0;0;0]; S(1).eul0 = [0;0;0]; S(1).w0 = [0;0;0];
S(1).ref = @(t) [0;0;1]; S(1).force = @(t) zeros(3,1); S(1).segments = [0 10];

S(2).name = 'waypoints'; S(2).T = 20; S(2).p0 = [0;0;0]; S(2).eul0 = [0;0;0]; S(2).w0 = [0;0;0];
S(2).ref = @(t) mission(find(mission(:,1) <= t + 1e-12, 1, 'last'), 2:4)';
S(2).force = @(t) zeros(3,1); S(2).segments = [0 5; 5 10; 10 15; 15 20];

S(3).name = 'tilt_recovery'; S(3).T = 8; S(3).p0 = [0.5;-0.5;1.5];
S(3).eul0 = deg2rad([30;-25;20]); S(3).w0 = [2;-1.5;1];
S(3).ref = @(t) [0;0;1.5]; S(3).force = @(t) zeros(3,1); S(3).segments = [0 8];

S(4).name = 'wind_gust'; S(4).T = 10; S(4).p0 = [0;0;1]; S(4).eul0 = [0;0;0]; S(4).w0 = [0;0;0];
S(4).ref = @(t) [0;0;1]; S(4).force = @(t) [1.0;-0.6;0] * (t >= 2 && t < 5); S(4).segments = [0 10];

% model mismatch: real drone 10% heavier than the nominal model + steady side wind
S(5).name = 'model_mismatch'; S(5).T = 10; S(5).p0 = [0;0;1]; S(5).eul0 = [0;0;0]; S(5).w0 = [0;0;0];
S(5).ref = @(t) [0;0;1]; S(5).force = @(t) [0.4;0.3;0]; S(5).segments = [0 10];
[S.mass_scale] = deal(1.0);
S(5).mass_scale = 1.10;
end
