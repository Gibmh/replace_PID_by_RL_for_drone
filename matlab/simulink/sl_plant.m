function xn = sl_plant(x, u, t, scen_id)
%SL_PLANT Simulink wrapper (extrinsic): one 10 ms step of the 6-DOF quadcopter.
persistent P SC
if isempty(P), P = quad_load_params(); SC = get_scenarios(); end
Pp = P; Pp.mass = P.mass * SC(scen_id).mass_scale;
xn = quad_step(x, u, Pp, SC(scen_id).force(t));
end
