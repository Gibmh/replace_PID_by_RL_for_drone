function r = sl_ref(t, scen_id)
%SL_REF Simulink wrapper (extrinsic): position setpoint of the selected scenario.
persistent SC
if isempty(SC), SC = get_scenarios(); end
r = SC(scen_id).ref(t);
end
