function e = rotm2eul_zyx(R)
%ROTM2EUL_ZYX Rotation matrix -> [roll; pitch; yaw] (ZYX convention), same as Python.
e = [atan2(R(3,2), R(3,3)); -asin(max(-1, min(1, R(3,1)))); atan2(R(2,1), R(1,1))];
end
