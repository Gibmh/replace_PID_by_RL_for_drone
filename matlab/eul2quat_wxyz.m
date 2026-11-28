function q = eul2quat_wxyz(e)
%EUL2QUAT_WXYZ [roll pitch yaw] (ZYX) -> quaternion [w x y z].
cr = cos(e(1)/2); sr = sin(e(1)/2);
cp = cos(e(2)/2); sp = sin(e(2)/2);
cy = cos(e(3)/2); sy = sin(e(3)/2);
q = [cr*cp*cy + sr*sp*sy;
     sr*cp*cy - cr*sp*sy;
     cr*sp*cy + sr*cp*sy;
     cr*cp*sy - sr*sp*cy];
end
