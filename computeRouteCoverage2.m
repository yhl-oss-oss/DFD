function [M, coveredMask] = computeRouteCoverage(...
        routeXY, u_z, theta, coveredMask, rows, cols)
    % routeXY: N×2 路线点坐标
    % coveredMask: Q×1 逻辑向量，之前已覆盖的栅格点

    R = u_z * tan(theta);
    x_centers = 0.5:1:cols-0.5;
    y_centers = 0.5:1:rows-0.5;
    [Xg,Yg]   = meshgrid(x_centers, y_centers);
    Xg = Xg(:);  Yg = Yg(:);
    Q  = numel(Xg);

    % 计算当前路线的覆盖 mask
    Dmin = inf(Q,1);
    for k = 1:size(routeXY,1)
        dx   = Xg - routeXY(k,1);
        dy   = Yg - routeXY(k,2);
        Dmin = min(Dmin, sqrt(dx.^2 + dy.^2));
    end
    currMask = (Dmin <= R);

    % 只有未被覆盖的点算作“新增”
    newMaskPoints = currMask & ~coveredMask;
    M = sum(newMaskPoints) / Q;

    % 更新 coveredMask，累积覆盖
    coveredMask = coveredMask | currMask;
end