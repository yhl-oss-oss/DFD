% （示例）如何快速统计某条路线在所有样本里的平均重叠占比：
% meanOverlapPerRoute = mean(Overlap_vals, 1);  % 1 x k 向量

%% computeRouteCoverage（可另存为 computeRouteCoverage.m）
function [M, coveredMask, overlapRatio, overlapIdxs] = computeRouteCoverage( ...
        routeXY, u_z, theta, coveredMask, rows, cols)
    % routeXY: N×2 路线点坐标（x,y）
    % coveredMask: Q×1 逻辑向量，表示调用前已被覆盖的栅格点
    % 返回：
    %   M             - 本路线“新增”覆盖比例 = 新增格子数 / Q
    %   coveredMask   - 更新后的累计 coveredMask（包含当前路线）
    %   overlapRatio  - 本路线与之前覆盖的重叠格子占比 = overlapCount / Q
    %   overlapIdxs   - 本路线重叠格子的线性索引（空时返回 []）

    % 覆盖半径
    R = u_z * tan(theta);

    % 生成栅格中心（与原函数完全一致）
    x_centers = 0.5:1:cols-0.5;
    y_centers = 0.5:1:rows-0.5;
    [Xg, Yg]   = meshgrid(x_centers, y_centers);
    Xg = Xg(:);  Yg = Yg(:);
    Q  = numel(Xg);

    % 计算当前路线到每个栅格中心的最短距离（Dmin）
    Dmin = inf(Q,1);
    for kk = 1:size(routeXY,1)
        dx   = Xg - routeXY(kk,1);
        dy   = Yg - routeXY(kk,2);
        Dmin = min(Dmin, sqrt(dx.^2 + dy.^2));
    end
    currMask = (Dmin <= R);  % 当前路线覆盖到的格子（逻辑向量）

    % 新增与重叠
    newMaskPoints = currMask & ~coveredMask;   % 本路线新增覆盖点
    overlapMask    = currMask & coveredMask;   % 本路线与之前覆盖的重合点

    % 输出计算
    M = sum(newMaskPoints) / Q;
    overlapRatio = sum(overlapMask) / Q;

    if any(overlapMask)
        overlapIdxs = find(overlapMask);   % 返回线性索引（便于后续定位/绘图）
    else
        overlapIdxs = [];                  % 无重叠则返回空数组
    end

    % 更新累计 coveredMask（对调用者生效）
    coveredMask = coveredMask | currMask;
end