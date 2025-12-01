function E= buildRouteXY_backforth_from_order(orderIdx, rows, routeWidth, E1)
% 仅根据“路线顺序索引”构造 back-forth 路径并计算能量
%
% 输入:
%   orderIdx   — 1×m 行向量，表示要执行的路线序列（如 [1 3 5]）
%                注意：这里的 1、2、3… 对应 computeRoutes 产生的第 k 条路线，
%                其实际列号为 col = (k-1)*routeWidth + 1
%   rows       — 地图行数
%   routeWidth — 路线间的列间隔（与 computeRoutes 保持一致）
%   E1         — 每单位距离能耗
%
% 输出:
%   routeXY    — 串联后的整条路径点序列 (x,y)
%   E          — 总能耗（调用 computeRouteEnergy）

    if isempty(orderIdx)
        routeXY = zeros(0,2); E = 0; return;
    end
    orderIdx = orderIdx(:)';  % 行向量

    % 小工具：给定“第k条路线”的索引，生成该列自上而下的 [row,col]
    make_rc_by_k = @(k) [ (1:rows)',  repmat((k-1)*routeWidth + 1, rows, 1) ];
    % 行列 -> 几何坐标
    rc2xy = @(rc) [ rc(:,2)-0.5,  rows - rc(:,1) + 0.5 ];

    y_top    = rows - 0.5;
    y_bottom = 0.5;

    routeXY = [];
    for t = 1:numel(orderIdx)
        k = orderIdx(t);

        % 该列的 [row,col] 与 (x,y)
        rc_col = make_rc_by_k(k);
        % 奇数段(1,3,5,...)：顶->底；偶数段：底->顶
        if mod(t,2)==1
            xy_col = rc2xy(rc_col);         % 上->下
        else
            xy_col = flipud(rc2xy(rc_col)); % 下->上
        end

        if t == 1
            % 第一段直接扫描
            routeXY = [routeXY; xy_col];
            prevEnd = xy_col(end,:);        % 记录段末端
        else
            % 段间水平转场：在当前端(水平)到下一列同一端，然后纵向扫描
            x_next = xy_col(1,1);                  % 下一段起点的 x（顶或底端的一致）
            if mod(t,2)==0
                % 本段将从“底端”起跑（因为偶数段是 底->顶）
                step_h = [x_next, y_bottom];
            else
                % 本段将从“顶端”起跑（奇数段 顶->底）
                step_h = [x_next, y_top];
            end
            routeXY = [routeXY; prevEnd; step_h; xy_col];
            prevEnd = xy_col(end,:);
        end
    end

    % 用你现成的能量函数
    E = computeRouteEnergy(routeXY, E1);
end
