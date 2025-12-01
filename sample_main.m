clear all
clc
% === map===
rows      = 140;    % 地图行数
cols      = 140;    % 地图列数
routeWidth= 2;     % 每条环形路线与下一条的间隔（格子数）


% 先计算路线，routes{k} 中是第 k 条路径所有格子的 [row,col]  routes{k} 提取第 k 条路径的行列坐标
routes = computeRoutes(rows, cols, routeWidth);


k = numel(routes);%路线数
n =  450;  % 抽样次数

%%%%====sample=======%%%%%
% 如果要取出第 3 次抽样的第 l 条选中路线：sampleRoutes{3}{l}
[X, sampleIdx, sampleRoutes] = sampleRouteSamples(routes, n);


%%%%====Calculate the monitoring probability and energy=======%%%%%
u_z   = 10;             % UAV 高度（m）
theta = deg2rad(30);    % 相机 FOV 半角（rad）转换成弧度制30*(Π/180)
E1    =1;              % 假设每米能耗 0.5 单位
M_vals = zeros(n, k);
E_vals = zeros(n, k);

y=zeros(n, 1);

for i = 1:n
    Q = rows * cols;
    coveredMask = false(Q,1);

    selIdx = sampleIdx{i};          % 本次抽样选中的路线索引（例如 [1 3 5]）
    numSel = numel(selIdx);

    prevEndXY = [];                  % 记录上一段扫描结束点 (x,y)

    for t = 1:numSel
        k_idx  = selIdx(t);

        rc_curr = routes{k_idx};          % 原始 [row,col]（上->下）
        y_top    = rows - 0.5;
        y_bottom = 0.5;

        if t == 1
            % 第1段：上->下
            xy_col  = rc2xy(rc_curr, rows);
            routeXY = xy_col;                     % 直接扫描
            prevEndXY = xy_col(end,:);            % 结束在底端
        else
            if mod(t,2)==0
                % 偶数段：底端水平移到下一列底端，再 底->顶 扫描
                xy_col  = rc2xy(flipud(rc_curr), rows); % 下->上
                x_nextB = xy_col(1,1);                  % 下一列底端 x
                step_h  = [x_nextB, y_bottom];          % 底端水平移动
                routeXY = [prevEndXY; step_h; xy_col];  % 串接
                prevEndXY = xy_col(end,:);              % 结束在顶端
            else
                % 奇数段（t>=3）：顶端水平移到下一列顶端，再 上->下 扫描
                xy_col  = rc2xy(rc_curr, rows);         % 上->下
                x_nextT = xy_col(1,1);                  % 下一列顶端 x
                step_h  = [x_nextT, y_top];             % 顶端水平移动
                routeXY = [prevEndXY; step_h; xy_col];  % 串接
                prevEndXY = xy_col(end,:);              % 结束在底端
            end
        end

        % 覆盖与能量
        [M_vals(i,k_idx), coveredMask] = computeRouteCoverage2( ...
            routeXY, u_z, theta, coveredMask, rows, cols);
        E_vals(i,k_idx) = computeRouteEnergy(routeXY, E1);
    end
end
writematrix( M_vals, 'M_vals.csv');
writematrix( E_vals, 'E_vals.csv');
