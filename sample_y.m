%% 主脚本
clear all
clc

% === map===
rows      = 160;    % 地图行数
cols      = 160;    % 地图列数
routeWidth= 2;      % 每条环形路线与下一条的间隔（格子数）

% 先计算路线，routes{k} 中是第 k 条路径所有格子的 [row,col]
routes = computeRoutes(rows, cols, routeWidth);

k = numel(routes);  % 路线数
n = 450;            % 抽样次数

%%%%====sample=======%%%%%
[X, sampleIdx, sampleRoutes] = sampleRouteSamples(routes, n);

%%%%====Calculate the monitoring probability and energy=======%%%%%
u_z   = 10;                 % UAV 高度（m）
theta = deg2rad(30);        % 相机 FOV 半角（rad）
E1    = 1;                  % 假设每米能耗单位

M_vals = zeros(n, k);         % 新增覆盖比例（与你原来定义保持一致）
E_vals = zeros(n, k);         % 能量
Overlap_vals = zeros(n, k);   % 重叠占比（占 Q 的比例）
overlapIdxs = cell(n, k);     % 重叠格子的线性索引（可选，方便后续定位/绘图）

y = zeros(n,1);

for i = 1:n
    Q = rows * cols;             % 总格子数
    coveredMask = false(Q,1);    % 本次抽样的累计覆盖（从0开始）
    selIdx = sampleIdx{i};       % 本次抽样选中的路线索引（例如 [1 3 5]）
    numSel = numel(selIdx);

    prevEndXY = [];              % 记录上一段扫描结束点 (x,y)

    for t = 1:numSel
        k_idx = selIdx(t);

        rc_curr = routes{k_idx};   % 原始 [row,col]（上->下）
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
                x_nextB = xy_col(1,1);
                step_h  = [x_nextB, y_bottom];
                routeXY = [prevEndXY; step_h; xy_col];
                prevEndXY = xy_col(end,:);
            else
                % 奇数段（t>=3）：顶端水平移到下一列顶端，再 上->下 扫描
                xy_col  = rc2xy(rc_curr, rows);         % 上->下
                x_nextT = xy_col(1,1);
                step_h  = [x_nextT, y_top];
                routeXY = [prevEndXY; step_h; xy_col];
                prevEndXY = xy_col(end,:);
            end
        end

        % ========== 计算覆盖（并记录重叠） ==========
        % 注意：这里调用扩展后的 computeRouteCoverage，接收额外两个输出
        [M_new, coveredMask, overlapRatio, overlapIdx] = computeRouteCoverage( ...
            routeXY, u_z, theta, coveredMask, rows, cols);

        % 保存
        M_vals(i, k_idx) = M_new;                % 新增覆盖率（与你原来 M 定义一致）
        Overlap_vals(i, k_idx) = overlapRatio;  % 重叠占比（占 Q 总格子数）
        overlapIdxs{i, k_idx} = overlapIdx;     % 重叠格子线性索引

        % 能量（保持原函数）
        E_vals(i, k_idx) = computeRouteEnergy(routeXY, E1);
    end
end

%% ---------------- 生成 c0（每条路线的先天识别概率，0.70-0.95） ----------------
c0_min = 0.70;
c0_max = 0.95;
% 每条路线一个固定的先天识别概率
c0 = c0_min + (c0_max - c0_min) * rand(1, k);   % 1 x k
% 说明：若想指定具体向量，请直接替换上面这一行，如 c0 = [0.9,0.85, ...];
% === 生成 y：实际监测概率矩阵 ===
% 维度与 M_vals 相同：n × k

noiseLevel = 0;      % 噪声幅度（±2%）
overlapGain = 0.3;      % 重叠增强系数（可调，0.3 表示重叠率每升高 0.1，提升 0.03 概率）

y = zeros(size(M_vals));  % 初始化

for i = 1:n
    for j = 1:k
        % 基础概率 + 噪声
        base = c0(j) + noiseLevel * randn();   % 高斯噪声
        
        % 重叠提升：OverLap_vals 越大，提升越明显
        enhance = overlapGain * Overlap_vals(i, j);
        
        % 综合监测概率
        y(i, j) = base + enhance;
    end
end

% 限制在 [0,1] 区间
y = min(max(y, 0), 1);
X_DATA = double(E_vals > 0);   % n × k
new_y= y.* X_DATA ;