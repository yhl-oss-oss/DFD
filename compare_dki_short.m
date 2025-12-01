clc; clear; rng(42);
%writematrix( new_y, 'new_y.csv');
% ================= 固定k、批量N，各数据组独立GA =================
k = 19;                          % 固定组规模
k2 = 17;                          % 固定组规模

Nlist = 0:20:100;    % 你给定的N列表
bSecond = 50;                    % 第二块拼接固定取50行

rows      =100;    % 地图行数
cols      = 100;    % 地图列数
routeWidth= 2;     % 每条环形路线与下一条的间隔（格子数）


% 先计算路线，routes{k} 中是第 k 条路径所有格子的 [row,col]  routes{k} 提取第 k 条路径的行列坐标
routes = computeRoutes(rows, cols, routeWidth);
u_z   = 10;             % UAV 高度（m）
theta = deg2rad(30);    % 相机 FOV 半角（rad）
E1    = 1;              % 假设每米能耗 0.5 单位


% 读取数据（CSV）
M_vals = readmatrix('C:\Users\YHL\Desktop\moni\code_moni\data\fina\M_vals_fin.csv');  % m1 x n
E_vals = readmatrix('C:\Users\YHL\Desktop\moni\code_moni\data\fina\E_vals_fin.csv');  % m1 x n
M_vals_1 = M_vals(1:200,:);
E_vals_1= E_vals(1:200,:);
M_vals_dki =M_vals(201:300,:);
E_vals_dki= E_vals(201:300,:);
y  = readmatrix('C:\Users\YHL\Desktop\moni\code_moni\data\fina\y_fin.csv');   % m3 x n  
y_dki   = readmatrix('C:\Users\YHL\Desktop\moni\code_moni\data\fina\dki_y_fin.csv');   % m3 x n 
y_test  = readmatrix('C:\Users\YHL\Desktop\moni\code_moni\data\fina\y_test_fin.csv');   % m3 x n 

% 维度检查
n = size(M_vals_dki,2);
m1 = size(M_vals_1,1);
m2 = size(M_vals_dki,1);

 y_moni = zeros(1, size(y,2));
for i = 1:size(y,2)
    col = y(:,i);
    y_moni(i) =mean(col(col ~= 0));
   
end
 y_moni= y_moni';


% 预分配结果
numGroups = numel(Nlist);

moni_sample_vec   = zeros(1, numGroups);
moni_sample_valid_vec  = zeros(1, numGroups);
moni_sample_short_vec  = zeros(1, numGroups);
moni_sample_valid_short_vec  = zeros(1, numGroups);

energy_sample_vec = zeros(1, numGroups);
energy_sample_short_vec = zeros(1, numGroups);

moni_DKI_vec      = zeros(1, numGroups);
moni_DKI_valid_vec     = zeros(1, numGroups);
moni_DKI_short_vec  = zeros(1, numGroups);
moni_DKI_valid_short_vec     = zeros(1, numGroups);

energy_DKI_vec    = zeros(1, numGroups);
energy_DKI_short_vec=zeros(1, numGroups);

r2_sample_vec     = zeros(1, numGroups);
r2_DKI_vec        = zeros(1, numGroups);

routes_sample     = cell(1, numGroups);   % 存路线索引（1-based）
routes_DKI        = cell(1, numGroups);
routes_sample_short     = cell(1, numGroups);   % 存路线索引（1-based）
routes_DKI_short        = cell(1, numGroups);


% 共享的GA参数（更稳一些）
params.popSize   = 250;
params.maxGen    = 400;
params.pc        = 0.85;
params.pm        = 0.10;
params.eliteKeep = 4;
params.stallGen  = 100;
params.restarts  = 3;
params.Lamta     = 2;   % 能量惩罚系数(如需惩罚可设1e-3~1e-1)

% --------------------------- 主循环 ---------------------------
for i = 1:numGroups
    N = Nlist(i);
    fprintf('\n========== N = %d ==========\n', N);

    % 固定抽取方式：前N行 + 前bSecond行（如需随机抽样可改成 randperm）
    idxA_1 = 1:bSecond;     %会变的，那就抽取dki
    idxB_2 = 1:N;
    idxB_3 = 1:N;

    % ===== 第一组（sample）：M_vals_1(1:N,:) + M_vals_2(1:50,:) =====
    M_temp = [ M_vals_1(idxA_1, :);  M_vals_dki(idxB_2, :) ];
    E_temp = [ E_vals_1(idxA_1, :);  E_vals_dki(idxB_2, :) ];
    y_com= [ y(idxA_1, :); y_test(idxB_2, :) ];
    % 目标向量 y：用“覆盖概率之和”的思路（与您片段保持一致）
    y_temp = M_temp .* y_com;
    y_temp=sum(y_temp,2);

    % 调 GA（固定k）
    [x_sample_temp, r2_sample] = solve_ga_fixed_k(M_temp, E_temp, y_temp, k, params);
    [x_sample_short, r2_sample_short] =solve_ga_short_k(M_temp, E_temp, y_temp, k2, params);

    % 统计指标（监测量与能量）
    sel_sample = find(x_sample_temp ~= 0);
    sel_sample_short = find(x_sample_short ~= 0);

    [moni_sample, energy_sample, moni_sample_each] = eval_moni_energy_from_routes(x_sample_temp, routes, rows, cols, u_z, theta, E1);

    [moni_sample_short, energy_sample_short, moni_sample_each_short] = eval_moni_energy_from_routes(x_sample_short, routes, rows, cols, u_z, theta, E1);

     moni_sample_valid= moni_sample_each'*y_moni;
     moni_sample_valid_short= moni_sample_each_short'*y_moni;


    % 存储
    r2_sample_vec(i)     = r2_sample;
    moni_sample_vec(i)   = moni_sample;
    moni_sample_short_vec(i)   = moni_sample_short;
    moni_sample_valid_vec(i)=moni_sample_valid;
    moni_sample_valid_short_vec (i)=moni_sample_valid_short;
    energy_sample_vec(i) = energy_sample;
    energy_sample_short_vec(i)=energy_sample_short;
    routes_sample{i}     = sel_sample(:)';  % 1-based
    routes_sample_short{i}     = sel_sample_short(:)';  % 1-based
    fprintf('[sample]  r2=%.4f | moni=%.4f | moni_vaid=%.4f | energy=%.4f | routes(%d)= ', ...
        r2_sample, moni_sample, moni_sample_valid, energy_sample, numel(sel_sample));
    fprintf('%d ', sel_sample); fprintf('\n');

    % ===== 第二组（DKI）：M_vals_1(1:N,:) + qtst_mp(1:50,:) =====
    M_temp2 = [ M_vals_1(idxA_1, :);  M_vals_dki(idxB_3, :) ];
    E_temp2 = [ E_vals_1(idxA_1, :);  E_vals_dki(idxB_3, :) ];
   
    y_com2=[ y(idxA_1, :);  y_dki(idxB_3, :) ];


    y_temp2 =  M_temp2 .* y_com2;
    y_temp2=sum(y_temp2,2);
    

    [x_DKI_temp, r2_DKI] = solve_ga_fixed_k(M_temp2, E_temp2, y_temp2, k, params);

    [x_DKI_short, r2_DKI_short] =solve_ga_short_k(M_temp2, E_temp2, y_temp2, k2, params);

    sel_DKI   = find(x_DKI_temp ~= 0);
    sel_DKI_short   = find(x_DKI_short ~= 0);
%     moni_DKI  = sum(sum(M_temp2(:, sel_DKI)));
%     energy_DKI= sum(E_temp2 * x_DKI_temp(:));
    [moni_DKI, energy_DKI, moni_DKI_each] = eval_moni_energy_from_routes(x_DKI_temp, routes, rows, cols, u_z, theta, E1);
    [moni_DKI_short, energy_DKI_short, moni_DKI_each_short] = eval_moni_energy_from_routes(x_DKI_short, routes, rows, cols, u_z, theta, E1);


    moni_DKI_valid= moni_DKI_each'*y_moni;
    moni_DKI_valid_short= moni_DKI_each_short'*y_moni;


    r2_DKI_vec(i)    = r2_DKI;
    moni_DKI_vec(i)  = moni_DKI;
    moni_DKI_short_vec(i)  = moni_DKI_short;
    moni_DKI_valid_vec(i) = moni_DKI_valid;
    moni_DKI_valid_short_vec(i) = moni_DKI_valid_short;
    energy_DKI_vec(i)= energy_DKI;
    energy_DKI_short_vec(i)= energy_DKI_short;
    routes_DKI{i}    = sel_DKI(:)';
    routes_DKI_short{i}    = sel_DKI_short(:)';
    fprintf('[DKI   ]  r2=%.4f | moni=%.4f | moni_vaid=%.4f | energy=%.4f | routes(%d)= ', ...
        r2_DKI, moni_DKI,  moni_DKI_valid, energy_DKI, numel(sel_DKI));
    fprintf('%d ', sel_DKI); fprintf('\n');
end

% --------------------------- 保存与导出 ---------------------------
% 汇总到表（便于画图/复核）
T = table( Nlist(:), r2_sample_vec(:), moni_sample_vec(:), moni_sample_valid_vec(:), energy_sample_vec(:), ...
           r2_DKI_vec(:),    moni_DKI_vec(:),  moni_DKI_valid_vec(:),  energy_DKI_vec(:), ...
           'VariableNames', {'N','r2_sample','moni_sample','moni_sample_valid','energy_sample', ...
                                   'r2_DKI',  'moni_DKI', 'moni_DKI_valid' ,'energy_DKI'});
writetable(T, 'batchN_summary.csv');

% 路线索引另存一份
S = struct();
S.Nlist          = Nlist;
S.k              = k;

S.routes_sample  = routes_sample;
S.routes_DKI     = routes_DKI;
S.routes_sample_short  = routes_sample_short;
S.routes_DKI_short     = routes_DKI_short;

S.r2_sample_vec  = r2_sample_vec;
S.r2_DKI_vec     = r2_DKI_vec;

S.moni_sample_vec= moni_sample_vec;
S.moni_DKI_vec   = moni_DKI_vec;

S.moni_sample_short_vec=moni_sample_short_vec;
S.moni_DKI_short_vec=moni_DKI_short_vec;


S.moni_sample_valid_vec= moni_sample_valid_vec;
S.moni_DKI_valid_vec = moni_DKI_valid_vec;

S.moni_sample_valid_short_vec=  moni_sample_valid_short_vec;
S.moni_DKI_valid_short_vec  = moni_DKI_valid_short_vec;

S.energy_sample_vec = energy_sample_vec;
S.energy_DKI_vec    = energy_DKI_vec;

S.energy_sample_short_vec = energy_sample_short_vec;
S.energy_DKI_short_vec    = energy_DKI_short_vec;

save('batchN_routes.mat','-struct','S');

fprintf('\n== 已保存：batchN_summary.csv 与 batchN_routes.mat ==\n');



%%==================画图=============================
figure;


% 调整子图位置避免与图例重叠
subplot(3, 1, 1);
bar([moni_sample_vec',moni_DKI_vec', moni_sample_short_vec']);
ylabel('Monitoring Probability', 'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18);
set(gca, 'XTickLabel', {}); % 移除x轴标签
set(gca, 'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18,'Position', [0.15 0.7 0.7 0.22]); % 调整位置

subplot(3, 1, 2);
bar([moni_sample_valid_vec',moni_DKI_valid_vec', moni_sample_valid_short_vec']);
ylabel('Actual Monitoring Probability', 'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18);
set(gca, 'XTickLabel', {}); % 移除x轴标签
set(gca,'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18 ,'Position', [0.15 0.4 0.7 0.22]);

subplot(3, 1, 3);
bar([energy_sample_vec', energy_DKI_vec',energy_sample_short_vec']);
set(gca, 'XTickLabel', {'50', '70', '90', '110', '130', '150'}, 'FontName', 'Times New Roman', 'FontSize', 18);
ylabel('Energy', 'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18);
xlabel('Sample Size', 'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18);
set(gca,'FontWeight','bold','FontName', 'Times New Roman', 'FontSize', 18 ,'Position', [0.15 0.1 0.7 0.22]);

% 在顶部先创建图例
hL = legend({'Sample+EQO', 'DL+Sample+EQO', 'Sample+Short','DL+Sample+Short'}, ...
    'Orientation', 'horizontal', ...
    'FontSize', 18, ...
    'FontWeight', 'bold', ... 
     'Position', [0.3 0.92 0.4 0.05]);


% =======================================================================
%                              子函数
% =======================================================================
function [x_star, r2_full] = solve_ga_fixed_k(M, E, y, k, params)
    % 按r^2(Rayleigh) 做适应度，固定k
%     M0 = M - mean(M,1);
%     y0 = y - mean(y); y0 = y0 / max(norm(y0),1e-12);
%     E0 = E - mean(E,1);
    M0 = M - mean(M,1);
    M0=M0 ./(sqrt(sum(M0.^2,1)) + 1e-12);
    y0 = y - mean(y); y0 = y0 / max(norm(y0),1e-12);
%     E0=E0 ./(sqrt(sum(E0.^2,1)) + 1e-12);
    E0 = E; 
    bestFit = -inf; x_star = [];
    for rr = 1:params.restarts
        pop = init_population_k(params.popSize, size(M,2), k);
        fit = eval_pop_r2(pop, M0, y0, E0, params.Lamta);

        stallCount = 0;
        for gen = 1:params.maxGen
            mating = roulette_sus_select(pop, fit);
            off = single_point_crossover(mating, params.pc);
            off = repair_population_to_k(off, k);
            off = swap_mutation_k(off, params.pm);
            fit_off = eval_pop_r2(off, M0, y0, E0, params.Lamta);

            if params.eliteKeep > 0
                [~, ord] = sort(fit, 'descend');
                elites = pop(ord(1:params.eliteKeep), :);
                off(end-params.eliteKeep+1:end,:) = elites;
                fit_off(end-params.eliteKeep+1:end) = eval_pop_r2(elites, M0, y0, E0, params.Lamta);
            end

            pop = off; fit = fit_off;
            [curBest, idxB] = max(fit);
            if curBest > bestFit + 1e-12
                bestFit = curBest; x_star = pop(idxB,:);
                stallCount = 0;
            else
                stallCount = stallCount + 1;
            end
            if stallCount >= params.stallGen, break; end
        end
    end

    % 返回最终 r^2
    s0 = M0 * x_star(:);
    r2_full = r2_corr(s0, y0);
end


function [x_star, r2_full] = solve_ga_short_k(M, E, y, k, params)
    % 按r^2(Rayleigh) 做适应度，固定k
    M0 = M - mean(M,1);
    y0 = y - mean(y); y0 = y0 / max(norm(y0),1e-12);
%     E0 = E - mean(E,1);
     E0 = E ;
    bestFit = -inf; x_star = [];
    for rr = 1:params.restarts
        pop = init_population_k(params.popSize, size(M,2), k);
        fit = eval_tradition_r2(pop, M0, E0, params.Lamta);

        stallCount = 0;
        for gen = 1:params.maxGen
            mating = roulette_sus_select(pop, fit);
            off = single_point_crossover(mating, params.pc);
            off = repair_population_to_k(off, k);
            off = swap_mutation_k(off, params.pm);
            fit_off = eval_tradition_r2(off, M0, E0, params.Lamta);

            if params.eliteKeep > 0
                [~, ord] = sort(fit, 'descend');
                elites = pop(ord(1:params.eliteKeep), :);
                off(end-params.eliteKeep+1:end,:) = elites;
                fit_off(end-params.eliteKeep+1:end) = eval_tradition_r2(elites, M0, E0, params.Lamta);
            end

            pop = off; fit = fit_off;
            [curBest, idxB] = max(fit);
            if curBest > bestFit + 1e-12
                bestFit = curBest; x_star = pop(idxB,:);
                stallCount = 0;
            else
                stallCount = stallCount + 1;
            end
            if stallCount >= params.stallGen, break; end
        end
    end

    % 返回最终 r^2
    s0 = M0 * x_star(:);
    r2_full = r2_corr(s0, y0);
end




function fit = eval_tradition_r2(pop, M0, E0, Lamta)
    [popSize, ~] = size(pop);
    fit = zeros(popSize,1);
    for i = 1:popSize
        x = pop(i,:)';
        if ~any(x)
            fit(i) = -1e6;
        else
            penE  = sum(E0 * x);   % 如担心负值可替换为 sum(max(E0*x,0))
            fit(i) = -penE;
        end
    end
end


function pop = init_population_k(P, n, k)
    pop = zeros(P, n);
    for i = 1:P, pop(i, randperm(n, k)) = 1; end
end

function pop = repair_population_to_k(pop, k)
    [P, n] = size(pop);
    for i = 1:P
        s = sum(pop(i,:));
        if s > k
            idx1 = find(pop(i,:)==1);
            flip = idx1(randperm(numel(idx1), s-k));
            pop(i, flip) = 0;
        elseif s < k
            idx0 = find(pop(i,:)==0);
            flip = idx0(randperm(numel(idx0), k-s));
            pop(i, flip) = 1;
        end
    end
end

function offspring = single_point_crossover(pop, pc)
    [P, n] = size(pop);
    offspring = pop;
    ord = randperm(P);
    for i = 1:2:(P-1)
        p1 = ord(i); p2 = ord(i+1);
        if rand < pc
            cp = randi([1, n-1]);
            c1 = [offspring(p1,1:cp), offspring(p2,cp+1:end)];
            c2 = [offspring(p2,1:cp), offspring(p1,cp+1:end)];
            offspring(p1,:) = c1; offspring(p2,:) = c2;
        end
    end
end



function pop = swap_mutation_k(pop, pm)
    [P, ~] = size(pop);
    for i = 1:P
        if rand < pm
            idx1 = find(pop(i,:)==1);
            idx0 = find(pop(i,:)==0);
            if ~isempty(idx1) && ~isempty(idx0)
                a = idx1(randi(numel(idx1)));
                b = idx0(randi(numel(idx0)));
                pop(i,[a b]) = pop(i,[b a]); % 保持sum(x)不变
            end
        end
    end
end


function fit = eval_pop_r2(pop, M0, y0_unit, E0, Lamta)
    [popSize, ~] = size(pop);
    fit = zeros(popSize,1);
    y_norm2 = max(y0_unit' * y0_unit, 1e-12);
    for i = 1:popSize
        x = pop(i,:)';
        if ~any(x)
            fit(i) = -1e6;
        else
            s0  = M0 * x;
            num = (s0' * y0_unit)^2;
            den_s = s0' * s0 ;
            penE  = Lamta * sum(E0 * x);   % 如担心负值可替换为 sum(max(E0*x,0))
            fit(i) = num / (den_s + penE);
        end
    end
end

function r2 = r2_corr(s, y)
    s0 = s - mean(s); y0 = y - mean(y);
    num = (s0' * y0)^2;
    den = (s0' * s0) * (y0' * y0) + eps;
    r2 = num / den;
end

function mating = roulette_sus_select(pop, fit)
    P = size(pop,1);
    mating = zeros(size(pop));
    f = fit - min(fit) + 1e-12;
    s = sum(f);
    if ~isfinite(s) || s <= 0
        idx = randi(P, [P,1]); mating = pop(idx,:); return;
    end
    p = f / s; cum = cumsum(p);
    start = rand / P; ptrs = start + (0:P-1)/P;
    j = 1;
    for i = 1:P
        while ptrs(i) > cum(j)
            j = j + 1; if j > P, j = P; break; end
        end
        mating(i,:) = pop(j,:);
    end
end


function [moni_acc, energy_acc, mono_each] = ...
    eval_moni_energy_from_routes(sel_idx, routes, rows, cols, u_z, theta, E1)

    Q = rows * cols;
    coveredMask = false(Q, 1);
     y_top    = rows - 0.5;
    y_bottom = 0.5;

    selIdx =find(sel_idx);     
    T = numel(selIdx);

    mono_each   = zeros(length(sel_idx),1);
    energy_acc  = 0;

    for t = 1:T
        k_idx = selIdx(t);
         
        rc_curr = routes{k_idx};

        if t == 1
%             grid = routes{ k_idx };  % [row, col]
%             routeXY = [ grid(:,2)-0.5,  rows - grid(:,1) + 0.5 ];
               xy_col  = rc2xy(rc_curr, rows);   % 上->下
                routeXY = xy_col;
                prevEndXY = xy_col(end,:);        % 结束在底端
        else
             if mod(t,2) == 0
                % 偶数段：下 -> 上 扫描
                xy_col  = rc2xy(flipud(rc_curr), rows);  % 下->上
                % 下一列底端的 x（xy_col 第一点即底端）
                x_nextB = xy_col(1,1);
                step_h  = [x_nextB, y_bottom];          % 在底端的水平移动
                routeXY = [prevEndXY; step_h; xy_col];  % 串接
                prevEndXY = xy_col(end,:);              % 结束在顶端
            else
                % 奇数段（t>=3）：上 -> 下 扫描
                xy_col  = rc2xy(rc_curr, rows);         % 上->下
                % 下一列顶端的 x（xy_col 第一点即顶端）
                x_nextT = xy_col(1,1);
                step_h  = [x_nextT, y_top];             % 在顶端的水平移动
                routeXY = [prevEndXY; step_h; xy_col];  % 串接
                prevEndXY = xy_col(end,:);              % 结束在底端
            end
%             prev_grid = routes{ selIdx(t-1) };
%             curr_grid = routes{ k_idx };
%             routeXY = [ prev_grid(end,2)-0.5,  rows - prev_grid(end,1) + 0.5; ...
%                         curr_grid(:,2)-0.5,    rows - curr_grid(:,1) + 0.5 ];
        end

        % 覆盖与能量（无论函数返回向量或标量，这里都压成标量）
        [mono_now, coveredMask] = computeRouteCoverage2(routeXY, u_z, theta, coveredMask, rows, cols);
        en_now = computeRouteEnergy(routeXY, E1);

        mono_each(k_idx)  = sum(mono_now(:));   % 标量
        energy_acc    = energy_acc + sum(en_now(:));  % 标量累计
    end

    moni_acc = sum(mono_each);  % 标量
end



% === computeVerticalRoutes.m ===
function routes =  computeRoutes(rows, cols, route_width)
% 计算竖直巡检路线
% 输入:
%   rows, cols     — 地图行列数
%   route_width    — 两条线路之间的列间隔
% 输出:
%   routes         — cell 数组，每个 routes{k} 是一个 rows×2 的 [row,col] 矩阵

    numLines = floor(cols / route_width);
    routes = cell(numLines, 1);
    for k = 1:numLines
        colIdx = (k-1)*route_width + 1;
        rowIdx = (1:rows)';
        colVec = repmat(colIdx, rows, 1);
        routes{k} = [rowIdx, colVec];
    end
end


function [M, coveredMask] = computeRouteCoverage2(...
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


function E = computeRouteEnergy(routeXY, E1)
% computeEnergyFromRoute  计算根据抽样得到的路径 x 的能量消耗
%
% 输入：
%   E1      — 每单位距离的能量消耗系数
%   rows    — 栅格地图行数，用来将行号转换为 y 坐标
%
% 输出：
%   E       — 能量消耗的总和

 % 计算该路径的总距离 D
deltas  = diff(routeXY, 1, 1);
segLens = sqrt(sum(deltas.^2, 2));
D       = sum(segLens);
% 累加能量消耗
E =  E1 * D;

end

function xy = rc2xy(rc, rows)
    % rc: N×2, [row, col]（row 从 1 到 rows，自上而下）
    % x = col - 0.5
    % y = rows - row + 0.5  （把“上=大 y， 下=小 y”）
    x = rc(:,2) - 0.5;
    y = rows - rc(:,1) + 0.5;
    xy = [x, y];
end
