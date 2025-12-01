clc; clear;

clear all
clc
% === map===
rows      = 10;    % 地图行数
cols      = 10;    % 地图列数
routeWidth= 2;     % 每条环形路线与下一条的间隔（格子数）


% 先计算路线，routes{k} 中是第 k 条路径所有格子的 [row,col]  routes{k} 提取第 k 条路径的行列坐标
routes = computeRoutes(rows, cols, routeWidth);


k = numel(routes);%路线数
m = 100;  % 抽样次数

%%%%====sample=======%%%%%
% 如果要取出第 3 次抽样的第 l 条选中路线：sampleRoutes{3}{l}
[X, sampleIdx, sampleRoutes] = sampleRouteSamples(routes, m);

%%%%====Calculate the monitoring probability and energy=======%%%%%
u_z   = 8;             % UAV 高度（m）
theta = deg2rad(30);    % 相机 FOV 半角（rad）转换成弧度制30*(Π/180)
E1    =1;              % 假设每米能耗 0.5 单位
M_vals = zeros(m, k);
E_vals = zeros(m, k);

y=zeros(m, 1);

for i = 1:m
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


% ============================================================
% GA for EQO with CV-BIC model selection on group size k
% 改动点：
%   (A) 统一 CV 划分：同一批 splits 对所有 k 复用
%   (B) 降低 GA 随机波动：更稳的 GA 超参 + 精英 + 小规模重启
% ============================================================

%% ========= 用户数据输入 =========
M = M_vals;      % m x n
E = E_vals; 
[m, n] = size(M);

% 示例 y（如有真实 y，替换下行）
y_moni = 0.65 + (0.95 - 0.65) * rand(n,1);
y = M * y_moni;

Emin = E1 * (round(0.2*n)*(rows-1) + routeWidth*(round(0.2*n)-1));
Emax = E1 * ( round(0.8*n)*(rows-1) + cols);
%% ========= GA 与 CV 设置 =========
% ——更稳的 GA 超参——
popSize   = 150;    % 稍大些
maxGen    = 250;
pc        = 0.85;   % 交叉率略降
pm        = 0.10;   % 变异率明显降
eliteKeep = 4;      % 精英保留
stallGen  = 100;    % 早停
Lamta     = 0;      % 你的能量惩罚系数(保持原样)

% ——CV 设置——
nSplits   = 60;             % 50/50 重复次数
kGrid     = round(0.2*n):round(0.8*n); % 建议排除两端极端 k

% ——同一批 CV 划分供所有 k 复用——
splits = cell(nSplits,1);
for s = 1:nSplits
    idxperm = randperm(m);
    tr = idxperm(1:floor(m/2));
    te = idxperm(floor(m/2)+1:end);
    splits{s} = struct('tr',tr,'te',te);
end

% ——每个 split 内对 GA 进行小规模重启——
R_restart = 3;  % 每个 split、每个 k 运行 R 次取最优

%% ========= 外层：固定 k，CV-BIC 选择 =========
BIC_med = nan(numel(kGrid),1);
R2_med  = nan(numel(kGrid),1);      % OOB R^2(相关系数平方)
bestX_each = cell(numel(kGrid),1);

for idxk = 1:numel(kGrid)
    kcard = kGrid(idxk);
    bics = nan(nSplits,1);
    r2s  = nan(nSplits,1);
    bestIC_for_k = inf;    % 越小越好
    x_keep = zeros(1,n);

    fprintf('\n=== k = %d ===\n', kcard);

    for s = 1:nSplits
        % ----- 取统一的 50/50 划分（对所有 k 复用）-----
        tr = splits{s}.tr; te = splits{s}.te;

        Mtr = M(tr,:); Etr = E(tr,:); ytr = y(tr);
        Mte = M(te,:); Ete = E(te,:); yte = y(te);

        % ----- 训练集去均值（测试集复用训练均值）-----
        muM_tr = mean(Mtr,1);
        muE_tr = mean(Etr,1);
        M0_tr  = Mtr - muM_tr;
       % E0_tr  = Etr - muE_tr;

         % 列尺度（建议 L2 或 std）
        col_scale = sqrt(sum(M0_tr.^2,1)) + 1e-12;  % L2 范数
        % col_scale = std(M0_tr, 0, 1) + 1e-12;     % 或标准差
        
        M0_tr = M0_tr ./ col_scale;
        

        E0_tr=Etr ;
        y0_tr  = ytr - mean(ytr);
        % 单位化（eval_pop_r2 允许非单位范数，但单位化更稳一点）
        y0_tr_unit = y0_tr / max(norm(y0_tr),1e-12);

        % ====== GA（固定基数 k）：最大化 r^2(s0,y0) ======
        bestFit = -inf; bestX = [];
        for rr = 1:R_restart
            pop = init_population_k(popSize, n, kcard);
            fit = eval_pop_r2(pop, M0_tr, y0_tr_unit, E0_tr, Lamta,routeWidth,  rows,E1,Emin,Emax);

            stallCount = 0;
            for gen = 1:maxGen
                mating = roulette_sus_select(pop, fit);
                off = single_point_crossover(mating, pc);
                off = repair_population_to_k(off, kcard);
                off = swap_mutation_k(off, pm);
                fit_off = eval_pop_r2(off, M0_tr, y0_tr_unit, E0_tr, Lamta,routeWidth,  rows,E1,Emin,Emax);

                % 精英保留
                if eliteKeep > 0
                    [~, ord] = sort(fit, 'descend');
                    elites = pop(ord(1:eliteKeep), :);
                    off(end-eliteKeep+1:end,:) = elites;
                    fit_off(end-eliteKeep+1:end) = eval_pop_r2(elites, M0_tr, y0_tr_unit, E0_tr, Lamta, routeWidth,  rows,E1,Emin,Emax);
                end

                pop = off; fit = fit_off;
                [curBest, idxB] = max(fit);
                if curBest > bestFit + 1e-12
                    bestFit = curBest; bestX = pop(idxB,:);
                    stallCount = 0;
                else
                    stallCount = stallCount + 1;
                end
                if stallCount >= stallGen, break; end
            end
        end

        % ====== 训练上拟合 → 测试上算 BIC 与 r^2(oob) ======
        M0_tr  = Mtr - muM_tr;
        M0_te  = Mte - muM_tr;

        M0_tr = M0_tr ./ col_scale;
        M0_te = M0_te ./ col_scale;

        y0_tr  = ytr - mean(ytr);
        y0_te  = yte - mean(ytr);    % 注意这里用训练均值

        sel = find(bestX);           % 选中的列索引
        Xtr = M0_tr(:, sel);

        % 稳健回归解（与原实现一致）
        if size(Xtr,2) >= numel(tr)
            beta = lsqminnorm(Xtr, y0_tr);
        else
            beta = Xtr \ y0_tr;
        end

        yhat0   = M0_te(:, sel) * beta;
        resid_te = y0_te - yhat0;
%         RSS_te   = sum(resid_te.^2);
%         n_te     = numel(te);

        % BIC：参数数 = k（不含截距，因为已中心化）
        RSS_tr  = sum((y0_tr - M0_tr(:,sel)*beta).^2);
        p_eff  = numel(sel);
        BIC_te  = numel(tr)*log(RSS_tr/numel(tr)) + p_eff*log(numel(tr));

%         p_eff  = numel(sel);
%         BIC_te = n_te * log(RSS_te / n_te + eps) + p_eff * log(n_te);
        bics(s) = BIC_te;

        % OOB r^2
        r2s(s) = r2_corr(yhat0, y0_te);

       

       % --- 能耗修正 ---
        cols_sel = find(bestX);           % 当前最优解的列索引
        E_k = buildRouteXY_backforth_from_order(sort(cols_sel), rows, routeWidth, E1);

        Ehat_k  = (E_k - Emin) / max(Emax - Emin, 1e-12);
        
        gamma   = 31;   % 能耗权重，建议多试几个 {1,5,10,20}
        BIC_star = BIC_te + gamma * Ehat_k;
        bics(s)  = BIC_star;

   

          

        

%          if BIC_te < bestIC_for_k
%             bestIC_for_k = BIC_te;
%             x_keep = bestX;                 % 保留该 k 下最优
%         end

          if BIC_star < bestIC_for_k
                bestIC_for_k = BIC_star;
                x_keep = bestX;                 % 保留该 k 下最优
          end

    end

    BIC_med(idxk) = median(bics);
    R2_med(idxk)  = median(r2s);
    bestX_each{idxk} = x_keep;

    fprintf('k=%d | median BIC(test)=%.3f, median r^2_oob=%.3f\n', ...
            kcard, BIC_med(idxk), R2_med(idxk));

end

%% ========= 选择最优 k 与 x（按 BIC 中位数最小）=========
[~, idxBest] = min(BIC_med);
k_star = kGrid(idxBest);
x_star = bestX_each{idxBest};

% 用全量样本按 r^2 计算最终 EQ(x*)
M0_full = M - mean(M,1);
y0_full = y - mean(y); y0_full = y0_full / max(norm(y0_full),1e-12);
s0_full = M0_full * x_star(:);
EQ_star_r2 = r2_corr(s0_full, y0_full);

fprintf('\n================ 最终结果（CV-BIC 选择） ================\n');
fprintf('最优组规模 k* = %d\n', k_star);
fprintf('x* (0/1) = \n'); disp(x_star);
fprintf('EQ(x*) by r^2 (== Rayleigh) = %.6f\n', EQ_star_r2);

% 可视化：BIC 与 OOB r^2 随 k 的变化
figure('Position',[200 200 600 500]);
plot(kGrid, BIC_med, '-o','LineWidth',2); grid on;
xlabel('Group size $k$','Interpreter','latex','FontName','Times New Roman','FontSize', 14); 
ylabel('BIC','FontName','Times New Roman','FontSize', 14);
set(gca,'FontSize',14,'FontName','Times New Roman');

figure('Position',[200 200 600 500]); 
plot(kGrid, R2_med, '-o','LineWidth',2); grid on;
xlabel('Group size $k$','Interpreter','latex','FontName','Times New Roman','FontSize', 14); 
ylabel('$r^2$','Interpreter','latex','FontName','Times New Roman','FontSize', 14);
set(gca,'FontSize',14,'FontName','Times New Roman');

%% ================== 子函数 ==================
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
[P, n] = size(pop);
for i = 1:P
    if rand < pm
        idx1 = find(pop(i,:)==1);
        idx0 = find(pop(i,:)==0);
        if ~isempty(idx1) && ~isempty(idx0)
            a = idx1(randi(numel(idx1)));
            b = idx0(randi(numel(idx0)));
            pop(i,[a b]) = pop(i,[b a]); % 交换，保持 sum(x) 不变
        end
    end
end
end

function fit = eval_pop_r2(pop, M0, y0_unit, E0, Lamta, routeWidth,  rows,E1,Emin,Emax)
% 适应度：r^2 = ((s0'*y0)^2) / ((s0'*s0)*(y0'*y0))
% 其中 s0 = M0*x；这里允许 y0_unit 未单位化，但建议外部单位化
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
        R2  = ((s0' * y0_unit)^2) / ( s0' * s0 + eps);
        % 如需能量惩罚，请把上面的 Lamta 项写成 Lamta*sum(E0*x)

         % ——能耗（用 back-forth 快速式；顺序用升序，也可把顺序一起优化）——
        cols_sel = find(x==1)';              % 选中的列索引
        cols_sel = sort(cols_sel);           % 固定升序；若你优化顺序，在此改为该顺序
 
        E = buildRouteXY_backforth_from_order(cols_sel, rows, routeWidth, E1);
        Ehat = (E - Emin) / max(Emax - Emin, 1e-12);    % 归一化到[0,1]
     
       
      fit(i)= R2 * (1 + Lamta * Ehat);
        %fit(i) = num / den;
    end
end
end

function r2 = r2_corr(s, y)
    % 相关系数平方 r^2（两向量先各自去均值）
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
