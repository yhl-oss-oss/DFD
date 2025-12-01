clc; clear; rng(42);

% ============================================================
% 单个 k 的遗传算法（GA），在全量数据上运行并绘制收敛曲线
% ============================================================

%% ====== 用户数据输入 ======
M = load('M_vals_real.csv');      % m x n
M =M(1:200,:);

E = load('E_vals_real.csv');  

E =E(1:200,:);% m x n (如需惩罚可使用)

[m, n] = size(M);

% 如果你有真实 y，请把下面两行替换为 y = <你的y>;
y_moni = load('y_real.csv'); 
y = M(1:200,:) .* y_moni;
y=sum(y,2)

%% ====== GA 超参 ======
popSize   = 150;
maxGen    = 250;
pc        = 0.85;
pm        = 0.10;
eliteKeep = 4;
stallGen  = 100;
Lamta     = 0;      % 若需能量惩罚，设 >0

R_restart = 3;      % 重启次数（可设为1以只跑一次）
kcard = 25;         % 你要的组规模 k

doSave = false;     % 若想保存结果为 mat 文件，设为 true

%% ====== 全量数据中心化/单位化 ======
muM_full = mean(M,1);
M0_full  = M - muM_full;
y0_full  = y - mean(y);
y0_full_unit = y0_full / max(norm(y0_full), 1e-12);

% E0 全量中心化（若使用 Lamta）
E0_full = E - mean(E,1);

%% ====== GA 主循环（单个 k，重启取最好） ======
bestFit_overall = -inf;
bestX_overall = zeros(1,n);

% 保存每次重启最佳收敛曲线（用于可视化对比）
hist_all = cell(R_restart,1);

for rr = 1:R_restart
    % 初始化种群
    pop = init_population_k(popSize, n, kcard);
    fit = eval_pop_r2(pop, M0_full, y0_full_unit, E0_full, Lamta);

    stallCount = 0;
    bestFit_local = -inf; bestX_local = zeros(1,n);
    % 用于记录每代 bestFit（用于绘图）
    bestFit_history = nan(maxGen,1);

    for gen = 1:maxGen
        mating = roulette_sus_select(pop, fit);
        off = single_point_crossover(mating, pc);
        off = repair_population_to_k(off, kcard);
        off = swap_mutation_k(off, pm);
        fit_off = eval_pop_r2(off, M0_full, y0_full_unit, E0_full, Lamta);

        % 精英保留
        if eliteKeep > 0
            [~, ord] = sort(fit, 'descend');
            numEl = min(eliteKeep, numel(ord));
            elites = pop(ord(1:numEl), :);
            off(end-numEl+1:end, :) = elites;
            fit_off(end-numEl+1:end) = eval_pop_r2(elites, M0_full, y0_full_unit, E0_full, Lamta);
        end

        pop = off; fit = fit_off;

        [curBest, idxB] = max(fit);
        bestFit_history(gen) = curBest;

        if curBest > bestFit_local + 1e-12
            bestFit_local = curBest;
            bestX_local = pop(idxB,:);
            stallCount = 0;
        else
            stallCount = stallCount + 1;
        end

        if stallCount >= stallGen
            bestFit_history = bestFit_history(1:gen); % 截断未使用项
            break;
        end
    end % gen

    hist_all{rr} = bestFit_history;

    % 比较重启间的最优
    if bestFit_local > bestFit_overall
        bestFit_overall = bestFit_local;
        bestX_overall = bestX_local;
    end

    fprintf('Restart %d finished. bestFit_local = %.6g (gen=%d)\n', rr, bestFit_local, numel(bestFit_history));
end % rr

%% ====== 用全量数据计算最终 EQ (r^2) ======
s0_full = M0_full * bestX_overall(:);
EQ_r2 = r2_corr(s0_full, y0_full);

fprintf('\n===== 最终结果（单个 k=%d） =====\n', kcard);
fprintf('bestFit (Rayleigh fitness) = %.6g\n', bestFit_overall);
fprintf('x* (0/1) =\n'); disp(bestX_overall);
fprintf('EQ(x*) by r^2 = %.6f\n', EQ_r2);

%% ====== 绘图：重启间收敛曲线 & 最终 s 与 y 的散点 ======
figure('Position',[200 200 800 420]);
hold on;
for rr = 1:R_restart
    h = hist_all{rr};
    if isempty(h), continue; end
    plot(1:numel(h), h, '-','LineWidth',1.5);
end
xlabel('Generation'); ylabel('best fit (Rayleigh)'); grid on;
title(sprintf('GA convergence (k=%d), %d restarts', kcard, R_restart));
legend(arrayfun(@(r)sprintf('restart %d',r), 1:R_restart, 'UniformOutput', false), 'Location','best');

% 绘制 s vs y（去均值）
figure('Position',[200 200 600 450]);
s_center = s0_full - mean(s0_full);
y_center = y0_full - mean(y0_full);
scatter(s_center, y_center, 25, 'filled');
xlabel('s (projected)'); ylabel('y (demeaned)');
title(sprintf('s vs y (r^2 = %.4f)', EQ_r2));
grid on;

%% ====== 可选：保存结果 ======
if doSave
    save(sprintf('GA_k%d_result.mat', kcard), 'bestX_overall', 'bestFit_overall', 'EQ_r2', 'hist_all');
    fprintf('Results saved to GA_k%d_result.mat\n', kcard);
end

%% ========== 子函数 ==========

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
            pop(i,[a b]) = pop(i,[b a]);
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
        den = s0' * s0 + eps + Lamta * sum(E0*x);
        fit(i) = num / (den * y_norm2);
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

