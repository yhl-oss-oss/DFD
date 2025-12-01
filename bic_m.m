clc; clear; close all;

%% ================= 数据载入 =================
M_vals = load('C:\Users\YHL\Desktop\moni\code_moni\data\fina\M_vals_fin.csv');   % m×n
E_vals = load('C:\Users\YHL\Desktop\moni\code_moni\data\fina\E_vals_fin.csv');
y_moni = load('C:\Users\YHL\Desktop\moni\code_moni\data\fina\y_fin.csv');

% 取前 200 样本示范
M = M_vals(1:160,:);
E = E_vals(1:160,:);
[m,n] = size(M);
y = sum(M .* y_moni(1:160,:), 2);   % 示例响应

% 能耗上下界（你的地图参数）
rows      = 100;
cols      = 100;
routeWidth= 2;
E1        = 1;


%% ================= GA 与 BIC 参数 =================
popSize   = 250;
maxGen    = 400;
pc        = 0.85;
pm        = 0.10;
eliteKeep = 4;
stallGen  = 100;
Lamta     = 1;      % 能耗惩罚系数（如不要可设 0）

% 候选 k 范围
kGrid = round(0.1*n):round(0.8*n);

%% ================= 数据预处理（只做一次） =================
M0 = M - mean(M,1);           % 列中心化
% E0 = E - mean(E,1);           % 列中心化
 E0 = E;
y0 = y - mean(y);             % 中心化
colScale2 = sqrt(sum(E0.^2,1)) + 1e-12;
colScale = sqrt(sum(M0.^2,1)) + 1e-12;
M0 = M0 ./ colScale;          % L2 列尺度
E0 = E0 ./ colScale2;          % L2 列尺度
%%%或者E0 = E;
y0 = y0 / max(norm(y0),1e-12); % 单位化

%% ================= BIC 选 k 主循环 =================
BIC_vec = nan(numel(kGrid),1);
BIC_e_vec = nan(numel(kGrid),1);
R2_vec  = nan(numel(kGrid),1);
bestX_each = cell(numel(kGrid),1);

for idxk = 1:numel(kGrid)
    kcard = kGrid(idxk);
    fprintf('=== k = %d ===\n', kcard);

    % ---- GA：多重启找最优 x ----
    bestFit = -inf; bestX = [];
    for rr = 1:3       % 小重启 3 次
        pop = init_population_k(popSize, n, kcard);
        fit = eval_pop_r2(pop, M0, y0, E0, Lamta);
        stall = 0;
        for gen = 1:maxGen
            mating = roulette_sus_select(pop, fit);
            off = single_point_crossover(mating, pc);
            off = repair_population_to_k(off, kcard);
            off = swap_mutation_k(off, pm);
            fit_off = eval_pop_r2(off, M0, y0, E0, Lamta);

            if eliteKeep > 0
                [~, ord] = sort(fit, 'descend');
                elites = pop(ord(1:eliteKeep), :);
                off(end-eliteKeep+1:end,:) = elites;
                fit_off(end-eliteKeep+1:end) = eval_pop_r2(elites, M0, y0, E0, Lamta);
            end

            pop = off; fit = fit_off;
            [curBest, idxB] = max(fit);
            if curBest > bestFit + 1e-12
                bestFit = curBest; bestX = pop(idxB,:);
                stall = 0;
            else
                stall = stall + 1;
            end
            if stall >= stallGen, break; end
        end
    end

    % ---- 全数据 BIC ----
    sel = find(bestX);
    X = M0(:, sel);
    beta = X \ y0;               % 最小二乘
    RSS  = sum((y0 - X*beta).^2);
    p    = numel(sel);           % 参数个数
    BIC  = m * log(RSS / m) + p * log(m);


    % 可选：能耗修正
    

 
    BIC_vec(idxk) = BIC;
    R2_vec(idxk)  = bestFit;
    bestX_each{idxk} = bestX;

    % fprintf('k=%d | BIC=%.3f | R²=%.3f \n', kcard,BIC);
    fprintf('k=%d | BIC=%.3f | R²=%.3f\n', kcard, BIC, bestFit);
end

%% ================= 结果输出 =================
% [~, idxBest] = min(BIC_vec(1:20));
[~, idxBest] = max(R2_vec);
k_star = kGrid(idxBest);
x_star = bestX_each{idxBest};

% 最终全数据 R²
s0 = M0 * x_star(:);
EQ_r2 = r2_corr(s0, y0);


fprintf('\n===== 最终 =====\n');
fprintf('最优 k = %d\n', k_star);
fprintf('全数据 R² = %.6f\n', EQ_r2);

%% ================= 画图 =================
% figure;
% plot(kGrid, BIC_vec, '-o', 'LineWidth',2); grid on;
% xlabel('k'); ylabel('BIC'); title('BIC vs group size k');

figure;
set(gcf, 'Position', [100, 100, 450, 350]); 
plot(kGrid, R2_vec, '-o', 'LineWidth',2); grid on;
xlabel('$\mathbf{k}$','FontWeight','bold','Interpreter','latex','FontSize', 14, 'FontName', 'Times New Roman'); 
ylabel('Fitness','FontWeight','bold','FontSize', 14, 'FontName', 'Times New Roman');
set(gca, 'FontWeight', 'bold', 'FontSize', 14, 'FontName', 'Times New Roman');
% 设置x轴范围从5开始
xlim([min(kGrid), max(kGrid)]);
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

function fit = eval_pop_r2(pop, M0, y0_unit, E0, Lamta)
% 适应度：r^2 = ((s0'*y0)^2) / ((s0'*s0)*(y0'*y0))
% 其中 s0 = M0*x；这里允许 y0_unit 未单位化，但建议外部单位化
[popSize, ~] = size(pop);
fit = zeros(popSize,1);
for i = 1:popSize
    x = pop(i,:)';
    if ~any(x)
        fit(i) = -1e6;
    else
        s0  = M0 * x;
        num = (s0' * y0_unit)^2;
        R2  = ((s0' * y0_unit)^2) / ( s0' * s0 + eps);
        % 如需能量惩罚，请把上面的 Lamta 项写成 Lamta*sum(E0*x)

       
        Ehat=sum(E0*x);
     
       
      fit(i)=  ((s0' * y0_unit)^2) / ( s0' * s0 + eps +  Lamta*Ehat);
        %fit(i) = num / den;
    end
end
end

function r2 = r2_corr(s, y)
    % 相关系数平方 r^2（两向量先各自去均值）
    s0 = s -mean(s); y0 = y -mean(y) ;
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
