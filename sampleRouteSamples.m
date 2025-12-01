function [X, sampleIdx, sampleRoutes]= sampleRouteSamples(routes, n)

% 随机二分抽样函数
% 输入：
%   routes       — 1×k cell 数组，每个 routes{l} 是第 l 条路线的 [row,col] 矩阵
%   n            — 抽样次数
% 输出：
%   X            — n×k 二分矩阵，第 i 行就是第 i 次抽样的 x_i
%   sampleIdx    — n×1 cell，每个 cell 是一个向量，记录第 i 次抽样中选中的 routes 索引
%   sampleRoutes — n×1 cell，每个 cell 是一个 cell 数组，存放第 i 次抽样实际选中的那些 routes

    k = numel(routes);
    X = zeros(n, k);
    sampleIdx = cell(n, 1);
    sampleRoutes = cell(n, 1);

    for i = 1:n
        % 随机生成一个 1×k 的 0/1 向量，要求至少选中一条
        x = randi([0,1], 1, k);
        while all(x == 0)
            x = randi([0,1], 1, k);
        end
        X(i, :) = x;

        % 找到被选中的路线索引
        idx = find(x);
        sampleIdx{i} = idx;

        % 保存这些索引对应的 routes
        sampleRoutes{i} = routes(idx);
    end
end
