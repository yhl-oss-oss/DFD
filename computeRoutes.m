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
