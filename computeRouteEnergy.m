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

