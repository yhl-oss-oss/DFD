function xy = rc2xy(rc, rows)
    x = rc(:,2) - 0.5;
    y = rows - rc(:,1) + 0.5;
    xy = [x, y];
end
