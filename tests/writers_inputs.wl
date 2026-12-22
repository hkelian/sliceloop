prec = 30;
gridX = SetPrecision[{1/100, 1/10, 104/100, 7}, prec];
samples = {{{ (1 + #^4) & /@ gridX, (#^2 + #^4/12) & /@ gridX }}};
vals = {{{1, 1/3}, {2/7, -3}}, {{4, 5}, {6, Pi}}};
