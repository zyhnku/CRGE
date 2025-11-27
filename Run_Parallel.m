%% Run once. Just for test
% Comment it when paralleling!!!!!!!!!
% clc;
% clear;
% n = 100;
% p = 50;
% OmegaType = 2;
% EdgeType = 2;
% 
% rng(20241005);
% [X, Sigma, Omega, Edge] = Generate_Graphical(n, p, OmegaType, 'EdgeType', EdgeType);
% beta1 = inv(Sigma(2:p, 2:p)) * Sigma(2:p, 1);
% sigma1 = Sigma(1, 1) - Sigma(1, 2:p) / Sigma(2:p, 2:p) * Sigma(2:p, 1);
% errors1 = X(:,1) - X(:, 2:p) * beta1;

%% Run once. Just for test
% Comment it when paralleling!!!!!!!!!
% X_tilde = randn(n, p-1) * chol(Sigma(2:p, 2:p));
% Y_tilde = X_tilde * beta1 + randn(n, 1) * sigma1;
% 
% betaCRR = ConvolutedRankReg(X_tilde, Y_tilde);
% [betaRR, betaRR_lasso] = RankReg(X_tilde, Y_tilde);
% fprintf("beta's L2-norm is %.4f \n", sum((beta1).^2));
% fprintf("CRR's L2-loss is %.4f \n", sum((beta1' - betaCRR).^2));
% fprintf("RR's L2-loss is %.4f \n", sum((beta1' - betaRR).^2));
% fprintf("RR_lasso's L2-loss is %.4f \n", sum((beta1' - betaRR_lasso).^2));


%% Run once. Just for test
% Comment it when paralleling!!!!!!!!!

% GraphicalFunctions = Graphical_Functions;
% [OmegaCRR, EdgeCRR, timeCRR] = GraphicalFunctions.CRR(X, "verbose", true);
% [evalCRR, ~] = GraphicalFunctions.Evaluation(OmegaCRR, Omega, EdgeCRR, Edge);

%% Test RR
% [OmegaRR, EdgeRR, timeRR] = GraphicalFunctions.RR(X);
% [evalRR, ~] = GraphicalFunctions.Evaluation(OmegaRR, Omega, EdgeRR, Edge);


%% Model Setting
clc;
clear;
n = 100;
% p_seq = [25, 50, 100, 200];
p_seq = 200;
OmegaType = 4;
EdgeType_seq = 1:3;    % 1- ER random; 2- band; 3- cluster; 
% EdgeType = 1;
setting = combvec(p_seq, EdgeType_seq);
[~, num_setting] = size(setting);
metric_names = ["Max", "Spectral", "Frobenius", "AUC", "Precision", "Recall", "F1-Score", "RGA"];
num_metric = length(metric_names);

% AllRes = cell(1, num_setting);
AllResMean = table();
AllResSD = table();

%% Parallel
CoreNum = 20;
parpool(CoreNum);
simu = 50;

for tt = 1:num_setting
    p = setting(1, tt);
    EdgeType = setting(2, tt);
    ResCell = cell(1, simu);

    tstart = tic;
    parfor ns = 1:simu
        rng(20241005 + 100*ns);
        [X, Sigma, Omega, Edge] = Generate_Graphical(n, p, OmegaType, 'EdgeType', EdgeType);

        % Estimation & Evaluation
        GraphicalFunctions = Graphical_Functions;
%         [OmegaCRR, EdgeCRR, timeCRR] = GraphicalFunctions.CRR(X);
%         [evalCRR, ~] = GraphicalFunctions.Evaluation(OmegaCRR, Omega, EdgeCRR, Edge);
        [OmegaRR, EdgeRR, timeRR] = GraphicalFunctions.RR(X, ...
            'nEta', 5, 'EtaMinRatio', 0.1, 'standardize', false, ...
            'incomplete', false, 'incom_ratio', 0.6);
        [evalRR, ~] = GraphicalFunctions.Evaluation(OmegaRR, Omega, EdgeRR, Edge);
        ResCell{ns} = [evalRR, timeRR];
    end
    time = toc(tstart);

    ResMat = cell2mat(ResCell');
    ResTable = table('Size', [simu, num_metric+2], ...
        'VariableTypes', [repelem("double", num_metric+1), "string"], ...
        'VariableNames', [metric_names, "time", "Method"]);
    ResTable.Variables = [ResMat, repmat(["RR"], simu, 1)];
    ResMean = groupsummary(ResTable, "Method", "mean");
    ResSD = groupsummary(ResTable, "Method", "std");
    ResMean.n = repelem(n, 1, 1);
    ResMean.p = repelem(p, 1, 1);
    ResMean.OmegaType = repelem(OmegaType, 1, 1);
    ResMean.EdgeType = repelem(EdgeType, 1, 1);
    ResSD.n = repelem(n, 1, 1);
    ResSD.p = repelem(p, 1, 1);
    ResSD.OmegaType = repelem(OmegaType, 1, 1);
    ResSD.EdgeType = repelem(EdgeType, 1, 1);

    AllResMean = [AllResMean; ResMean];
    AllResSD = [AllResSD; ResSD];

    hours = floor(time / 3600);
    minutes = floor(mod(time, 3600) / 60);
    seconds = round(mod(time, 60));
    sprintf("%d-Cost time: %d hours, %d minutes, %d seconds.",...
        tt, hours, minutes, seconds)
end

delete(gcp);

save("p200_AllResMean_0326.mat", "AllResMean");
save("p200_AllResSD_0326.mat", "AllResSD");






%% Parallel for GPU
% CoreNum = 25;
% parpool(CoreNum);
% simu = 50;
% 
% for tt = 1:num_setting
%     p = setting(1, tt);
%     EdgeType = setting(2, tt);
%     ResCell = cell(1, simu);
% 
%     tstart = tic;
%     parfor ns = 1:simu
%         rng(20241005 + 100*ns);
%         [X, Sigma, Omega, Edge] = Generate_Graphical(n, p, OmegaType, 'EdgeType', EdgeType);
%         X = gpuArray(X);
% 
%         % Estimation & Evaluation
%         GraphicalFunctions = Graphical_Functions;
%         D = gpuDevice;
%         wait(D);
%         tStart = tic;
%         [OmegaCRR, EdgeCRR] = GraphicalFunctions.CRR(X);
%         wait(D);
%         timeCRR = toc(tStart);
%         OmegaCRR = gather(OmegaCRR);
%         EdgeCRR = gather(EdgeCRR);
%         
%         [evalCRR, ~] = GraphicalFunctions.Evaluation(OmegaCRR, Omega, EdgeCRR, Edge);
%         ResCell{ns} = [evalCRR, timeCRR];
%     end
%     time = toc(tstart);
% 
%     ResMat = cell2mat(ResCell');
%     ResTable = table('Size', [simu, num_metric+2], ...
%         'VariableTypes', [repelem("double", num_metric+1), "string"], ...
%         'VariableNames', [metric_names, "time", "Method"]);
%     ResTable.Variables = [ResMat, repmat(["CRR"], simu, 1)];
%     ResMean = groupsummary(ResTable, "Method", "mean");
%     ResSD = groupsummary(ResTable, "Method", "std");
%     ResMean.n = repelem(n, 2, 1);
%     ResMean.p = repelem(p, 2, 1);
%     ResMean.OmegaType = repelem(OmegaType, 2, 1);
%     ResMean.EdgeType = repelem(EdgeType, 2, 1);
%     ResSD.n = repelem(n, 2, 1);
%     ResSD.p = repelem(p, 2, 1);
%     ResSD.OmegaType = repelem(OmegaType, 2, 1);
%     ResSD.EdgeType = repelem(EdgeType, 2, 1);
% 
%     AllResMean = [AllResMean; ResMean];
%     AllResSD = [AllResSD; ResSD];
% 
%     hours = floor(time / 3600);
%     minutes = floor(mod(time, 3600) / 60);
%     seconds = round(mod(time, 60));
%     sprintf("%d-Cost time: %d hours, %d minutes, %d seconds.",...
%         tt, hours, minutes, seconds)
% end
% 
% delete(gcp);
% 
% save("AllResMean.mat", "AllResMean");
% save("AllResSD.mat", "AllResSD");




%% Human gene
% Dat = table2array(readtable("Gene.csv"));
% 
% 
% GraphicalFunctions = Graphical_Functions;
% [OmegaCRR, EdgeCRR, timeCRR] = GraphicalFunctions.CRR(Dat, "verbose", true, 'MaxIter', 1e3);
% [OmegaRR, EdgeRR, timeRR] = GraphicalFunctions.RR(Dat, "verbose", true);



%% test
% sum(EdgeCRR, "all")
% sum(EdgeRR, "all")


%% test gpu
% test = rand(1000, "gpuArray");
% D = gpuDevice;
% wait(D);
% tStart = tic;
% [L, U] = lu(test);
% wait(D);
% time1 = toc(tStart);


