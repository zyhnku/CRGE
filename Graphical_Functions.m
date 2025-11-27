function GraphicalFunctions = Graphical_Functions
    GraphicalFunctions.CRR = @CRR_Graphical;
    GraphicalFunctions.CRR_GPU = @CRR_Graphical_GPU;
    GraphicalFunctions.RR = @RR_Graphical;
    GraphicalFunctions.Evaluation = @PrecisionMatrix_Evaluation;
    GraphicalFunctions.Recall = @Recall;
    GraphicalFunctions.Precision = @Precision;
    GraphicalFunctions.Classifier_Evaluation = @Classifier_Evaluation;
    GraphicalFunctions.predLDA = @predLDA;
end



%% CRR
function [Omega, EdgeMat, time] = CRR_Graphical(X, varargin)

% parse inputs
argin = inputParser;
argin.addRequired('X', @isnumeric);
argin.addParameter('standardize', true, @islogical);
argin.addParameter('nLambda', 5, @isnumeric);
argin.addParameter('LambdaMinRatio', 0.1, @isnumeric);
argin.addParameter('tol', 1e-7, @isnumeric);
argin.addParameter('MaxIter', 5e2, @isnumeric);
argin.addParameter('verbose', false, @islogical);
argin.parse(X, varargin{:});
standardize = argin.Results.standardize;
nLambda = argin.Results.nLambda;
LambdaMinRatio = argin.Results.LambdaMinRatio;
tol = argin.Results.tol;
MaxIter = argin.Results.MaxIter;
verbose = argin.Results.verbose;

tStart = tic;
[n, p] = size(X);
if(standardize)
    [X, ~, X_sd] = normalize(X);
end
Omega = zeros(p);
if verbose
    newline;
end

for i = 1:p
    ind_i = (1:p)~=i;
    betai = ConvolutedRankReg(X(:,ind_i), X(:,i), ...
        "nlambda", nLambda, "LambdaMinRatio", LambdaMinRatio,...
        "tol", tol, "MaxIter", MaxIter);
    sigmai = sum((X(:,i) - X(:,ind_i)*betai').^2, "all") / n;
    Omega(i, i) = 1/sigmai;
    Omega(ind_i, i) = -Omega(i, i) * betai';
    if verbose && (mod(i, 10) == 0 || i == p)
        fprintf(repmat('\b', 1, 20));
        fprintf('%.2f%%\n', i/p*100);
    end
end

if(standardize)
    Omega = diag(1./X_sd) * Omega * diag(1./X_sd);
end

Omega = Omega .* (abs(Omega) < abs(Omega')) + ...
    Omega' .* (abs(Omega) >= abs(Omega'));
EdgeMat = Omega ~= 0;
EdgeMat(logical(eye(p, p))) = 0;


time = toc(tStart);
end



%% CRR in GPU
function [Omega, EdgeMat, time] = CRR_Graphical_GPU(X, varargin)

% parse inputs
argin = inputParser;
argin.addRequired('X', @isnumeric);
argin.addParameter('standardize', true, @islogical);
argin.addParameter('nLambda', 5, @isnumeric);
argin.addParameter('LambdaMinRatio', 0.1, @isnumeric);
argin.addParameter('tol', 1e-7, @isnumeric);
argin.addParameter('MaxIter', 5e2, @isnumeric);
argin.addParameter('verbose', false, @islogical);
argin.parse(X, varargin{:});
standardize = argin.Results.standardize;
nLambda = argin.Results.nLambda;
LambdaMinRatio = argin.Results.LambdaMinRatio;
tol = argin.Results.tol;
MaxIter = argin.Results.MaxIter;
verbose = argin.Results.verbose;

tStart = tic;
if ~isgpuarray(X)
    X = gpuArray(X);
end
[n, p] = size(X);
if(standardize)
    [X, ~, X_sd] = normalize(X);
end
Omega = zeros(p, 'gpuArray');
if verbose
    newline;
end

for i = 1:p
    ind_i = (1:p)~=i;
    betai = ConvolutedRankReg_GPU(X(:,ind_i), X(:,i), ...
        "nlambda", nLambda, "LambdaMinRatio", LambdaMinRatio,...
        "tol", tol, "MaxIter", MaxIter);
    sigmai = sum((X(:,i) - X(:,ind_i)*betai').^2, "all") / n;
    Omega(i, i) = 1/sigmai;
    Omega(ind_i, i) = -Omega(i, i) * betai';
    if verbose && (mod(i, 10) == 0 || i == p)
        fprintf(repmat('\b', 1, 20));
        fprintf('%.2f%%\n', i/p*100);
    end
end

if(standardize)
    Omega = diag(1./X_sd) * Omega * diag(1./X_sd);
end

Omega = Omega .* (abs(Omega) < abs(Omega')) + ...
    Omega' .* (abs(Omega) >= abs(Omega'));
EdgeMat = Omega ~= 0;
EdgeMat(logical(eye(p, p))) = 0;


time = toc(tStart);
end



%% RR
function [Omega, EdgeMat, time] = RR_Graphical(X, varargin)

% parse inputs
argin = inputParser;
argin.addRequired('X', @isnumeric);
argin.addParameter('nEta', 10, @isnumeric);
argin.addParameter('EtaMinRatio', 0.05, @isnumeric);
argin.addParameter('standardize', true, @islogical);
argin.addParameter('verbose', false, @islogical);
argin.addParameter('incomplete', false, @islogical);
argin.addParameter('incom_ratio', 0.6, @isnumeric);  
argin.parse(X, varargin{:});

nEta = argin.Results.nEta;
EtaMinRatio = argin.Results.EtaMinRatio;
standardize = argin.Results.standardize;
verbose = argin.Results.verbose;
incomplete = argin.Results.incomplete;
incom_ratio = argin.Results.incom_ratio;

tStart = tic;
[n, p] = size(X);
if(standardize)
    [X, ~, X_sd] = normalize(X);
end
Omega = zeros(p);

for i = 1:p
    ind_i = (1:p)~=i;
    betai = RankReg(X(:,ind_i), X(:,i), ...
        'nEta', nEta, 'EtaMinRatio', EtaMinRatio, ...
        "incomplete", incomplete, "incom_ratio", incom_ratio);
    sigmai = sum((X(:,i) - X(:,ind_i)*betai').^2, "all") / n;
    Omega(i, i) = 1/sigmai;
    Omega(ind_i, i) = -Omega(i, i) * betai';
    if verbose && (mod(i, 10) == 0 || i == p)
        fprintf(repmat('\b', 1, 20));
        fprintf('%.2f%%\n', i/p*100);
    end
end

if(standardize)
    Omega = diag(1./X_sd) * Omega * diag(1./X_sd);
end

Omega = Omega' .* (abs(Omega) < abs(Omega')) + ...
    Omega .* (abs(Omega) >= abs(Omega'));
EdgeMat = Omega ~= 0;
EdgeMat(logical(eye(p, p))) = 0;


time = toc(tStart);
end


%% Evaluation
function [eval, metric_names] = PrecisionMatrix_Evaluation(mat_est, mat_true, edge_est, edge_true)
d_M = max(abs(mat_est - mat_true), [], "all");
d_S = norm(mat_est - mat_true);
d_F = norm(mat_est - mat_true, "fro");

temp1 = reshape(mat_est, 1, []);
temp2 = reshape(double(abs(mat_true) > 1e-6), 1, []);
[~,~,~,auc] = perfcurve(temp2, temp1, 1);

rec = Recall(edge_est, edge_true);
prec = Precision(edge_est, edge_true);
if rec + prec ==0
    F1_score = 0;
else
    F1_score = 2*prec*rec / (prec + rec);
end

rga = RGA(mat_est, mat_true);

eval = [d_M, d_S, d_F, auc, prec, rec, F1_score, rga];
metric_names = ["Max", "Spectral", "Frobenius", "AUC", "Precision", "Recall", "F1-Score", "RGA"];
end



function rec = Recall(edge_est, edge_true)
edge_true = logical(edge_true);
edge_est = logical(edge_est);
rec = sum(edge_true & edge_est, "all") / max(sum(edge_true, "all"), 1);
end


function prec = Precision(edge_est, edge_true)
edge_true = logical(edge_true);
edge_est = logical(edge_est);
prec = sum(edge_true & edge_est, "all") / max(sum(edge_est, "all"), 1);
end


function rga = RGA(v_est, v_true)
v_est = reshape(v_est, 1, []);
v_true = reshape(v_true, 1, []);
[~, n] = size(v_true); 

[~, I_est] = sort(v_est);
temp = sum((1:n) .* sort(v_true, "descend"));
rga = (sum((1:n) .* v_true(I_est)) - temp) / (sum((1:n) .* sort(v_true)) - temp);
end


%% Evaluation of classifying
function eval = Classifier_Evaluation(Y_est, Y_true)
%   n = length(Y_est);
  TP = sum(Y_est & Y_true);
  FP = sum(Y_est) - TP;
  TN = sum(~Y_est & ~Y_true);
  FN = sum(~Y_est) - TN;
  recall = TP / sum(Y_true);
  precision = TP / max((TP + FP), 1);
  if precision + recall == 0
      F1_score = 0;
  else
      F1_score = 2*precision*recall / (precision + recall);
  end
  specificity = TN / (TN + FP);
  sensitivity = TP / (TP + FN);
  MCC = (TP*TN - FP*FN) / sqrt((TP+FP) * (TP+FN) * (TN + FP) * (TN + FN));
  eval = [precision, recall, F1_score, specificity, sensitivity, MCC];
end


function Y_pred = predLDA(Omega, X_pred, mu0, mu1, pi0) 
    pi1 = 1 - pi0;
    delta0 = X_pred * Omega * mu0' - mu0 * Omega * mu0' + log(pi0);
    delta1 = X_pred * Omega * mu1' - mu1 * Omega * mu1' + log(pi1);
    Y_pred = delta1 >= delta0;
end






