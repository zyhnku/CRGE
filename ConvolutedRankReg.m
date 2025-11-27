function [beta, LambdaMin, LambdaSeq, time, BetaMat] = ConvolutedRankReg(X, Y, varargin)
% Convoluted Rank Regression, a smoothed version of rank regression, with SCAD penalty and Epanechnikov kernal
% (2023 Zou Hui) Sparse Convoluted Rank Regression in High Dimensions

% parse inputs
argin = inputParser;
argin.addRequired('X', @isnumeric);
argin.addRequired('Y', @isnumeric);

[n, p] = size(X);
argin.addParameter('h', 1, @isnumeric);
argin.addParameter('LambdaSeq', [], @isnumeric);
argin.addParameter('nLambda', 5, @isnumeric);
argin.addParameter('LambdaMinRatio', 0.1, @isnumeric);
argin.addParameter('InnerLoops', 5, @isnumeric);
argin.addParameter('tol', 1e-7, @isnumeric);
argin.addParameter('MaxIter', 5e2, @isnumeric);
argin.addParameter('kappaU', 3/4, @isnumeric);
argin.addParameter('standardize', true, @islogical);
argin.addParameter('nLLA', 3, @isnumeric);
argin.parse(X, Y, varargin{:});

h = argin.Results.h;
LambdaSeq = argin.Results.LambdaSeq;
nLambda = argin.Results.nLambda;
LambdaMinRatio = argin.Results.LambdaMinRatio;
InnerLoops = argin.Results.InnerLoops;
tol = argin.Results.tol;
MaxIter = argin.Results.MaxIter;
kappaU = argin.Results.kappaU;
standardize = argin.Results.standardize;
nLLA = argin.Results.nLLA;

tStart = tic;
% Standardize
if(standardize)
    [X, ~, X_sd] = normalize(X);
    Y = normalize(Y, "center", "mean");
end

% Determine the lambda sequence
if(isempty(LambdaSeq))
    LambdaSeq = ConvolutedRank_LambdaSelect(X, Y, h, nLambda, LambdaMinRatio);
else
    nLambda = length(LambdaSeq);
end

%Compute c_k
Cn2 = nchoosek(n, 2);
Xpair = PairUp(X);
XpairMinus = Xpair(:,1:p) - Xpair(:,(p+1):(2*p));
Ypair = PairUp(Y);
YpairMinus = Ypair(:,1) - Ypair(:,2);
cSeq = sum(XpairMinus.^2, 1) / Cn2;

% Main iteration
% BetaMat = zeros(nLambda, p);
% HBICs= zeros(1, nLambda);
% for l = 1:nLambda
%     lambda = LambdaSeq(l);
%     betaInit = BetaMat(max(l-1, 1),:);    % warm start
%     for s = 1:3  % LLA for 3 times
%         betal = ConvolutedRank_ActiveSet_Iteration(X, Y, h, kappaU, lambda,...
%             betaInit, cSeq, XpairMinus, InnerLoops, tol, MaxIter);
%         betaInit = betal;
%     end % end for s
%     BetaMat(l,:) = betal;
%     nonzerol = sum(betal ~=0, 'all');
% 
%     % Compute HBIC
%     templ = sum(L_h(YpairMinus - XpairMinus*(betal'), h), 'all');
%     HBICs(l) = log(templ/Cn2) + nonzerol * log(log(n)) * log(p) / n;
% end % end for l

beta_tilde = zeros(1, p);
BetaMat = zeros(nLambda, p);
HBICs= zeros(1, nLambda);
for s = 1:nLLA
    for l = 1:nLambda
        lambda = LambdaSeq(l);
        omega = SCAD_derivative(BetaMat(l, :), lambda);
        betal = ConvolutedRank_ActiveSet_Iteration( ...
            XpairMinus, YpairMinus, Cn2, h, kappaU, omega, ...
            beta_tilde, cSeq, InnerLoops, tol, MaxIter);
        beta_tilde = betal;
        BetaMat(l, :) = betal;

        % Compute HBIC
        if s == nLLA
            nonzerol = sum(betal ~=0, 'all');
            templ = sum(L_h(YpairMinus - XpairMinus*(betal'), h), 'all');
            HBICs(l) = log(templ/Cn2) + nonzerol * log(log(n)) * log(p) / n;
        end
    end
end

% there may be multiple lambdas that match the minimum HBIC, 
% and we choose the largest lambda
HBICmin = min(HBICs);
LambdaMin = max(LambdaSeq(HBICs <= HBICmin));  
beta = BetaMat(LambdaSeq == LambdaMin, :);
beta = reshape(beta, [1, p]);

if(standardize)
    beta = beta ./ X_sd;
end

time = toc(tStart);
end



%% LLA iteration with active strategies
function beta = ConvolutedRank_ActiveSet_Iteration( ...
    XpairMinus, YpairMinus, Cn2, h, kappaU, omega, ...
    betaInit, cSeq, InnerLoops, tol, MaxIter)
p = size(XpairMinus, 2);
beta = betaInit;
DoAll = false;
Distance_vec = zeros(1, p);
DistancBeta = 1;       % the distance between betaOld and beta
IterCount = 0;         % the number of outer loop iterations
counter = 1;           % the number of inner loop iterations

while (DistancBeta > tol || ~DoAll) && IterCount < MaxIter
    % Go through all variables if converged (counter == 0) 
    % or if we have exceeded the number of inner loops
    if counter == 0 || counter > InnerLoops
        DoAll = true;
        GuessedActive = 1:p;
        counter = 1;
    else  % Go through the variables which were identified at the previous step
        GuessedActive = find(beta~=0);
        if isempty(GuessedActive)
            GuessedActive = 1:p;
            DoAll = true;
        else
            DoAll = false;
            counter = counter + 1;
        end
    end

    if DoAll == true
        IterCount = IterCount + 1;
    end

    % coordinate descent for every variable in GuessedActive
    for k = GuessedActive
        v_ij = YpairMinus - XpairMinus * beta';
%         fn = sum(L_h(v_ij, h), "all") / Cn2 + omega(k) * abs(beta(k));
        a_k = -sum(L_h_grad(v_ij, h) .* XpairMinus(:, k)) / Cn2;
        tempk = h * a_k / (2 * cSeq(k) * kappaU);
        beta_bar_k = sign(beta(k) - tempk) * max(0,...
            abs(beta(k) - tempk) - h*omega(k)/(2*cSeq(k)*kappaU));
        Distance_vec(k) = beta_bar_k - beta(k);
        beta(k) = beta_bar_k;

%         fn_new = sum(L_h(YpairMinus - (XpairMinus * beta'), h), "all") / Cn2 + omega(k) * abs(beta(k));
%         if fn_new > fn
%             question = question + 1;
%         end
    end

    DistancBeta = max((Distance_vec).^2);
%     DistancBeta = sqrt(sum((betaStar - beta).^2));
    
    % If we are working on a sub-set of predictors and have converged
    % we stop the optimization and will do a loop through all
    % predictors in the next run. Therefore we set counter = 0.
    if DistancBeta <= tol
        counter = 0; % will force a run through all groups
    end
      
end

end


%% Useful functions

% Compute the lambdas for tuning
function LambdaSeq = ConvolutedRank_LambdaSelect(X, Y, h, nLambda, LambdaMinRatio)
n = size(X, 1);
p = size(X, 2);

temp = zeros(1, p);
for i = 1:(n-1)
    for j = (i+1):n
        temp = temp + L_h_grad(Y(i)-Y(j), h) * (X(i,:)-X(j,:));
    end
end
LambdaMax = max(abs(temp)) / nchoosek(n, 2);
LambdaMin = LambdaMinRatio * LambdaMax;
LambdaSeq = exp(linspace(log(LambdaMax), log(LambdaMin), nLambda));
end


function res = PairUp(x)
n = size(x, 1);
p = size(x, 2);
i = repelem(1:n, n);
j = repmat(1:n, 1, n);
res = zeros(n^2, 2*p);
for k = 1:p
    res(:,k) = repelem(x(:,k), n);
    res(:,k+p) = repmat(x(:,k), n, 1);
end
res = res(i<j,:);
end

function res = L_h(u, h)
thre = abs(u)>h;
res = thre .* abs(u) + (1-thre) .* (3*u.^2/(4*h) - u.^4/(8*h^3) + 3*h/8);
end


function res = L_h_grad(u, h)
thre = abs(u)>h;
res = (thre) .* sign(u) + (1-thre) .* (3*u/(2*h) - u.^3/(2*h^3));
end


function res = SCAD_derivative(beta, lambda, varargin)
argin = inputParser;
argin.addRequired('beta', @isnumeric);
argin.addRequired('lambda', @isnumeric);
argin.addParameter('a', 3.7, @isnumeric);
argin.parse(beta, lambda, varargin{:});
a = argin.Results.a;
%p = length(beta);
beta = abs(beta);
res = (a*lambda-beta) / (a-1);
res(res<0) = 0;
res(res>lambda) = lambda;
end
