function [beta, beta_lasso, lambda, time] = RankReg(X, Y, varargin)

% parse inputs
argin = inputParser;
argin.addRequired('X', @isnumeric);
argin.addRequired('Y', @isnumeric);

argin.addParameter('c', 1.01, @isnumeric);
argin.addParameter('B_Sn', 500, @isnumeric);
argin.addParameter('alpha_0', 0.05, @isnumeric);
argin.addParameter('SecondStage', true, @islogical);
argin.addParameter('EtaSeq', [], @isnumeric);
argin.addParameter('nEta', 10, @isnumeric);
argin.addParameter('EtaMinRatio', 0.1, @isnumeric);
argin.addParameter('standardize', true, @islogical);
argin.addParameter('incomplete', false, @islogical);
argin.addParameter('incom_ratio', 0.6, @isnumeric);  
argin.parse(X, Y, varargin{:});

c = argin.Results.c;
B_Sn = argin.Results.B_Sn;
alpha_0 = argin.Results.alpha_0;
SecondStage = argin.Results.SecondStage;
EtaSeq = argin.Results.EtaSeq;
nEta = argin.Results.nEta;
EtaMinRatio = argin.Results.EtaMinRatio;
standardize = argin.Results.standardize;
incomplete = argin.Results.incomplete;
incom_ratio = argin.Results.incom_ratio;
[n, p] = size(X);
Cn2 = nchoosek(n, 2);

tStart = tic;
% Standardize
if(standardize)
    [X, ~, X_sd] = normalize(X);
    Y = normalize(Y, "center", "mean");
end

% Estimate lambda
Sn_inf = zeros(1, B_Sn);
for i = 1:B_Sn
    xi = 2*randperm(n) - (n+1);
    Sn = - xi * X / Cn2;
    Sn_inf(i) = max(abs(Sn));
end
lambda = c * prctile(Sn_inf, (1-alpha_0)*100);


% First stage
beta_lasso = RR_LP(X, Y, ones(1,p)*lambda, incomplete, incom_ratio);
beta = beta_lasso;

% Second stage: SCAD
if SecondStage
    beta_0 = beta;
    Xpair = PairUp(X);
    XpairMinus = Xpair(:,1:p) - Xpair(:,(p+1):(2*p));
    Ypair = PairUp(Y);
    YpairMinus = Ypair(:,1) - Ypair(:,2);

    % Determine the eta sequence
    if(isempty(EtaSeq))
        EtaSeq = Rank_EtaSelect(X, Y, nEta, EtaMinRatio);
    else
        nEta = length(EtaSeq);
    end

    % Main iteration
    BetaMat = zeros(nEta, p);
    HBICs= zeros(1, nEta);
    for l = 1:nEta
        eta = EtaSeq(l);
        weights = SCAD_derivative(beta_0, eta);
        betal = RR_LP(X, Y, weights, incomplete, incom_ratio);
        BetaMat(l,:) = betal;
        nonzerol = sum(betal ~=0, "all");

        % Compute HBIC
        templ = sum(abs(YpairMinus - XpairMinus*(betal')), "all");
        HBICs(l) = log(templ/Cn2) + nonzerol * log(log(n)) * log(p) / n;
    end % end for l

    % there may be multiple etas that match the minimum HBIC,
    % and we choose the largest eta
    HBICmin = min(HBICs);
    etamin = max(EtaSeq(HBICs <= HBICmin));
    beta = BetaMat(EtaSeq == etamin, :);
end

if(standardize)
    beta = beta ./ X_sd;
end

time = toc(tStart);
end




%% Linear Programming
% the variables are [beta zeta xi]
function beta = RR_LP(X, Y, weights, incomplete, incom_ratio)
[n, p] = size(X);
Cn2 = nchoosek(n, 2);
weights = reshape(weights, [1, p]);
obj = [zeros(1, p), weights, ones(1, 2*Cn2)/Cn2];

mat1 = zeros(Cn2, length(obj));
rhs1 = zeros(1, Cn2);

ind = 0;
for i = 1:(n-1)
    for j = (i+1):n
        ind = ind + 1;
        mat1(ind, 1:p) = X(i,:) - X(j,:);
        mat1(ind, 2*p+ind) = 1;
        mat1(ind, 2*p+ind+Cn2) = -1;
        rhs1(ind) = Y(i) - Y(j);
    end
end

if incomplete
    incom_idx = randperm(Cn2, Cn2 * incom_ratio);
    mat1 = mat1(incom_idx,:);
    rhs1 = rhs1(incom_idx);
end

% if incomplete
%     pairs = nchoosek(1:n, 2);
%     pair_ind = randi(Cn2, [1, n*incom_ratio]);
%     for ind = 1:(n*incom_ratio)
%         ij = pairs(pair_ind(ind), :);
%         i = ij(1);
%         j = ij(2);
%         mat1(ind, 1:p) = X(i,:) - X(j,:);
%         mat1(ind, 2*p+ind) = 1;
%         mat1(ind, 2*p+ind+Cn2) = -1;
%         rhs1(ind) = Y(i) - Y(j);
%     end
% else
% end


mat2 = zeros(2*p, length(obj));
rhs2 = zeros(1, 2*p);
for j = 1:p
    mat2(j, j) = 1;
    mat2(j, p+j) = -1;
    mat2(p+j, j) = -1;
    mat2(p+j, p+j) = -1;
end
options = optimoptions('linprog','Display','none');
res = linprog(obj, mat2, rhs2, mat1, rhs1, zeros(length(obj),1), [], options);
beta = res(1:p)';
end



%% Useful functions

% Compute the etas for tuning
function EtaSeq = Rank_EtaSelect(X, Y, nEta, EtaMinRatio)
n = size(X, 1);
p = size(X, 2);

temp = zeros(1, p);
for i = 1:(n-1)
    for j = (i+1):n
        temp = temp + sign(Y(i)-Y(j)) * (X(i,:)-X(j,:));
    end
end
EtaMax = max(abs(temp)) / nchoosek(n, 2);
EtaMin = EtaMinRatio * EtaMax;
EtaSeq = exp(linspace(log(EtaMax), log(EtaMin), nEta));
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

