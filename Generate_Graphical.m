function [X, Sigma, Omega, Edge] = Generate_Graphical(n, p, OmegaType, varargin)
%% parse inputs
argin = inputParser;
argin.addRequired('n', @isnumeric);
argin.addRequired('p', @isnumeric);
argin.addRequired('OmegaType', @isnumeric);
% Parameters for generating graph
argin.addParameter('EdgeType', [], @isnumeric);
argin.addParameter('prob_ER', 0.05, @isnumeric);
argin.addParameter('k_Band', 3, @isnumeric);
argin.addParameter('groupsize_Cl', 20, @isnumeric);
argin.addParameter('prob_Cl', 0.2, @isnumeric);
% Parameters for generating precision matrix
argin.addParameter('rho_AR', 0.5, @isnumeric);
argin.addParameter('alpha_CondNum', 0.1, @isnumeric);
argin.addParameter('a_CondNum', 0.5, @isnumeric);
argin.addParameter('a_Banded', [0.4, 0.2, 0.2, 0.1], @isnumeric)
argin.addParameter('a_TY', 0.3, @isnumeric);
argin.addParameter('d_TY', 1.5, @isnumeric);
argin.addParameter('delta_TY', 0.1, @isnumeric);
argin.addParameter('t_df', 3, @isnumeric);
argin.parse(n, p, OmegaType, varargin{:});

EdgeType = argin.Results.EdgeType;
prob_ER = argin.Results.prob_ER;
k_Band = argin.Results.k_Band;
groupsize_Cl = argin.Results.groupsize_Cl;
prob_Cl = argin.Results.prob_Cl;
rho_AR = argin.Results.rho_AR;
alpha_CondNum = argin.Results.alpha_CondNum;
a_CondNum = argin.Results.a_CondNum;
a_Banded = argin.Results.a_Banded;
a_TY = argin.Results.a_TY;
d_TY = argin.Results.d_TY;
delta_TY = argin.Results.delta_TY;
t_df = argin.Results.t_df;


%% Generate Edge
if ~isempty(EdgeType)
    switch EdgeType
        case 1    % Edros-Renyi random graph
            Edge = zeros(p);
            Edge(logical(tril(ones(p), -1))) = binornd(1, prob_ER, nchoosek(p,2), 1);
            Edge = Edge + Edge';
        case 2    % Band graph
            Edge = ones(p);
            Edge(logical(eye(p))) = 0;
            Edge(logical(tril(ones(p), -k_Band-1))) = 0;
            Edge(logical(triu(ones(p), k_Band+1))) = 0;
        case 3    % Cluster graph
            Edge = zeros(p);
            ngroup = ceil(p/groupsize_Cl);
            groupid = repelem(1:ngroup, groupsize_Cl);
            groupid = groupid(1:p);
            for i = 1:ngroup
                ind_i = find(groupid == i);
                p_i = length(ind_i);
                mat_i = zeros(p_i);
                mat_i(logical(tril(ones(p_i), -1))) = binornd(1, prob_Cl, nchoosek(p_i,2), 1);
                mat_i = mat_i + mat_i';
                Edge(ind_i, ind_i) = mat_i;
            end
    end
end

%% Generate Omega
switch OmegaType
    case 1    % AR(1) model
        Omega = toeplitz(rho_AR.^(0:(p-1)));
    case 2    % Condition number equals p. [Second model from CLIME]
        Omega = zeros(p, p);
        lower.loc = logical(tril(ones(p, p), -1));
        Omega(lower.loc) = binornd(1, alpha_CondNum, nchoosek(p,2), 1);
        Omega = (Omega + Omega') * a_CondNum;
        d = eig(Omega);
        delta = (max(d) - p*min(d)) / (p-1);
        Omega = Omega + diag(ones(1,p)*delta);
        Omega = Omega / Omega(1, 1);
    case 3    % banded model. [5th model from Yuan & lin 2007]
        Omega = diag(ones(1,p));
        for j = 1:4
            Omega = Omega + diag(ones(1,p-j)*a_Banded(j), j);
            Omega = Omega + diag(ones(1,p-j)*a_Banded(j), -j);
        end
    case 4    % Generate precision matrix according to the Edga matrix. Details are in Graphical_RR
        A = a_TY .* Edge;
        A(logical(eye(p))) = 0;
        [~, D_A] = eig(A);
        d_min = min(diag(D_A));

        D = eye(p);
        p_half = floor(p/2);
        D((p-p_half+1):p, (p-p_half+1):p) = eye(p_half) .* d_TY;

        Omega = D * (A + eye(p) * (abs(d_min) + delta_TY)) * D;
end
Edge = Omega > 1e-6;
Edge(logical(eye(p))) = false;

%% Generate X
Sigma = inv(Omega);
X = mvnrnd(zeros(1,p), Sigma, n); 
% X = mvtrnd(Sigma, t_df, n);



end