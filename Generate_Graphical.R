library(MASS)
library(Matrix)
library(mvtnorm)

#-------------------------------------Generate edge matrix---------------------------------------------------
#  Input:
#     p      ------ dimension
#  Output:
#     Edge   ------ edge matrix
#-----------------------------------------------------------------------------------------------------------#


# Edros-Renyi random graph: each pair of nodes is connected with prob. independently
ER_graph = function(p, prob = 0.05){
  Edge = matrix(0, p, p)
  Edge[lower.tri(Edge)] = rbinom(choose(p, 2), 1, prob)
  Edge = Edge + t(Edge)
  return(Edge)
}


# Band graph
Band_graph = function(p, k=3){
  Edge = matrix(1, p, p)
  diag(Edge) = 0
  return(as.matrix(band(Edge, -k, k)))
}


# Cluster graph
Cluster_graph = function(p, group.size = 20, prob = 0.2){
  n.group = ceiling(p/group.size)
  group.ind = rep(1:n.group, each = group.size)[1:p]
  Edge = matrix(0, p, p)
  for(j in 1:n.group){
    ind.j = which(group.ind == j)
    Edge[ind.j, ind.j] = ER_graph(length(ind.j), prob)
  }
  Edge
}



#----------------------------------Generate precision matrix--------------------------------------------------
#  Input:
#     p      ------ dimension
#     Edge    ------ edge matrix
#  Output:
#     Omega   ------ precision matrix
#-----------------------------------------------------------------------------------------------------------#


# generate AR precision matrix
AR_prec = function(p, rho = 0.5){
  return(toeplitz(rho^(0:(p-1))))
}


# Second model from CLIME: conditional number equals p
Cond_Num_p_prec = function(p, alpha = 0.1, a = 0.5){
  Omega = matrix(0, p, p)
  Omega[lower.tri(Omega)] = rbinom(choose(p,2), 1, alpha)
  Omega = (Omega + t(Omega)) * a 
  eigenval = eigen(Omega, only.values = T)$values
  delta = (eigenval[1] - p*eigenval[p]) / (p-1)
  Omega = Omega + diag(delta, p)
  Omega = Omega / Omega[1,1]
  Omega
}


# Generate precision matrix according to the Edge matrix
# Details are in Graphical_RR
TY_prec = function(Edge, a = 0.3, d = 1.5, delta = 0.2){
  p = ncol(Edge)
  A = a * Edge
  diag(A) = 0
  eig.min = eigen(A, symmetric = T, only.values = T)$values[p]
  
  D = diag(1, p)
  p.half = floor(p/2)
  D[(p-p.half+1):p, (p-p.half+1):p] = diag(d, p.half)
  
  Omega = D %*% (A + (abs(eig.min) + delta) * diag(1, p)) %*% D
  Omega
}



Generate_graphic = function(n, p, OmegaType, EdgeType = 1){
  Edge = switch(EdgeType,
                ER_graph(p, prob = 0.05),
                Band_graph(p, k = 3),
                Cluster_graph(p, group.size = 20, prob = 0.2))
  
  Omega = switch(OmegaType,
                 AR_prec(p, rho = 0.5),
                 Cond_Num_p_prec(p, alpha = 0.1, a = 0.5),
                 TY_prec(Edge, a = 0.3, d = 1.5, delta = 0.1))
  
  Edge = Omega != 0
  diag(Edge) = 0
  
  Sigma = solve(Omega)
  X = rmvnorm(n, sigma = Sigma)
  return(list(X = X, Sigma = Sigma, Omega = Omega, Edge = Edge))
}

Generate_graphic_t = function(n, p, df = 3){
  Edge = ER_graph(p, prob = 0.05)
  Omega = TY_prec(Edge, a = 0.3, d = 1.5, delta = 0.1)
  Sigma = solve(Omega)
  
  X = rmvt(n, sigma = Sigma, df = df)
  return(list(X = X, Sigma = Sigma, Omega = Omega, Edge = Edge))
}



#----------------------------------Evaluate Estimated Matrix-------------------------------------------------
#  Input:
#     mat.est  ------ estimated matrix
#     mat.true  ------ true matrix
#  Output:
#     res
#-----------------------------------------------------------------------------------------------------------#
Precision_Evaluate = function(mat.est, mat.true){
  dmat = mat.est - mat.true
  d_M = norm(dmat, "M")
  d_S = norm(dmat, "2")
  d_F = norm(dmat, "F")
  
  pred <- prediction(abs(as.vector(mat.est)), abs(as.vector(mat.true)) > 1e-6)
  auc <- unlist(performance(pred, measure = "auc")@y.values)
  
  edge.est = (mat.est !=0); diag(edge.est) = 0
  edge.true = (mat.true != 0); diag(edge.true) = 0
  supp.est = which(abs(as.vector(edge.est)) > 1e-6)
  supp.true = which(abs(as.vector(edge.true)) > 1e-6)
  rec = length(intersect(supp.true, supp.est))/length(supp.true)
  prec = length(intersect(supp.true, supp.est))/max(length(supp.est),1)
  F1.score = ifelse(prec + rec == 0, 0, 2*prec*rec / (prec + rec))
  rga = RGA(mat.est, mat.true)
  
  
  res = c(d_M, d_S, d_F, auc, prec, rec, F1.score, rga)
  names(res) = c("Max", "Spectral", "Frobenius", "AUC", "Precision", "Recall", "F1-Score", "RGA")
  return(res)
}


RGA = function(v.est, v.true){
  v.est = as.vector(v.est); v.true = as.vector(v.true)
  n = length(v.est)
  
  order.est = order(v.est)
  temp = sum(c(1:n) * sort(v.true, decreasing = T))
  res = (sum(c(1:n) * v.true[order.est]) - temp) / (sum(c(1:n) * sort(v.true)) - temp)
  res
}



# Test Code ---------------------------------------------------------------
# 
# # Test generation
# if (interactive()) {
#   n <- 100
#   p <- 50
#   EdgeType <- 2
#   Edge <- switch(EdgeType,
#                  ER_graph(p, prob = 0.05),
#                  Band_graph(p, k = 3),
#                  Cluster_graph(p, group.size = 20, prob = 0.2))
#   
#   A <- Edge * 0.3
#   eig_val <- eigen(A, symmetric = T, only.values = T)$values
#   min_eig <- eig_val[p]
#   cond_num <- eig_val[1] / eig_val[p]
#   
#   Omega <- TY_prec(Edge, a = 0.3, d = 1.5, delta = 0.1)
#   eig_val <- eigen(Omega, symmetric = T, only.values = T)$values
#   min_eig <- eig_val[p]
#   cond_num <- eig_val[1] / eig_val[p]
#   Omega_diag <- diag(diag(Omega)^(-1/2))
#   Omega_standard <- Omega_diag %*% Omega %*% Omega_diag
#   Omega_standard[1,]
#   Omega_standard[p/2+1,]
# }
# 
# # Summary AllRes
# if (interactive()) {
#   library(tidyverse)
#   AllResMean_tidy <- as.tibble(AllResMean) |>
#     rename(Method = Group.1)
#   AllResMean_tidy |>
#     filter(EdgeType == 3) |>
#     select(Method:RGA)
# }
