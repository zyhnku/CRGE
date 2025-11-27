# library(R.matlab)
library(flare)
library(huge)
library(ROCR)
library(Rcpp)
library(GCRR)
# library(Rglpk)




Process = function(ns, n, p, OmegaType, EdgeType, df,
                   run.clime = T, run.glasso = T, run.tiger = T){
  # Generate data
  set.seed(20241002 + 100*ns)
  source('Generate_Graphical.R')
  # Dat = Generate_graphic(n, p, OmegaType, EdgeType)
  Dat = Generate_graphic_t(n, p, df)
  X = Dat$X; Omega.star = Dat$Omega; Edge.star = Dat$Edge
  rm(Dat)
  
  # CRR
  res.CRR = GCRR::GraphicalCRR(X)
  OmegaCRR = res.CRR$Omega; timeCRR = res.CRR$time
  time = timeCRR
  
  eva.CRR = Precision_Evaluate(OmegaCRR, Omega.star)
  Res = unname(eva.CRR)
  methods = "CRR"
  metrics.names = names(eva.CRR)
  
  
  # RR
  # source('GRR.R')
  # res.RR = GraphicalRR(X, incomplete = T, incom_ratio = 0.75)
  # OmegaRR = res.RR$Omega; timeRR = res.RR$time
  # time = c(time, timeRR)
  # 
  # eva.RR = Precision_Evaluate(OmegaRR, Omega.star)
  # Res = cbind(Res, unname(eva.RR))
  # methods = c(methods, "RR")
  
  # Clime
  if(run.clime){
    tic = proc.time()
    obj.clime = flare::sugm(X, method = "clime", verbose = F)
    cv.clime = flare::sugm.select(obj.clime, criterion = "cv", loss = "likelihood", verbose = F)
    OmegaCLIME = cv.clime$opt.icov
    toc = proc.time() - tic
    time = c(time, unname(toc[3]))

    eva.clime = Precision_Evaluate(OmegaCLIME, Omega.star)
    Res = cbind(Res, unname(eva.clime))
    methods = c(methods, "CLIME")
  }
  
  # GLasso
  if(run.glasso){
    tic = proc.time()
    obj.glasso = huge::huge(X, method = "glasso", verbose = F)
    cv.glasso = huge::huge.select(obj.glasso, criterion = "ric", verbose = F)
    
    # OmegaGLasso = cv.glasso$opt.icov
    OmegaGLasso = huge::huge(X, method = "glasso", lambda = cv.glasso$opt.lambda, verbose = F)$icov[[1]]
    # OmegaGLasso = CVglasso(X)$Omega
    
    toc = proc.time() - tic
    time = c(time, unname(toc[3]))
    
    eva.glasso = Precision_Evaluate(OmegaGLasso, Omega.star)
    Res = cbind(Res, unname(eva.glasso))
    methods = c(methods, "GLasso")
  }
  
  # Tiger
  if(run.tiger){
    tic = proc.time()
    obj.tiger = huge::huge(X, method = "tiger", verbose = F)
    cv.tiger = huge::huge.select(obj.tiger, criterion = "ric", verbose = F)
    OmegaTiger = huge::huge(X, method = "tiger", lambda = cv.tiger$opt.lambda, verbose = F)$icov[[1]]
    toc = proc.time() - tic
    time = c(time, unname(toc[3]))
    
    eva.tiger = Precision_Evaluate(OmegaTiger, Omega.star)
    Res = cbind(Res, unname(eva.tiger))
    methods = c(methods, "Tiger")
  }
  
  
  rownames(Res) = metrics.names
  Res = as.data.frame(t(Res))
  Res$Method = methods
  Res$time = time
  
  return(Res)
}





# Test Process------------------------------------------------
# rm(list = ls())
# ns = 1
# n = 100
# p = 25
# EdgeType = 1     # 1: ER_random; 2: Band; 3: Clustered ER
# OmegaType = 3    # 1: AR; 2: Cond_Num_p; 3: With edge
# df = 3
# Process(ns, n, p, OmegaType, EdgeType, df)



#---------------------------------------------------------------------------------------------------------#
#----------------------------------------General framework of parallel-------------------------------------
#---------------------------------------------------------------------------------------------------------#

# Code to check nodes in server:
# squeue -o "%.18i %.9P %.12j %.12u %.12T %.12M %.16l %.6D %R %.6C" | awk '/node/ { sum[$9] += $10 } END { for (node in sum) { if (node ~ /^node[2-5]/) sum[node] -= 48; else if (node ~ /^node[6-8]/) sum[node] -= 64; print node, sum[node] } }'
library(doParallel)
library(foreach)
# cl_num <- detectCores()*2/3
cl_num <- 20
# cl <- makeCluster(cl_num,outfile="")
cl <- makeCluster(cl_num,outfile="",type="FORK")
registerDoParallel(cl)
simu = 100

n = 100
p.seq = c(25, 50, 100, 200)
OmegaType = 3       # 1: AR; 2: Cond_Num_p; 3: With edge
EdgeType = 1     # 1: ER_random; 2: Band; 3: Clustered ER
df.seq = 7
setting = expand.grid(p.seq, df.seq)


filename = paste("T_Change_p_df7_0215.RData",sep="")


AllRes = list()
AllResMean = list()
AllResSD = list()
for(tt in 1:nrow(setting)){
  p = setting[tt, 1]
  df = setting[tt, 2]

  tic = proc.time()
  RES0 = foreach(ns=1:simu,.packages = c("MASS", "Matrix", "mvtnorm", "Rcpp", "flare", "huge", "ROCR", "GCRR")) %dopar%
    Process(ns, n, p, OmegaType, EdgeType, df,
            run.clime = T, run.glasso = T, run.tiger = T)
  toc=proc.time()-tic

  RES0 = do.call(base::rbind,RES0)
  ResMean = aggregate(subset(RES0,select=-Method),by=list(RES0$Method),mean)
  ResSD = aggregate(subset(RES0,select=-Method),by=list(RES0$Method),sd)

  RES0$n = n
  RES0$p = p
  RES0$OmegaType = OmegaType
  RES0$EdgeType = EdgeType
  RES0$df = df
  
  ResMean$n = n
  ResMean$p = p
  ResMean$OmegaType = OmegaType
  ResMean$EdgeType = EdgeType
  ResMean$df = df
  
  ResSD$n = n
  ResSD$p = p
  ResSD$OmegaType = OmegaType
  ResSD$EdgeType = EdgeType
  ResSD$df = df
  

  AllRes[[tt]] = RES0
  AllResMean[[tt]] = ResMean
  AllResSD[[tt]] = ResSD

  total_seconds <- toc[3]
  hours <- total_seconds %/% 3600
  minutes <- (total_seconds %% 3600) %/% 60
  seconds <- round(total_seconds %% 60, digits = 3)

  print(paste(paste(tt,"Cost Time:",sep="-"), paste(hours, "hours,", minutes, "minutes, and", seconds, "seconds")))
}

stopCluster(cl)

AllResMean = do.call(base::rbind,AllResMean)
AllResSD = do.call(base::rbind,AllResSD)
save(AllRes, AllResMean, AllResSD, file=filename)


















