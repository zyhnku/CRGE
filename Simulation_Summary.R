library(dplyr)
rm(list = ls())

### Load RData into a new variable, 
### instead of overwriting the existing variables with the same names in the current environment
loadRData <- function(fileName) {
  load(fileName)
  mget(ls()[ls() != "fileName"])
}

### Combine RData's that includes variables with same name
CombineRData <- function(fileName.seq) {
  Dat.list <- lapply(fileName.seq, loadRData)
  do.call("rbind", Dat.list)
}


### Combine matlab results and RData results ------------------------------

##### normal distribution ------------------------
## Matlab Results
library(R.matlab)
Matlab$startServer()
matlab <- Matlab(); open(matlab)
evaluate(matlab,
         "AllResMean = load('AllResMean_0116.mat');
         AllResSD = load('AllResSD_0116.mat');")
evaluate(matlab,
         "MyMean = table2array(AllResMean.AllResMean(:,3:15));
         MySD = table2array(AllResSD.AllResSD(:,3:15));")
AllResMean = getVariable(matlab, "MyMean")
AllResSD = getVariable(matlab, "MySD")
close(matlab)
CRRResMean <- as.data.frame(AllResMean$MyMean)
CRRResSD <- as.data.frame(AllResSD$MySD)
CRRResMean <- CRRResMean |> mutate(method = "RR", .before = V1)
CRRResSD <- CRRResSD |> mutate(method = "RR", .before = V1)

## RData Result (combine matlab)
AllRes <- loadRData("GaussianX_Change_p_graph_0113.RData")


##### t distribution ------------------------

## Matlab Results
library(R.matlab)
Matlab$startServer()
matlab <- Matlab(); open(matlab)
evaluate(matlab,
         "AllRes = load('t_AllRes_0218.mat');
         AllResMean = AllRes.t_ResMean;
         AllResSD = AllRes.t_ResSD;")
evaluate(matlab,
         "MyMean = table2array(AllResMean(:,3:16));
         MySD = table2array(AllResSD(:,3:16));")
AllResMean = getVariable(matlab, "MyMean")
AllResSD = getVariable(matlab, "MySD")
close(matlab)
CRRResMean <- as.data.frame(AllResMean$MyMean)
CRRResSD <- as.data.frame(AllResSD$MySD)
CRRResMean <- CRRResMean |> mutate(method = "RR", .before = V1)
CRRResSD <- CRRResSD |> mutate(method = "RR", .before = V1)


## RData Result (combine matlab)
AllRes_t3510 <- loadRData("T_Change_p_df_0215.RData")
df.seq <- c(3, 5, 10)
AllResMean <- cbind(AllRes_t3510$AllResMean, rep(df.seq, each = nrow(AllRes_t3510$AllResMean) / length(df.seq)))
AllResSD <- cbind(AllRes_t3510$AllResSD, rep(df.seq, each = nrow(AllRes_t3510$AllResSD) / length(df.seq)))
colnames(AllResMean)[15] = "df"
colnames(AllResSD)[15] = "df"

AllRes_t7 <- loadRData("T_Change_p_df7_0215.RData")
AllResMean <- rbind(AllResMean, AllRes_t7$AllResMean)
AllResSD <- rbind(AllResSD, AllRes_t7$AllResSD)

colnames(AllResMean)[1] <- "method"
colnames(AllResSD)[1] <- "method"
colnames(CRRResMean) <- colnames(AllResMean)
colnames(CRRResSD) <- colnames(AllResSD)
AllResMean <- rbind(AllResMean, CRRResMean)
AllResSD <- rbind(AllResSD, CRRResSD)
AllResMean <- AllResMean |> 
  dplyr::select(-OmegaType) |>
  dplyr::arrange(df, p)
AllResSD <- AllResSD |> 
  dplyr::select(-OmegaType) |>
  dplyr::arrange(df, p)


### Writing into xlsx ---------------------------------------------------
library(openxlsx)

p.seq = unique(AllResMean$p)
edgetype.seq = unique(AllResMean$EdgeType)
sheet.setting = expand.grid(edgetype.seq)
sheets.id = 1:nrow(sheet.setting)
number.of.sheets = length(sheets.id)
edge.names = c("ER random", "Band", "Cluster")
metric_names = c("Max", "Spectral", "Frobenius", "AUC", "Precision", "Recall", "F1-Score", "RGA", "time")

combine_mean_and_sd = function(mean_vec, sd_vec, scientific = F){
  if (scientific) {
    mean_vec <- format(mean_vec, scientific = TRUE, digits = 5)
    sd_vec <- format(sd_vec, scientific = TRUE, digits = 5)
  } else {
    mean_vec = sprintf("%.3f", mean_vec)
    sd_vec = sprintf("%.3f", sd_vec)
  }
  
  L = length(mean_vec)
  res = rep(0, L)
  for (l in 1:L) {
    res[l] = paste0(mean_vec[l], "(", sd_vec[l], ")")
  }
  return(res)
}

AllResMeanSD <- AllResMean |> relocate(p)
for (i in 1:length(metric_names)) {
  metric_i <- metric_names[i]
  AllResMeanSD[metric_i] <- combine_mean_and_sd(unlist(AllResMean[metric_i]), unlist(AllResSD[metric_i]))
}

output = list()
for(i in 1:number.of.sheets){
  output[[i]] = AllResMeanSD[AllResMeanSD$EdgeType == i, ]
}
names(output) = edge.names
write.xlsx(output, "GCRR_0123.xlsx")


### Plot ---------------------------------------------------
library(ggplot2)

load("G:/Learning_Codes/GraphicalCRR/GCRR_0125.RData")
### 删除normal中的异常数据后，修正GRR的结果
row.idx <- which(AllResMean$method == "RR" & AllResMean$p == 200 & AllResMean$EdgeType == 3)
AllResMean[row.idx, 2:9] = c(1.73010107755102,	4.75935534489796,	17.3512563673469,	0.603416622244898,	0, 0,	0,	0.806985928571429)

PlotDat <- AllResMean 
PlotDat[PlotDat$method == "CRR", "method"] = "GCRR"
PlotDat[PlotDat$method == "RR", "method"] = "GRR"
PlotDat <- PlotDat[PlotDat$df != 3,]


p <- ggplot(PlotDat, aes(x = p, y = RGA, color = method, group = method)) +
  geom_line() +  # 添加折线
  geom_point(mapping = aes(shape = method), size = 3) + 
  # facet_wrap(~ EdgeType, 
  #            labeller = as_labeller(c(`1` = "ER random", `2` = "Band", `3` = "Cluster")),
  #            scales = "free_y") +  # 根据 type 分面
  facet_wrap(~ df, 
             scales = "free_y") +  # 根据 type 分面
  labs(x = "p", y = "RGA") +  # 添加标题和轴标签
  scale_x_continuous(breaks = c(25, 50, 100, 200), transform = "log") + 
  theme(strip.background = element_rect(color = "black", fill = "gray", linetype = "solid"),
        strip.text = element_text(size = 15),
        legend.position = "bottom",
        legend.key.size = unit(1.5, "cm"),  # 调整图例键的大小
        legend.text = element_text(size = 15),  # 调整图例文本的大小
        legend.title = element_text(size = 20),
        axis.title.y = element_text(size = 15),
        axis.title.x = element_text(size = 20),
        axis.text.x = element_text(size = 15),
        axis.text.y = element_text(size = 15)
)
p

save(AllResMean, AllResSD, p, file = "GCRR_t_0219.RData")


#Time -------------------
library(dplyr)
compare_time_methods <- c("CRR", "RR")
time_mean <- AllResMean |>
  filter(method %in% compare_time_methods) |>
  select(method, time, p, EdgeType)
time_sd <- AllResSD |>
  filter(method %in% compare_time_methods) |>
  select(method, time, p, EdgeType)


