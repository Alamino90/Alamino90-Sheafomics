library(WGCNA)
expr   <- read.csv("expression_for_wgcna.csv", row.names = 1)        # samples x genes
sft    <- pickSoftThreshold(expr, powerVector = 1:20, networkType = "unsigned")
net    <- blockwiseModules(expr, power = sft$powerEstimate, TOMType = "unsigned", minModuleSize = 10)
table(net$colors)                                                     # module sizes
