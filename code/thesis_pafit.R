#!/usr/bin/env Rscript
# Thesis fill-in, Section 6: PAFit (R package PAFit 1.2.11) on dated
# base-to-fine-tune links. Edge direction for PAFit: from = the NEW node
# (the fine-tune derivative, created at time t), to = the chosen existing
# node (its base model). PAFit then models preferential attachment on the
# in-degree of the target, i.e. exactly "popular bases attract more new
# fine-tunes". Time stamps are the derivative's creation date (yyyy-mm-dd).
# A node enters the network at its first incident edge; base models that
# existed earlier as standalone models are only registered when first
# chosen (or when they themselves appear as a derivative). Documented here.
suppressMessages(library(PAFit))
set.seed(20261007)
cat("PAFit version:", as.character(packageVersion("PAFit")), "\n")
cat("R version:", R.version.string, "\n")

el <- read.csv("output/extensions/pafit_edgelist.csv", stringsAsFactors = FALSE)
cat("edgelist rows:", nrow(el), "\n")
# get_statistics() in PAFit 1.2.11 rejects character time stamps despite the
# docs allowing strings ("Not compatible with requested type"); use integer
# day numbers instead (days since 1970-01-01, monotone in the date).
graph <- as.matrix(data.frame(from = el$to_id,   # derivative (new node)
                              to   = el$from_id, # base (chosen node)
                              time = as.integer(as.Date(el$time))))
net <- as.PAFit_net(graph, type = "directed")
print(net)

cat("computing statistics...\n")
net_stat <- get_statistics(net)
cat("estimating (joint_estimate: alpha + fitness)...\n")
result <- joint_estimate(net, net_stat)
print(result)
s <- summary(result)
print(s)

out <- data.frame(
  quantity = c("alpha_preferential_attachment", "alpha_variance",
               "n_edges", "n_nodes"),
  value = c(result$alpha, result$var_alpha, nrow(el),
            length(unique(c(el$from_id, el$to_id))))
)
write.csv(out, "output/extensions/ext_pafit_summary.csv", row.names = FALSE)
saveRDS(result, "output/extensions/pafit_result.rds")
cat("PAFit done: alpha =", result$alpha, " var =", result$var_alpha, "\n")
