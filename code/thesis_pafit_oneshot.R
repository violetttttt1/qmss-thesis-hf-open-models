#!/usr/bin/env Rscript
# Thesis fill-in: PAFit_oneshot (PAFit 1.2.11) — the one-snapshot estimator,
# run 2026-10-22 after the full joint_estimate proved infeasible (35 min,
# killed by a runtime restart). Same network as thesis_pafit.R: directed
# edge from the new node (fine-tune derivative) to the chosen existing node
# (its base); 177,637 finetune links, 190,128 nodes, full snapshot.
# PAFit_oneshot ignores timestamps and estimates the attachment function
# A_k (and the implied exponent alpha) from the final snapshot.
suppressMessages(library(PAFit))
OUT <- Sys.getenv("HF_PANEL_OUT", "output")  # same convention as the Python scripts
EXT <- file.path(OUT, "extensions")
set.seed(20261007)
cat("PAFit version:", as.character(packageVersion("PAFit")), "\n")
cat("R version:", R.version.string, "\n")

el <- read.csv(file.path(EXT, "pafit_edgelist.csv"), stringsAsFactors = FALSE)
cat("edgelist rows:", nrow(el), "\n")
graph <- as.matrix(data.frame(from = el$to_id, to = el$from_id,
                              time = as.integer(as.Date(el$time))))
net <- as.PAFit_net(graph, type = "directed")
print(net)

cat("running PAFit_oneshot (defaults M=10, S=5, loop=5, G=1000)...\n")
t0 <- proc.time()
result <- PAFit_oneshot(net)
cat("elapsed (s):", (proc.time() - t0)[["elapsed"]], "\n")
# Save the full result first, so a later formatting error cannot lose it
# (the 2026-10 run failed in the summary step and the RDS was never written).
saveRDS(result, file.path(EXT, "pafit_oneshot_result.rds"))
print(result)
print(summary(result))
str(result)

get_no_sd <- function(r) {
  v <- tryCatch(r$detail_result$final_result$alpha_no_sd, error = function(e) NULL)
  if (is.null(v)) NA_real_ else as.numeric(v)
}
get_no_sd_ci <- function(r) {
  v <- tryCatch(r$detail_result$final_result$regress_result_no_sd$ci, error = function(e) NULL)
  if (is.null(v)) c(NA_real_, NA_real_) else as.numeric(v)
}
ci_no_sd <- get_no_sd_ci(result)
out <- data.frame(
  quantity = c("alpha_attachment_exponent", "ci95_low", "ci95_high",
               "alpha_no_sd_variant", "alpha_no_sd_ci95_low", "alpha_no_sd_ci95_high",
               "n_edges", "n_nodes"),
  value = c(as.numeric(result$alpha), as.numeric(result$ci[1]), as.numeric(result$ci[2]),
            get_no_sd(result), ci_no_sd[1], ci_no_sd[2],
            nrow(el), length(unique(c(el$from_id, el$to_id)))))
write.csv(out, file.path(EXT, "ext_pafit_oneshot_summary.csv"), row.names = FALSE)
if (!is.null(result$A) && !is.null(result$k)) {
  write.csv(data.frame(k = result$k, A_k = result$A),
            file.path(EXT, "ext_pafit_oneshot_Ak.csv"), row.names = FALSE)
}
cat("PAFit oneshot done: alpha =", result$alpha, " CI = [", result$ci[1], ",", result$ci[2], "]\n")
