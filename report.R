#!/usr/bin/env Rscript

# German Credit default modelling - reproducible with R 4.6.1
# Usage: Rscript credit_default_model.R [optional/path/to/creditdata.csv]

options(stringsAsFactors = FALSE, repos = c(CRAN = "https://cloud.r-project.org"))
set.seed(20260816)

if (!requireNamespace("randomForest", quietly = TRUE)) {
  install.packages("randomForest")
}
stopifnot(requireNamespace("rpart", quietly = TRUE),
          requireNamespace("nnet", quietly = TRUE),
          requireNamespace("randomForest", quietly = TRUE))

args <- commandArgs(trailingOnly = TRUE)
cmd <- commandArgs(trailingOnly = FALSE)
script_arg <- sub("^--file=", "", cmd[grepl("^--file=", cmd)])
script_dir <- if (length(script_arg)) dirname(normalizePath(script_arg[1])) else getwd()
result_dir <- file.path(script_dir, "credit_results")
dir.create(result_dir, recursive = TRUE, showWarnings = FALSE)

candidate_paths <- c(if (length(args)) args[1] else character(),
                     file.path(script_dir, "creditdata.csv"),
                     "creditdata.csv")
local_path <- candidate_paths[file.exists(candidate_paths)][1]
data_source <- if (length(local_path) && !is.na(local_path)) local_path else
  "https://www.dropbox.com/s/roxpeue7p78a8lc/creditdata.csv?dl=1"
credit <- read.csv(data_source, check.names = FALSE)

expected <- c("checking", "duration", "history", "purpose", "amount", "savings",
              "employed", "instalp", "marital", "coapp", "resident", "property",
              "age", "other", "Housing", "excred", "job", "depends", "telephone",
              "foreign", "good_bad")
if (!identical(names(credit), expected)) stop("Unexpected columns in creditdata.csv")
if (nrow(credit) != 1000L) warning("Expected 1,000 rows; found ", nrow(credit))
if (anyNA(credit)) stop("Missing values detected; define an imputation policy before fitting.")

numeric_vars <- c("duration", "amount", "instalp", "resident", "age", "excred", "depends")
factor_vars <- setdiff(expected, c(numeric_vars, "good_bad"))
for (v in factor_vars) credit[[v]] <- factor(credit[[v]])
credit$good_bad <- factor(credit$good_bad, levels = c("Good", "Bad"))
if (anyNA(credit$good_bad)) stop("Outcome must contain only Good and Bad.")

clip_prob <- function(p, eps = 1e-6) pmin(pmax(as.numeric(p), eps), 1 - eps)
log_loss <- function(y, p) {
  z <- as.integer(y == "Bad"); p <- clip_prob(p)
  -mean(z * log(p) + (1 - z) * log(1 - p))
}
brier <- function(y, p) mean((as.integer(y == "Bad") - p)^2)
auc_rank <- function(y, p) {
  z <- y == "Bad"; n1 <- sum(z); n0 <- sum(!z)
  (sum(rank(p, ties.method = "average")[z]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
class_metrics <- function(y, p, threshold = 0.5, fn_cost = 5, fp_cost = 1) {
  truth <- y == "Bad"; pred <- p >= threshold
  tp <- sum(pred & truth); fp <- sum(pred & !truth)
  tn <- sum(!pred & !truth); fn <- sum(!pred & truth)
  safe <- function(a, b) if (b == 0) NA_real_ else a / b
  data.frame(threshold = threshold, accuracy = safe(tp + tn, length(y)),
             sensitivity_bad = safe(tp, tp + fn), specificity_good = safe(tn, tn + fp),
             precision_bad = safe(tp, tp + fp), f1_bad = safe(2 * tp, 2 * tp + fp + fn),
             balanced_accuracy = mean(c(safe(tp, tp + fn), safe(tn, tn + fp))),
             TP = tp, FP = fp, TN = tn, FN = fn,
             cost_per_applicant = (fn_cost * fn + fp_cost * fp) / length(y),
             stringsAsFactors = FALSE)
}
prob_metrics <- function(y, p) {
  z <- as.integer(y == "Bad"); q <- qlogis(clip_prob(p))
  cal <- suppressWarnings(glm(z ~ q, family = binomial()))
  data.frame(log_loss = log_loss(y, p), brier = brier(y, p), auc = auc_rank(y, p),
             calibration_intercept = unname(coef(cal)[1]),
             calibration_slope = unname(coef(cal)[2]))
}

# Fixed 80/20 stratified development/test split. The test set is not used in tuning.
set.seed(20260816)
test_index <- unlist(lapply(split(seq_len(nrow(credit)), credit$good_bad), function(ix) {
  sample(ix, round(0.20 * length(ix)))
}), use.names = FALSE)
test_index <- sort(test_index)
dev_index <- setdiff(seq_len(nrow(credit)), test_index)
dev <- credit[dev_index, ]
test <- credit[test_index, ]

make_folds <- function(y, k = 5, repeats = 3, seed = 20260817) {
  out <- list(); counter <- 1L
  for (r in seq_len(repeats)) {
    set.seed(seed + r)
    fold_id <- integer(length(y))
    for (lev in levels(y)) {
      ix <- which(y == lev)
      fold_id[ix] <- sample(rep(seq_len(k), length.out = length(ix)))
    }
    for (f in seq_len(k)) {
      val <- which(fold_id == f)
      out[[counter]] <- list(repeat_id = r, fold = f, train = setdiff(seq_along(y), val), val = val)
      counter <- counter + 1L
    }
  }
  out
}
folds <- make_folds(dev$good_bad)

design_all <- model.matrix(good_bad ~ ., data = credit)[, -1, drop = FALSE]
x_dev <- design_all[dev_index, , drop = FALSE]
x_test <- design_all[test_index, , drop = FALSE]

fit_predict_logistic <- function(tr, va) {
  fit <- suppressWarnings(glm(good_bad ~ ., data = dev[tr, ], family = binomial()))
  clip_prob(predict(fit, newdata = dev[va, ], type = "response"))
}
fit_predict_cart <- function(tr, va, cp, minsplit) {
  fit <- rpart::rpart(good_bad ~ ., data = dev[tr, ], method = "class",
                     control = rpart::rpart.control(cp = cp, minsplit = minsplit,
                                                   xval = 0, maxdepth = 30))
  clip_prob(predict(fit, newdata = dev[va, ], type = "prob")[, "Bad"])
}
fit_predict_rf <- function(tr, va, mtry, nodesize, seed) {
  set.seed(seed)
  fit <- randomForest::randomForest(good_bad ~ ., data = dev[tr, ], ntree = 400,
                                    mtry = mtry, nodesize = nodesize,
                                    importance = FALSE)
  clip_prob(predict(fit, newdata = dev[va, ], type = "prob")[, "Bad"])
}
fit_predict_nnet <- function(tr, va, size, decay, seed) {
  mu <- colMeans(x_dev[tr, , drop = FALSE]); s <- apply(x_dev[tr, , drop = FALSE], 2, sd)
  s[!is.finite(s) | s == 0] <- 1
  xtr <- sweep(sweep(x_dev[tr, , drop = FALSE], 2, mu, "-"), 2, s, "/")
  xva <- sweep(sweep(x_dev[va, , drop = FALSE], 2, mu, "-"), 2, s, "/")
  ytr <- nnet::class.ind(dev$good_bad[tr])
  set.seed(seed)
  fit <- nnet::nnet(xtr, ytr, size = size, decay = decay, softmax = TRUE,
                    maxit = 350, MaxNWts = 20000, trace = FALSE)
  clip_prob(predict(fit, xva, type = "raw")[, "Bad"])
}

collect_oof <- function(predictor) {
  rows <- vector("list", length(folds))
  for (i in seq_along(folds)) {
    sp <- folds[[i]]; p <- predictor(sp$train, sp$val, i)
    rows[[i]] <- data.frame(obs = sp$val, repeat_id = sp$repeat_id, fold = sp$fold,
                            truth = dev$good_bad[sp$val], probability = p)
  }
  do.call(rbind, rows)
}
average_oof <- function(x) {
  p <- tapply(x$probability, x$obs, mean)
  data.frame(obs = as.integer(names(p)), truth = dev$good_bad[as.integer(names(p))],
             probability = as.numeric(p))
}

message("Cross-validating logistic regression...")
oof_logistic <- average_oof(collect_oof(function(tr, va, i) fit_predict_logistic(tr, va)))

message("Tuning CART...")
cart_grid <- expand.grid(cp = c(0.001, 0.003, 0.005, 0.01, 0.02, 0.04),
                         minsplit = c(10, 20, 40))
cart_tuning <- vector("list", nrow(cart_grid)); cart_oof_cache <- vector("list", nrow(cart_grid))
for (g in seq_len(nrow(cart_grid))) {
  raw <- collect_oof(function(tr, va, i) fit_predict_cart(tr, va, cart_grid$cp[g], cart_grid$minsplit[g]))
  avg <- average_oof(raw); cart_oof_cache[[g]] <- avg
  cart_tuning[[g]] <- cbind(cart_grid[g, ], prob_metrics(avg$truth, avg$probability))
}
cart_tuning <- do.call(rbind, cart_tuning)
best_cart_id <- which.min(cart_tuning$log_loss); oof_cart <- cart_oof_cache[[best_cart_id]]

message("Tuning random forest...")
rf_grid <- expand.grid(mtry = c(3, 6, 10, 15), nodesize = c(1, 5, 15))
rf_tuning <- vector("list", nrow(rf_grid)); rf_oof_cache <- vector("list", nrow(rf_grid))
for (g in seq_len(nrow(rf_grid))) {
  raw <- collect_oof(function(tr, va, i) fit_predict_rf(tr, va, rf_grid$mtry[g],
                                                        rf_grid$nodesize[g], 31000 + 100*g + i))
  avg <- average_oof(raw); rf_oof_cache[[g]] <- avg
  rf_tuning[[g]] <- cbind(rf_grid[g, ], prob_metrics(avg$truth, avg$probability))
}
rf_tuning <- do.call(rbind, rf_tuning)
best_rf_id <- which.min(rf_tuning$log_loss); oof_rf <- rf_oof_cache[[best_rf_id]]

message("Tuning one-hidden-layer neural network...")
nnet_grid <- expand.grid(size = c(2, 4, 7), decay = c(0, 0.01, 0.1, 0.5))
nnet_tuning <- vector("list", nrow(nnet_grid)); nnet_oof_cache <- vector("list", nrow(nnet_grid))
for (g in seq_len(nrow(nnet_grid))) {
  raw <- collect_oof(function(tr, va, i) fit_predict_nnet(tr, va, nnet_grid$size[g],
                                                          nnet_grid$decay[g], 51000 + 100*g + i))
  avg <- average_oof(raw); nnet_oof_cache[[g]] <- avg
  nnet_tuning[[g]] <- cbind(nnet_grid[g, ], prob_metrics(avg$truth, avg$probability))
}
nnet_tuning <- do.call(rbind, nnet_tuning)
best_nnet_id <- which.min(nnet_tuning$log_loss); oof_nnet <- nnet_oof_cache[[best_nnet_id]]

oof_models <- list(Logistic = oof_logistic, CART = oof_cart,
                   RandomForest = oof_rf, NeuralNetwork = oof_nnet)
model_comparison <- do.call(rbind, lapply(names(oof_models), function(nm) {
  x <- oof_models[[nm]]
  cbind(model = nm, prob_metrics(x$truth, x$probability),
        class_metrics(x$truth, x$probability, 0.5)[, c("accuracy", "sensitivity_bad",
                                                       "specificity_good", "cost_per_applicant")])
}))
rownames(model_comparison) <- NULL
selected_name <- model_comparison$model[which.min(model_comparison$log_loss)]
selected_oof <- oof_models[[selected_name]]

# Platt calibration and cost-sensitive threshold are learned from OOF predictions only.
calibration_fit <- glm(I(truth == "Bad") ~ qlogis(clip_prob(probability)),
                       data = selected_oof, family = binomial())
calibrate <- function(p) clip_prob(predict(calibration_fit,
                                           newdata = data.frame(probability = clip_prob(p)),
                                           type = "response"))
selected_oof$calibrated <- calibrate(selected_oof$probability)
threshold_grid <- seq(0.05, 0.80, by = 0.005)
threshold_results <- do.call(rbind, lapply(threshold_grid, function(t) {
  class_metrics(selected_oof$truth, selected_oof$calibrated, t)
}))
best_threshold <- threshold_results$threshold[which.min(threshold_results$cost_per_applicant)]

message("Refitting selected model on the full development set: ", selected_name)
if (selected_name == "Logistic") {
  final_model <- suppressWarnings(glm(good_bad ~ ., data = dev, family = binomial()))
  test_raw <- clip_prob(predict(final_model, newdata = test, type = "response"))
  model_extras <- list()
} else if (selected_name == "CART") {
  pars <- cart_grid[best_cart_id, ]
  final_model <- rpart::rpart(good_bad ~ ., data = dev, method = "class",
                              control = rpart::rpart.control(cp = pars$cp, minsplit = pars$minsplit,
                                                            xval = 0, maxdepth = 30))
  test_raw <- clip_prob(predict(final_model, newdata = test, type = "prob")[, "Bad"])
  model_extras <- list(parameters = pars)
} else if (selected_name == "RandomForest") {
  pars <- rf_grid[best_rf_id, ]
  set.seed(20260820)
  final_model <- randomForest::randomForest(good_bad ~ ., data = dev, ntree = 1000,
                                            mtry = pars$mtry, nodesize = pars$nodesize,
                                            importance = TRUE)
  test_raw <- clip_prob(predict(final_model, newdata = test, type = "prob")[, "Bad"])
  imp <- randomForest::importance(final_model)
  variable_importance <- data.frame(variable = rownames(imp), imp, row.names = NULL)
  variable_importance <- variable_importance[order(variable_importance$MeanDecreaseGini,
                                                    decreasing = TRUE), ]
  write.csv(variable_importance, file.path(result_dir, "variable_importance.csv"), row.names = FALSE)
  model_extras <- list(parameters = pars)
} else {
  pars <- nnet_grid[best_nnet_id, ]
  mu <- colMeans(x_dev); s <- apply(x_dev, 2, sd); s[!is.finite(s) | s == 0] <- 1
  xtr <- sweep(sweep(x_dev, 2, mu, "-"), 2, s, "/")
  xte <- sweep(sweep(x_test, 2, mu, "-"), 2, s, "/")
  set.seed(20260820)
  final_model <- nnet::nnet(xtr, nnet::class.ind(dev$good_bad), size = pars$size,
                            decay = pars$decay, softmax = TRUE, maxit = 500,
                            MaxNWts = 20000, trace = FALSE)
  test_raw <- clip_prob(predict(final_model, xte, type = "raw")[, "Bad"])
  model_extras <- list(parameters = pars, center = mu, scale = s,
                       design_columns = colnames(x_dev))
}
test_calibrated <- calibrate(test_raw)

test_probability_metrics <- cbind(model = selected_name,
                                  prob_metrics(test$good_bad, test_calibrated))
test_classification_metrics <- rbind(
  cbind(rule = "Conventional 0.50", class_metrics(test$good_bad, test_calibrated, 0.5)),
  cbind(rule = "Cost-sensitive CV threshold", class_metrics(test$good_bad, test_calibrated,
                                                             best_threshold))
)
test_predictions <- data.frame(row_id = test_index, truth = test$good_bad,
                               raw_probability_bad = test_raw,
                               calibrated_probability_bad = test_calibrated,
                               predicted_0_50 = ifelse(test_calibrated >= 0.5, "Bad", "Good"),
                               predicted_cost_sensitive = ifelse(test_calibrated >= best_threshold,
                                                                 "Bad", "Good"))

write.csv(cart_tuning, file.path(result_dir, "cart_tuning.csv"), row.names = FALSE)
write.csv(rf_tuning, file.path(result_dir, "rf_tuning.csv"), row.names = FALSE)
write.csv(nnet_tuning, file.path(result_dir, "nnet_tuning.csv"), row.names = FALSE)
write.csv(model_comparison, file.path(result_dir, "cv_model_comparison.csv"), row.names = FALSE)
write.csv(threshold_results, file.path(result_dir, "threshold_tuning.csv"), row.names = FALSE)
write.csv(test_probability_metrics, file.path(result_dir, "test_probability_metrics.csv"), row.names = FALSE)
write.csv(test_classification_metrics, file.path(result_dir, "test_classification_metrics.csv"), row.names = FALSE)
write.csv(test_predictions, file.path(result_dir, "test_predictions.csv"), row.names = FALSE)
write.csv(data.frame(set = c("Development", "Test"), n = c(nrow(dev), nrow(test)),
                     Good = c(sum(dev$good_bad == "Good"), sum(test$good_bad == "Good")),
                     Bad = c(sum(dev$good_bad == "Bad"), sum(test$good_bad == "Bad"))),
          file.path(result_dir, "split_summary.csv"), row.names = FALSE)

model_bundle <- list(model_name = selected_name, model = final_model,
                     calibration = calibration_fit, threshold = best_threshold,
                     false_negative_cost = 5, false_positive_cost = 1,
                     factor_levels = lapply(credit[factor_vars], levels),
                     outcome_levels = levels(credit$good_bad), extras = model_extras,
                     R_version = R.version.string, seed = 20260816)
saveRDS(model_bundle, file.path(result_dir, "final_model.rds"))

# Reproducible figures (base graphics only).
png(file.path(result_dir, "figure1_data_overview.png"), width = 1800, height = 850, res = 180)
par(mfrow = c(1, 3), mar = c(4.2, 4.2, 2.5, 1))
barplot(table(credit$good_bad), col = c("#3B82F6", "#EF4444"), ylab = "Applicants",
        main = "Outcome balance", ylim = c(0, 760))
boxplot(duration ~ good_bad, data = credit, col = c("#BFDBFE", "#FECACA"),
        xlab = "Observed outcome", ylab = "Months", main = "Loan duration")
boxplot(log10(amount) ~ good_bad, data = credit, col = c("#BFDBFE", "#FECACA"),
        xlab = "Observed outcome", ylab = "log10(DM)", main = "Credit amount")
dev.off()

roc_points <- function(y, p) {
  ord <- order(p, decreasing = TRUE); z <- y[ord] == "Bad"
  data.frame(fpr = c(0, cumsum(!z) / sum(!z)), tpr = c(0, cumsum(z) / sum(z)))
}
png(file.path(result_dir, "figure2_cv_roc.png"), width = 1200, height = 1000, res = 180)
par(mar = c(4.5, 4.5, 2.2, 1))
cols <- c("#2563EB", "#F59E0B", "#DC2626", "#059669")
plot(0:1, 0:1, type = "n", xlab = "False-positive rate", ylab = "True-positive rate",
     main = "Repeated 5-fold CV discrimination", asp = 1)
abline(0, 1, lty = 3, col = "grey60")
for (i in seq_along(oof_models)) {
  rp <- roc_points(oof_models[[i]]$truth, oof_models[[i]]$probability)
  lines(rp$fpr, rp$tpr, col = cols[i], lwd = 2)
}
legend("bottomright", legend = paste0(names(oof_models), " (AUC ",
       sprintf("%.3f", model_comparison$auc), ")"), col = cols, lwd = 2, cex = 0.8, bty = "n")
dev.off()

png(file.path(result_dir, "figure3_test_performance.png"), width = 1800, height = 850, res = 180)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 2.5, 1))
rp <- roc_points(test$good_bad, test_calibrated)
plot(rp$fpr, rp$tpr, type = "l", lwd = 3, col = "#2563EB", xlim = c(0,1), ylim = c(0,1),
     xlab = "False-positive rate", ylab = "True-positive rate",
     main = paste0("Held-out ROC (AUC ", sprintf("%.3f", test_probability_metrics$auc), ")"), asp = 1)
abline(0, 1, lty = 3, col = "grey60")
bins <- cut(test_calibrated, breaks = unique(quantile(test_calibrated, probs = seq(0,1,length.out=7))),
            include.lowest = TRUE)
cal_x <- tapply(test_calibrated, bins, mean); cal_y <- tapply(test$good_bad == "Bad", bins, mean)
plot(cal_x, cal_y, pch = 19, cex = 1.4, col = "#DC2626", xlim = c(0,1), ylim = c(0,1),
     xlab = "Mean predicted default probability", ylab = "Observed default rate",
     main = "Held-out calibration", asp = 1)
abline(0, 1, lty = 2, col = "grey40"); lines(cal_x, cal_y, col = "#DC2626", lwd = 2)
dev.off()

png(file.path(result_dir, "figure4_threshold_tradeoff.png"), width = 1200, height = 850, res = 180)
par(mar = c(4.5, 4.5, 2.5, 4.5))
plot(threshold_results$threshold, threshold_results$sensitivity_bad, type = "l", lwd = 2,
     col = "#DC2626", ylim = c(0,1), xlab = "Default-probability threshold", ylab = "Rate",
     main = "OOF threshold trade-off")
lines(threshold_results$threshold, threshold_results$specificity_good, lwd = 2, col = "#2563EB")
abline(v = best_threshold, lty = 3, lwd = 2)
legend("bottomright", c("Sensitivity to Bad", "Specificity to Good", "Selected threshold"),
       col = c("#DC2626", "#2563EB", "black"), lty = c(1,1,3), lwd = 2, bty = "n")
dev.off()

capture.output(sessionInfo(), file = file.path(result_dir, "session_info.txt"))
writeLines(c(paste0("Selected model: ", selected_name),
             paste0("Selected threshold: ", sprintf("%.3f", best_threshold)),
             paste0("Results directory: ", normalizePath(result_dir))),
           file.path(result_dir, "run_summary.txt"))
message("Analysis complete. Results written to: ", normalizePath(result_dir))


