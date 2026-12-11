# Robustness of the cost ratio (gripping to tapping): choice consistency, modality order, random effects, participants at ceiling.
# Arguments: the ceiling (share of harder-option choices, for example 0.95), the number of bootstrap samples (0 = none),
# and 1 to fit the largest random-effects structure as well (slow), otherwise 0.
# Writes robustness.json and robustness_all_correlated.rds (the choice model with all random effects correlated, for participants.R).
at_ceiling <- as.numeric(args[1]); n_boot <- as.integer(args[2]); largest <- args[3] == "1"
core <- load_core(); m1 <- choice_model()
core$block <- ifelse(core$modality == sub("_first", "", core$order), 1, 2)       # 1 = the first modality of the participant
res <- list()

# Run fun over the jobs, side by side if the machine has several cores (package parallel, part of R).
side_by_side <- function(jobs, fun, export) {
  n <- min(length(jobs), parallel::detectCores() - 1)
  cl <- if (isTRUE(n > 1)) tryCatch(parallel::makeCluster(n), error = function(e) NULL)
  if (is.null(cl)) return(lapply(jobs, fun))
  on.exit(parallel::stopCluster(cl))
  lib_paths <- .libPaths()
  parallel::clusterExport(cl, "lib_paths", envir = environment()); parallel::clusterExport(cl, export, envir = globalenv())
  parallel::clusterEvalQ(cl, { .libPaths(lib_paths); library(lme4) })
  parallel::clusterApplyLB(cl, jobs, fun)
}
SHARED <- c("core", "dir", "fit_choice", "cost", "fit_info", "CTRL", "CHOICE_FIXED", "CHOICE_RANDOM")

# ---- choice consistency ---------------------------------------------------------------------------------------------
# Noise scales the reward slope and the effort slope of a modality by the same factor, so the geometric mean of the two
# slopes says how sharply offers moved choices. Ratio gripping / tapping, delta method on the log scale.
b <- fixef(m1); s <- c("R_t", "R_g", "E_t", "E_g"); V <- as.matrix(vcov(m1))[s, s]
L <- suppressWarnings(0.5 * (log(b[["R_g"]] / b[["R_t"]]) + log(b[["E_g"]] / b[["E_t"]])))
g <- 0.5 * c(-1 / b[["R_t"]], 1 / b[["R_g"]], -1 / b[["E_t"]], 1 / b[["E_g"]]); se <- sqrt(drop(t(g) %*% V %*% g))
res$slopes <- list(reward_ratio = b[["R_g"]] / b[["R_t"]], effort_ratio = b[["E_g"]] / b[["E_t"]],
                   est = exp(L), lo = exp(L - 1.96 * se), hi = exp(L + 1.96 * se), p = 2 * pnorm(-abs(L / se)))

# Repeated offers: an offer (reward difference and effort difference) has mixed answers when a participant chose both
# options across its repetitions. Share of such offers per participant and modality, gripping against tapping
# (Wilcoxon signed-rank test with the normal approximation, which every R version computes the same way).
key <- list(id = core$id, modality = core$modality, offer = paste(core$extra_reward, core$extra_effort_pct))
shown <- tapply(core$hard, key, length); chosen <- tapply(core$hard, key, sum)
mixed <- apply(ifelse(shown > 1, chosen > 0 & chosen < shown, NA), 1:2, mean, na.rm = TRUE)
share <- tapply(core$hard, key[1:2], mean)
ceiling_ids <- rownames(share)[share[, "tap"] >= at_ceiling | share[, "grip"] >= at_ceiling]
compare <- function(ids) {
  d <- mixed[rownames(mixed) %in% ids, , drop = FALSE]; d <- d[complete.cases(d), , drop = FALSE]
  test <- nrow(d) > 1 && any(d[, "grip"] != d[, "tap"])
  list(n = nrow(d), tap = mean(d[, "tap"]), grip = mean(d[, "grip"]),
       p = if (test) wilcox.test(d[, "grip"], d[, "tap"], paired = TRUE, exact = FALSE)$p.value else NA)
}
res$mixed <- list(repetitions = median(shown, na.rm = TRUE), all = compare(rownames(mixed)),
                  below_ceiling = compare(setdiff(rownames(mixed), ceiling_ids)), at_ceiling = compare(ceiling_ids))

# ---- the choice model on other participants and with other random effects ----------------------------------------------
# A participant who did one modality only (first or second modality alone) has one baseline, so the random effects are
# one baseline, one reward slope and one effort slope per participant.
ONE_MODALITY <- "(1 | id) + (0 + R + E | id)"
both_orders <- length(unique(core$order)) == 2
jobs <- list(no_slopes      = list(random = "(0 + T + G | id)"),
             all_correlated = list(random = "(0 + T + G + R + E | id)", save = "robustness_all_correlated.rds"))
if (largest) jobs$per_modality <- list(random = "(0 + T + G + R_t + R_g + E_t + E_g | id)")      # 27 parameters of the random effects
if (both_orders) jobs <- c(jobs, list(tap_first = list(rows = core$order == "tap_first"), grip_first = list(rows = core$order == "grip_first"),
                                      first_modality = list(rows = core$block == 1, random = ONE_MODALITY),
                                      second_modality = list(rows = core$block == 2, random = ONE_MODALITY)))
if (length(ceiling_ids) > 0 && length(ceiling_ids) < nlevels(core$id)) jobs$below_ceiling <- list(rows = !core$id %in% ceiling_ids)

fit_job <- function(job) {                                         # one fit: cost of effort, ratio and what the test needs
  d <- if (is.null(job$rows)) core else core[job$rows, ]
  d$id <- droplevels(d$id)
  m <- tryCatch(fit_choice(d, random_part = if (is.null(job$random)) CHOICE_RANDOM else job$random), error = function(e) NULL)
  if (is.null(m)) return(NULL)
  if (!is.null(job$save)) saveRDS(m, file.path(dir, job$save))
  c(cost(m), fit_info(m), list(df = attr(logLik(m), "df"), random = job$random))
}
fits <- setNames(side_by_side(jobs, fit_job, SHARED), names(jobs))
fits <- fits[!vapply(fits, is.null, logical(1))]

# Likelihood-ratio test of a random-effects structure against the choice model (same data, nested models).
for (n in intersect(c("no_slopes", "all_correlated", "per_modality"), names(fits))) {
  chisq <- 2 * abs(fits[[n]]$logLik - as.numeric(logLik(m1))); df <- abs(fits[[n]]$df - attr(logLik(m1), "df"))
  fits[[n]]$test <- list(chisq = chisq, df = df, p = pchisq(chisq, df, lower.tail = FALSE))
}
# Do the two modality orders differ? Ratio of the two ratios, from the two separate fits (independent groups).
if (all(c("tap_first", "grip_first") %in% names(fits))) {
  a <- fits$tap_first$ratio; o <- fits$grip_first$ratio
  d <- log(a$est) - log(o$est); se <- sqrt((log(a$est) / a$z)^2 + (log(o$est) / o$z)^2)
  res$order_difference <- list(est = exp(d), lo = exp(d - 1.96 * se), hi = exp(d + 1.96 * se), p = 2 * pnorm(-abs(d / se)))
}
res$fits <- fits
res$ceiling_participants <- length(ceiling_ids)

# ---- bootstrap of participants ---------------------------------------------------------------------------------------
# Draw participants with replacement, refit the choice model, take the ratio. Percentile interval over the samples.
if (n_boot > 0) {
  set.seed(2026)
  draws <- lapply(seq_len(n_boot), function(i) sample(levels(core$id), replace = TRUE))
  boot_ratio <- function(ids) {
    d <- do.call(rbind, lapply(seq_along(ids), function(j) { x <- core[core$id == ids[j], ]; x$id <- factor(j); x }))
    m <- tryCatch(fit_choice(d), error = function(e) NULL)
    if (is.null(m)) NA else cost(m)$ratio$est
  }
  r <- unlist(side_by_side(draws, boot_ratio, SHARED)); r <- r[is.finite(r)]
  res$bootstrap <- list(samples = n_boot, ok = length(r), median = median(r), lo = unname(quantile(r, .025)), hi = unname(quantile(r, .975)),
                        share_above_1 = mean(r > 1))
}
save_json(res, "robustness.json")
