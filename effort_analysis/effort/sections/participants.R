# Cost of effort per participant, and participant measures added to the choice model.
# Argument: 1 = also test the participant measures (one fit per measure, slow), 0 = not.
# Reads participant_measures.csv (id and one column per measure, written by participants.py).
# Writes participants.json and participants_k.csv (k per participant and modality).
test_measures <- args[1] == "1"
core <- load_core()

# ---- cost of effort per participant ------------------------------------------------------------------------------------
# Every effect varies per modality and participant, without correlations (with correlations this model is often singular).
# A participant's k in a modality counts when the own reward slope is positive and the own effort slope negative.
m <- fit_choice(core, random_part = "(0 + T + G + R_t + R_g + E_t + E_g || id)")
own <- coef(m)$id
write.csv(data.frame(id = rownames(own), k_tap = -own$E_t / own$R_t, k_grip = -own$E_g / own$R_g,
                     valid_tap = own$R_t > 0 & own$E_t < 0, valid_grip = own$R_g > 0 & own$E_g < 0),
          file.path(dir, "participants_k.csv"), row.names = FALSE)
res <- c(cost(m), fit_info(m))

# ---- participant measures added to the choice model ----------------------------------------------------------------------
# One model per measure: the choice model with all random effects correlated, plus the measure (standardised) on the
# baseline and on the effort slope of each modality (4 terms). Likelihood-ratio test against the model without the measure.
# The ratio of such a model holds for a participant with the mean of the measure.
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
if (test_measures) {
  measures <- read.csv(file.path(dir, "participant_measures.csv"), check.names = FALSE)
  ALL <- "(0 + T + G + R + E | id)"
  saved <- file.path(dir, "robustness_all_correlated.rds")                     # written by robustness.R
  reference <- if (file.exists(saved)) readRDS(saved) else fit_choice(core, random_part = ALL)
  reference_ll <- as.numeric(logLik(reference))
  test_measure <- function(name) {
    v <- measures[[name]]; z <- (v - mean(v, na.rm = TRUE)) / sd(v, na.rm = TRUE)
    d <- core; d$z <- z[match(d$id, measures$id)]
    d <- d[!is.na(d$z), ]; d$id <- droplevels(d$id)
    m <- tryCatch(fit_choice(d, fixed_part = paste(CHOICE_FIXED, "+ z:T + z:G + z:E_t + z:E_g"), random_part = ALL), error = function(e) NULL)
    if (is.null(m)) return(NULL)
    # participants without the measure are left out; the model without the measure is then fitted to the same participants
    ll0 <- if (nlevels(d$id) < nlevels(core$id)) as.numeric(logLik(fit_choice(d, random_part = ALL))) else reference_ll
    chisq <- max(0, 2 * (as.numeric(logLik(m)) - ll0))
    c(cost(m), fit_info(m), list(name = name, test = list(chisq = chisq, df = 4, p = pchisq(chisq, 4, lower.tail = FALSE))))
  }
  fits <- side_by_side(as.list(setdiff(names(measures), "id")), test_measure,
                       c("core", "measures", "ALL", "reference_ll", "fit_choice", "cost", "fit_info", "CTRL", "CHOICE_FIXED"))
  res$measures <- fits[!vapply(fits, is.null, logical(1))]
}
save_json(res, "participants.json")
