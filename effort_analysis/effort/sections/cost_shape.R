# Shape of the cost: is the cost linear in the effort difference? The choice model (linear cost) against
#   curved cost   each effort level is raised to a power before the difference is taken; the power comes from a grid
#   two weights   the level of the harder and the level of the easier option have separate weights
# All models keep the baselines, the reward slopes and the participant effects of the choice model; only the effort part
# and the predictor that carries the participants' effort slope change. New predictors are centred at their mean.
# The first part defines predictors, models and helpers (cost_shape_full.R reads it too), the second part is the analysis.
# Writes cost_shape.json, cost_shape_fitted.csv (fit per core choice) and cost_shape_person.csv (one row per participant).
library(parallel)

core <- load_core(); core$row <- seq_len(nrow(core))
GRID <- seq(0.5, 6, 0.25)                                        # the powers that are tried
CUT <- qchisq(.95, 1) / 2                                        # log-likelihood drop that marks the 95% limits

# P = power difference, H = level of the harder option, L = level of the easier option (all per 10 points, centred)
shape_data <- function(d, p = 1, ref = core) {
  terms <- function(x) list(P = 10 * ((x$hard_effort_pct / 100)^p - (x$easy_effort_pct / 100)^p),
                            H = x$hard_effort_pct / 10, L = x$easy_effort_pct / 10)
  a <- terms(d); mid <- lapply(terms(ref), mean)                 # the centring always comes from all core choices
  for (v in names(a)) { d[[v]] <- a[[v]] - mid[[v]]; d[[paste0(v, "_t")]] <- d[[v]] * d$T; d[[paste0(v, "_g")]] <- d[[v]] * d$G }
  d
}
EFFORT <- list(difference = c("E_t", "E_g"), power = c("P_t", "P_g"), hard_only = c("H_t", "H_g"), two_weights = c("H_t", "H_g", "L_t", "L_g"))
# form: how effort enters (a name of EFFORT or the terms themselves); slope: the predictor with the participants' effort slope
fit_shape <- function(form, slope, p = 1, d = core, nAGQ = 1) {
  terms <- if (length(form) == 1 && form %in% names(EFFORT)) EFFORT[[form]] else form
  d <- shape_data(d, p); d$id <- droplevels(d$id)
  glmer(as.formula(paste("hard ~ 0 + T + G + R_t + R_g +", paste(terms, collapse = " + "), sprintf("+ (0 + T + G | id) + (0 + R + %s | id)", slope))),
        data = d, family = binomial, control = CTRL, nAGQ = nAGQ)
}
shape_info <- function(m, n_power = 0) {                         # an estimated power counts as one more parameter
  ll <- as.numeric(logLik(m)); k <- attr(logLik(m), "df") + n_power
  list(k = k, logLik = ll, AIC = -2 * ll + 2 * k, BIC = -2 * ll + log(nobs(m)) * k, singular = isSingular(m),
       converged = is.null(m@optinfo$conv$lme4$messages))
}
lrt <- function(small, big) {                                    # likelihood-ratio test of two nested models
  chisq <- 2 * (as.numeric(logLik(big)) - as.numeric(logLik(small))); df <- attr(logLik(big), "df") - attr(logLik(small), "df")
  list(chisq = chisq, df = df, p = if (df > 0) pchisq(max(chisq, 0), df, lower.tail = FALSE) else NA)
}
delta_log <- function(m, fn) {                                   # a positive function of the fixed effects: 95% CI on the log scale
  b <- fixef(m); V <- as.matrix(vcov(m)); est <- fn(b)
  if (!is.finite(est) || est <= 0) return(list(est = est, lo = NA, hi = NA, p = NA))
  g <- sapply(seq_along(b), function(i) { e <- replace(numeric(length(b)), i, 1e-6); (log(fn(b + e)) - log(fn(b - e))) / 2e-6 })
  se <- sqrt(drop(t(g) %*% V %*% g))
  list(est = est, lo = est * exp(-1.96 * se), hi = est * exp(1.96 * se), p = 2 * pnorm(-abs(log(est) / se)))
}
workers <- function() {                                          # all cores but two, with the packages and everything defined so far
  cl <- makeCluster(max(1, detectCores() - 2, na.rm = TRUE))
  clusterCall(cl, function(paths) { .libPaths(paths); suppressPackageStartupMessages(library(lme4)); NULL }, .libPaths())
  clusterExport(cl, ls(globalenv()), envir = globalenv())
  cl
}
# The power with the highest log-likelihood on GRID and its 95% limits. fit_p(p, nAGQ) fits the model with the power p.
# A fast approximate fit (nAGQ = 0) of the whole grid says where to start; the full fits then go outwards from there
# until the limits are closed on both sides. also: further model fits (functions without arguments) to run alongside.
profile_power <- function(cl, fit_p, also = list()) {
  rough <- unlist(parLapply(cl, GRID, function(p, fit) as.numeric(logLik(fit(p, nAGQ = 0))), fit = fit_p))
  todo <- GRID[abs(GRID - GRID[which.max(rough)]) <= .5]; fits <- list(); other <- NULL
  while (length(todo)) {
    done <- clusterApplyLB(cl, c(lapply(todo, function(p) function() fit_p(p, nAGQ = 1)), also), function(f) f())
    fits[as.character(todo)] <- done[seq_along(todo)]
    if (is.null(other)) { other <- setNames(done[-seq_along(todo)], names(also)); also <- list() }
    p <- as.numeric(names(fits)); ll <- sapply(fits, logLik); inside <- p[ll >= max(ll) - CUT]
    todo <- c(if (min(inside) == min(p)) GRID[GRID < min(p) & GRID >= min(p) - .5],        # limits not closed: two more steps
              if (max(inside) == max(p)) GRID[GRID > max(p) & GRID <= max(p) + .5])
  }
  list(est = p[which.max(ll)], lo = min(inside), hi = max(inside), at_edge = any(range(GRID) %in% inside),
       profile = data.frame(p = sort(p), logLik = ll[order(p)], row.names = NULL), model = fits[[which.max(ll)]], also = other)
}

if (!exists("DEFINITIONS_ONLY")) {
  m_lin <- choice_model()
  cl <- workers()
  power <- profile_power(cl, function(p, nAGQ) fit_shape("power", "P", p, nAGQ = nAGQ),
                         also = list(two_weights = function() fit_shape("two_weights", "H"), hard_only = function() fit_shape("hard_only", "H"),
                                     linear_slope_hard = function() fit_shape("difference", "H")))
  stopCluster(cl)
  M <- c(list(linear = m_lin, curved = power$model), power$also)
  saveRDS(M[-1], file.path(dir, "cost_shape.rds"))
  models <- do.call(rbind, lapply(names(M), function(n) data.frame(model = n, shape_info(M[[n]], n_power = as.integer(n == "curved")))))
  models$dAIC <- models$AIC[1] - models$AIC; models$dBIC <- models$BIC[1] - models$BIC      # positive: fits better than the linear cost

  # two weights: 10 points on either option in coins, and the cost ratio when the difference widens equally on both sides
  two <- M$two_weights
  weights <- lapply(c(tap = "t", grip = "g"), function(s) { H <- paste0("H_", s); L <- paste0("L_", s); R <- paste0("R_", s)
    list(hard = delta_log(two, function(b) -b[[H]] / b[[R]]), easy = delta_log(two, function(b) b[[L]] / b[[R]]),
         hard_over_easy = delta_log(two, function(b) -b[[H]] / b[[L]])) })
  n <- nlevels(core$id); ratio <- function(label, r) c(list(label = label), r[c("est", "lo", "hi", "p")], list(n = n))
  ratios <- list(
    ratio(sprintf("Curved cost (power %g)", power$est), cost(M$curved, Et = "P_t", Eg = "P_g")$ratio),
    ratio("Two weights, both levels move", delta_log(two, function(b) ((b[["L_g"]] - b[["H_g"]]) / b[["R_g"]]) / ((b[["L_t"]] - b[["H_t"]]) / b[["R_t"]]))),
    ratio("Two weights, level of the harder option alone", cost(two, Et = "H_t", Eg = "H_g")$ratio),
    ratio("Level of the harder option only", cost(M$hard_only, Et = "H_t", Eg = "H_g")$ratio),
    ratio("Linear cost, participant slope on the level of the harder option", cost(M$linear_slope_hard)$ratio))

  save_json(list(power = power[c("est", "lo", "hi", "at_edge", "profile")], models = models, fixed = list(two_weights = fixed(two), curved = fixed(M$curved)),
                 tests = list(equal_weights = lrt(M$linear_slope_hard, two), easier_level_counts = lrt(M$hard_only, two)),
                 weights = weights, ratios = ratios), "cost_shape.json")

  out <- core[, c("row", "id", "modality", "easy_effort_pct", "hard_effort_pct", "extra_effort_pct", "extra_reward", "hard")]
  for (name in c("linear", "curved", "two_weights")) out[[paste0("fit_", name)]] <- fitted(M[[name]])
  write.csv(out, file.path(dir, "cost_shape_fitted.csv"), row.names = FALSE)
  # per participant: fit gain over the linear cost (log-likelihood of the own choices) and the own weight of the harder option's level
  own <- function(m) tapply(dbinom(core$hard, 1, fitted(m), log = TRUE), core$id, sum)
  u <- ranef(two)$id; b <- fixef(two); ids <- rownames(u)
  write.csv(data.frame(id = ids, gain_two_weights = as.numeric((own(two) - own(m_lin))[ids]), gain_curved = as.numeric((own(M$curved) - own(m_lin))[ids]),
                       weight_hard = mean(b[c("H_t", "H_g")]) + u$H), file.path(dir, "cost_shape_person.csv"), row.names = FALSE)
}
