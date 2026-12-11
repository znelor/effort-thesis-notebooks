# Shape of the cost, the long runs (minutes; all cores but two). Uses the predictors, models and helpers of cost_shape.R
# and the models it fitted (cost_shape.rds). Arguments: number of simulated data sets, number of folds within a participant.
#   1  fit grid: four ways effort can enter, each with the participants' effort slope on the difference or on the harder level
#   2  the power of the curved cost in each modality alone
#   3  participants' effort slopes per modality; a squared term in the two-weights model
#   4  one cost function for both options against separate weights, with free levels; simulation under the curved cost
#   5  prediction of held-out choices: a left-out participant, and folds within a participant
# Writes cost_shape_full.json.
DEFINITIONS_ONLY <- TRUE
source(file.path(dirname(script), "cost_shape.R"))
n_sim <- as.integer(args[1]); n_folds <- as.integer(args[2])
fast <- readRDS(file.path(dir, "cost_shape.rds")); m_lin <- choice_model()
p_hat <- fromJSON(file.path(dir, "cost_shape.json"))$power$est
started <- Sys.time(); seconds <- list()
clock <- function(part) { seconds[[part]] <<- as.numeric(difftime(Sys.time(), started, units = "secs")) - sum(unlist(seconds)) }

# ---- definitions ------------------------------------------------------------------------------------------------
# free levels: one step per level of the harder option (Hf) and of the easier option (Lf), or one cost per level
# that enters with a plus for the harder and a minus for the easier option (Cf). The lowest level is the reference.
HARD <- sort(unique(core$hard_effort_pct)); EASY <- sort(unique(core$easy_effort_pct)); LEVELS <- sort(unique(c(HARD, EASY)))
free_name <- function(kind, levels) as.vector(t(outer(sprintf("%s%g", kind, levels), c("_T", "_G"), paste0)))
FREE <- list(one = free_name("Cf", LEVELS[-1]), two = c(free_name("Hf", HARD[-1]), free_name("Lf", EASY[-1])))
free_data <- function(d) {
  for (s in c("T", "G")) {
    for (v in HARD[-1]) d[[sprintf("Hf%g_%s", v, s)]] <- (d$hard_effort_pct == v) * d[[s]]
    for (v in EASY[-1]) d[[sprintf("Lf%g_%s", v, s)]] <- (d$easy_effort_pct == v) * d[[s]]
    for (v in LEVELS[-1]) d[[sprintf("Cf%g_%s", v, s)]] <- ((d$hard_effort_pct == v) - (d$easy_effort_pct == v)) * d[[s]]
  }
  d
}
one_or_two <- function(d) lrt(fit_shape(FREE$one, "H", d = d), fit_shape(FREE$two, "H", d = d))   # d: output of free_data
test_roles <- length(intersect(HARD, EASY)) >= 2                 # the test needs levels that were offered in both roles
share <- tapply(core$hard, list(core$id, core$modality), mean)
ceiling_ids <- rownames(share)[apply(share >= .95, 1, any)]      # harder option in 95% or more of the choices of a modality
free <- free_data(core); no_ceiling <- free[!free$id %in% ceiling_ids, ]

# the power in one modality alone: the choices of that modality, one baseline, one reward slope, one effort slope
fit_modality <- function(modality, p, nAGQ = 1) {
  d <- shape_data(core, p); d <- d[d$modality == modality, ]
  glmer(hard ~ 1 + R + P + (1 | id) + (0 + R + P | id), data = d, family = binomial, control = CTRL, nAGQ = nAGQ)
}

# held-out choices. The models: form, slope and power as in fit_shape.
CV <- list(linear = list("difference", "E", 1), curved = list("power", "P", p_hat), two_weights = list("two_weights", "H", 1),
           linear_slope_hard = list("difference", "H", 1))
# The order and the size of the random draws follow the script of the thesis, so that its numbers come out again.
set.seed(2026)
NS <- 4000; ZDRAW <- matrix(rnorm(NS * 6), NS)                   # the same draws of a new participant for all models (6 columns: 4 are used)
core$fold <- NA
for (g in split(seq_len(nrow(core)), list(core$modality, core$id), drop = TRUE)) core$fold[g] <- sample(rep(seq_len(n_folds), length.out = length(g)))
y_sim <- matrix(rbinom(n_sim * nrow(core), 1, fitted(fast$curved)), nrow(core))   # choices simulated from the curved cost, one column per data set
sim_one <- function(i) { d <- free; d$hard <- y_sim[, i]; one_or_two(d)$chisq }
# a left-out participant: fit without the participant, then average the prediction over the estimated distribution of participants
new_participant <- function(key, pid) {
  sp <- CV[[key]]; te <- shape_data(core, sp[[3]]); te <- te[te$id == pid, ]
  m <- fit_shape(sp[[1]], sp[[2]], sp[[3]], core[core$id != pid, ])
  eta <- drop(as.matrix(te[, names(fixef(m))]) %*% fixef(m)); re <- matrix(0, nrow(te), NS); j <- 0
  for (S in VarCorr(m)) {                                        # draw new participants from every block of participant effects
    S <- as.matrix(S); q <- ncol(S); ev <- eigen(S, symmetric = TRUE)
    b <- ZDRAW[, j + seq_len(q), drop = FALSE] %*% t(ev$vectors %*% diag(sqrt(pmax(ev$values, 0)), q)); j <- j + q
    re <- re + as.matrix(te[, colnames(S)]) %*% t(b)
  }
  data.frame(row = te$row, p = rowMeans(plogis(eta + re)))
}
# folds within a participant: fit without the fold, predict it with the participant's own estimated effects
within_participant <- function(key, f) {
  sp <- CV[[key]]; te <- shape_data(core, sp[[3]]); te <- te[te$fold == f, ]
  m <- fit_shape(sp[[1]], sp[[2]], sp[[3]], core[core$fold != f, ])
  data.frame(row = te$row, p = as.numeric(predict(m, newdata = te, type = "response")))
}
log_loss <- function(pred) { p <- pred$p[match(core$row, pred$row)]; -mean(core$hard * log(p) + (1 - core$hard) * log(1 - p)) }

cl <- workers()
res <- list(workers = length(cl), n_participants = nlevels(core$id))

# ---- 1 fit grid, 3 slopes per modality and squared term, 4 free levels (the single fits run alongside the first power profile)
single <- list(hard_only_E = function() fit_shape("hard_only", "E"), two_weights_E = function() fit_shape("two_weights", "E"),
               squared = function() fit_shape(c(EFFORT$two_weights, "I(H^2 * T)", "I(H^2 * G)"), "H"),
               slopes = function() glmer(hard ~ 0 + T + G + R_t + R_g + H_t + H_g + L_t + L_g + (0 + T + G | id) + (0 + R + H_t + H_g | id),
                                         data = shape_data(core), family = binomial, control = CTRL))
if (test_roles) single$roles <- function() one_or_two(free)
if (test_roles && length(ceiling_ids) && nlevels(droplevels(no_ceiling$id)) >= 10) single$roles_no_ceiling <- function() one_or_two(no_ceiling)
power_E <- profile_power(cl, function(p, nAGQ) fit_shape("power", "E", p, nAGQ = nAGQ), also = single)
power_H <- profile_power(cl, function(p, nAGQ) fit_shape("power", "H", p, nAGQ = nAGQ))
also <- power_E$also
cell <- function(form, slope, m, power = NULL)
  data.frame(form = form, slope = slope, shape_info(m, n_power = as.integer(!is.null(power))), power = if (is.null(power)) NA else power$est,
             power_lo = if (is.null(power)) NA else power$lo, power_hi = if (is.null(power)) NA else power$hi)
grid <- rbind(cell("difference", "E", m_lin), cell("power", "E", power_E$model, power_E), cell("hard_only", "E", also$hard_only_E), cell("two_weights", "E", also$two_weights_E),
              cell("difference", "H", fast$linear_slope_hard), cell("power", "H", power_H$model, power_H), cell("hard_only", "H", fast$hard_only), cell("two_weights", "H", fast$two_weights))
grid$dAIC <- grid$AIC[1] - grid$AIC; grid$dBIC <- grid$BIC[1] - grid$BIC
res$grid <- grid; res$power_at_edge <- list(E = power_E$at_edge, H = power_H$at_edge)

vc <- as.data.frame(VarCorr(also$slopes))
res$slopes_per_modality <- c(lrt(fast$two_weights, also$slopes), list(correlation = vc$sdcor[which(vc$var1 == "H_t" & vc$var2 == "H_g")], singular = isSingular(also$slopes)))
res$squared_term <- lrt(fast$two_weights, also$squared)          # two weights plus the squared level of the harder option
clock("fit_grid")

# ---- 2 the power in each modality alone ----------------------------------------------------------------------------
res$power_per_modality <- lapply(c(tap = "tap", grip = "grip"), function(modality)
  profile_power(cl, function(p, nAGQ) fit_modality(modality, p, nAGQ))[c("est", "lo", "hi", "at_edge")])
clock("power_per_modality")

# ---- 4 one cost function or separate weights -------------------------------------------------------------------------
if (test_roles) {
  real <- also$roles
  res$one_function <- c(real, list(n_shared_levels = length(intersect(HARD, EASY))))
  if (!is.null(also$roles_no_ceiling)) res$one_function$without_ceiling <- c(also$roles_no_ceiling, list(n = nlevels(droplevels(no_ceiling$id))))
  if (n_sim > 0) {                                               # the same test on choices simulated from the curved cost
    sim <- unlist(clusterApplyLB(cl, seq_len(n_sim), sim_one))
    res$one_function$simulation <- list(n_sim = n_sim, chisq = sim, n_as_large = sum(sim >= real$chisq), p = (1 + sum(sim >= real$chisq)) / (n_sim + 1))
  }
}
clock("one_function")

# ---- 5 held-out choices ----------------------------------------------------------------------------------------------
jobs <- expand.grid(key = names(CV), pid = levels(core$id), stringsAsFactors = FALSE)
new <- clusterMap(cl, new_participant, jobs$key, jobs$pid, .scheduling = "dynamic")
jobs2 <- expand.grid(key = names(CV), f = seq_len(n_folds), stringsAsFactors = FALSE)
within <- clusterMap(cl, within_participant, jobs2$key, jobs2$f, .scheduling = "dynamic")
stopCluster(cl)
res$held_out <- do.call(rbind, lapply(names(CV), function(k)
  data.frame(model = k, new_participant = log_loss(do.call(rbind, new[jobs$key == k])), within_participant = log_loss(do.call(rbind, within[jobs2$key == k])))))
res$held_out_base <- -mean(core$hard * log(mean(core$hard)) + (1 - core$hard) * log(1 - mean(core$hard)))   # always the overall share
res$n_folds <- n_folds
clock("held_out")
res$seconds <- seconds
save_json(res, "cost_shape_full.json")
