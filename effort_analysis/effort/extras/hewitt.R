# Published data of Hewitt et al. (2025): the linear-cost model against the model with separate weights for the harder
# and the easier option. Run through effort/common.R by hewitt_reanalysis.py.
# Reads hewitt_trials.csv (written from effort/extras/hewitt_prepare.py), writes hewitt.json and hewitt_fitted.csv.

d <- read_set("hewitt_trials.csv"); d$session_id <- factor(d$session_id)
# effort levels in steps of 10 points of the calibrated maximum, reward difference in coins; each centred at its mean
d$H <- d$hard_effort_pct / 10; d$L <- d$easy_effort_pct / 10; d$E <- d$H - d$L; d$R <- d$extra_reward
for (v in c("H", "L", "E", "R")) d[[v]] <- d[[v]] - mean(d[[v]])

# both models: own baseline, reward slope and effort slope per participant, own baseline per session
ctrl <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 3e5))
fit <- function(effort) glmer(as.formula(paste("hard ~ R +", effort, "+ (1 | id) + (0 + R + E | id) + (1 | session_id)")),
                              data = d, family = binomial, control = ctrl)
linear <- fit("E")             # one weight: only the effort difference counts
two <- fit("H + L")            # one weight for the harder and one for the easier option

# the easier option's weight as a share of the harder option's weight, 95% CI by the delta method
b <- fixef(two); V <- as.matrix(vcov(two))[c("H", "L"), c("H", "L")]
share <- unname(-b["L"] / b["H"]); grad <- c(b["L"] / b["H"]^2, -1 / b["H"]); se <- sqrt(drop(t(grad) %*% V %*% grad))

chisq <- as.numeric(2 * (logLik(two) - logLik(linear))); df <- attr(logLik(two), "df") - attr(logLik(linear), "df")
info <- function(m) c(list(fixed = fixed(m), n_sessions = nlevels(d$session_id)), fit_info(m))
save_json(list(linear_cost = info(linear), two_weights = info(two),
               easy_share_of_hard = list(est = share, se = se, lo = share - 1.96 * se, hi = share + 1.96 * se),
               comparison = list(chisq = chisq, df = df, p = pchisq(chisq, df, lower.tail = FALSE), delta_AIC = AIC(two) - AIC(linear))),
          "hewitt.json")

d$fit_linear_cost <- fitted(linear); d$fit_two_weights <- fitted(two)
write.csv(d[, c("id", "session_id", "hard", "hard_effort_pct", "easy_effort_pct", "extra_reward", "fit_linear_cost", "fit_two_weights")],
          file.path(dir, "hewitt_fitted.csv"), row.names = FALSE)
