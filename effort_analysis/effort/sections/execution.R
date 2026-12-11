# The cost of a harder option split into time and intensity. The effort difference of the choice model is replaced by
# what the harder option added: dt (seconds) and di (intensity, in steps of 10 points of the calibrated value), both
# centred (execution_core.csv, written by execution.py). Each participant has an own baseline per modality and an own
# reward slope; with an own effort slope as well these models do not fit reliably.
d <- read_set("execution_core.csv")
d$T <- as.integer(d$modality == "tap"); d$G <- as.integer(d$modality == "grip")
for (x in c("R", "E", "dt", "di")) { d[[paste0(x, "_t")]] <- d[[x]] * d$T; d[[paste0(x, "_g")]] <- d[[x]] * d$G }
random <- "(0 + T + G | id) + (0 + R | id)"
fit <- function(terms) fit_choice(d, paste("hard ~ 0 + T + G + R_t + R_g +", terms), random)
m <- fit("dt_t + dt_g + di_t + di_g")                            # a price of time and of intensity per modality
common <- fit("dt + di")                                         # the same slopes in both modalities
same <- fit("E_t + E_g")                                         # the choice model with these random effects

price <- function(x, r) {                                        # coins per unit of x; delta method on the plain scale
  b <- fixef(m); V <- as.matrix(vcov(m)); k <- -b[[x]] / b[[r]]
  g <- c(-1 / b[[r]], b[[x]] / b[[r]]^2); se <- sqrt(drop(t(g) %*% V[c(x, r), c(x, r)] %*% g))
  list(est = k, lo = k - 1.96 * se, hi = k + 1.96 * se, slope = b[[x]], p = coef(summary(m))[x, 4])
}
ratio <- function(x) {                                           # price in gripping / price in tapping, on the log scale
  n <- c(paste0(x, "_g"), "R_g", paste0(x, "_t"), "R_t"); b <- fixef(m)[n]; V <- as.matrix(vcov(m))[n, n]
  if (b[1] >= 0 || b[3] >= 0 || b[2] <= 0 || b[4] <= 0) return(NULL)        # needs two positive prices
  L <- log((b[1] / b[2]) / (b[3] / b[4])); g <- c(1 / b[1], -1 / b[2], -1 / b[3], 1 / b[4]); se <- sqrt(drop(t(g) %*% V %*% g))
  list(est = exp(L), lo = exp(L - 1.96 * se), hi = exp(L + 1.96 * se), p = 2 * pnorm(-abs(L / se)))
}
lr <- anova(common, m)
save_json(c(fit_info(m), list(fixed = fixed(m),
            prices = list(tap = list(time = price("dt_t", "R_t"), intensity = price("di_t", "R_t")),
                          grip = list(time = price("dt_g", "R_g"), intensity = price("di_g", "R_g"))),
            ratio = list(time = ratio("dt"), intensity = ratio("di")),
            common = c(fit_info(common), list(fixed = fixed(common), lrt = list(chisq = lr$Chisq[2], df = lr$Df[2], p = lr$`Pr(>Chisq)`[2]))),
            same_random_effects = c(fit_info(same), cost(same)))), "execution.json")
