# Effort ratings beyond the rating model.
# 1. Gripping minus tapping at every effort level, from the rating model (Satterthwaite df, Holm over the levels).
# 2. With the argument "felt": the choice model with effort in each participant's own rating units. The effort
#    difference of an offer is multiplied by the participant's rating slope in that modality (felt_effort.csv, written
#    by ratings_checks.py: one row per participant and modality, only participants with a positive slope in both).
rat <- read_set("ratings.csv"); rat$modality <- tap_grip(rat$modality)
m <- lmer(rating ~ modality * level_c + (1 + modality * level_c | id), data = rat)
lv <- sort(unique(rat$level_c))
ph <- contest(m, cbind(0, 1, 0, lv), joint = FALSE)              # coefficients: intercept, grip, level, grip:level
res <- list(per_level = data.frame(level = sort(unique(rat$level)), est = ph$Estimate, se = ph$`Std. Error`, df = ph$df,
                                   t = ph$`t value`, p = ph$`Pr(>|t|)`, p_holm = p.adjust(ph$`Pr(>|t|)`, "holm")))

if ("felt" %in% args) {
  d <- merge(load_core(), read_set("felt_effort.csv"), by = c("id", "modality")); d$id <- droplevels(d$id)
  d$Ef <- d$slope * d$extra_effort_pct / 100                     # effort difference in 10 rating points
  d$Ef <- d$Ef - mean(d$Ef); d$Ef_t <- d$Ef * d$T; d$Ef_g <- d$Ef * d$G
  felt <- fit_choice(d, "hard ~ 0 + T + G + R_t + R_g + Ef_t + Ef_g", "(0 + T + G | id) + (0 + R + Ef | id)")
  same <- nlevels(d$id) == nlevels(choice_model()@flist$id)      # nobody left out: the choice model is fitted already
  ref <- if (same) choice_model() else fit_choice(d)
  res$felt_effort <- c(fit_info(felt), list(fixed = fixed(felt)), cost(felt, Et = "Ef_t", Eg = "Ef_g"),
                       list(AIC_choice_model = AIC(ref), dAIC = AIC(ref) - AIC(felt)))
}
save_json(res, "ratings_checks.json")
