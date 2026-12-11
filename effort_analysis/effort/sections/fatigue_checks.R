# Fatigue and choices: the choice model with the fatigue tertile of each choice and its interaction with the modality.
# fatigue_choice.csv (written by fatigue_checks.py) holds, per core choice, the tertile (1 to 3) of the last fatigue
# rating before the choice, within participant and modality, and the number of the choice within the modality.
# T_mid, T_high, G_mid, G_high: change in log-odds against the low tertile. Second model: plus the trial number.
d <- merge(load_core(), read_set("fatigue_choice.csv"), by = c("id", "modality", "overall_ordinal")); d$id <- droplevels(d$id)
for (s in c("T", "G")) {
  d[[paste0(s, "_mid")]] <- d[[s]] * (d$tertile == 2); d[[paste0(s, "_high")]] <- d[[s]] * (d$tertile == 3)
}
d$trial_c <- (d$trial_no - mean(d$trial_no)) / 10; d$N_t <- d$trial_c * d$T; d$N_g <- d$trial_c * d$G
tertiles <- paste(CHOICE_FIXED, "+ T_mid + T_high + G_mid + G_high")
report <- function(m) c(fit_info(m), list(fixed = fixed(m)), cost(m), list(
  high_vs_middle = list(tap = contrast(m, "T_high", "T_mid"), grip = contrast(m, "G_high", "G_mid")),
  grip_minus_tap = list(middle = contrast(m, "G_mid", "T_mid"), high = contrast(m, "G_high", "T_high"))))
save_json(list(tertiles = report(fit_choice(d, tertiles)),
               with_trial_number = report(fit_choice(d, paste(tertiles, "+ N_t + N_g")))), "fatigue_checks.json")
