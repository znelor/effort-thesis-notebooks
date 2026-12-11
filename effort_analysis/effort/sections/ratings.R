# Rating model: effort rating ~ modality * effort level, all effects varying between participants (linear mixed model).
rat <- read_set("ratings.csv"); rat$modality <- tap_grip(rat$modality)
m <- lmer(rating ~ modality * level_c + (1 + modality * level_c | id), data = rat)
save_json(c(fit_info(m), list(fixed = fixed(m))), "ratings.json")
