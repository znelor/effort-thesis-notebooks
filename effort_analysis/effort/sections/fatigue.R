# Fatigue model: fatigue on the participant's own range ~ modality * position + block + modality order (linear mixed model).
fat <- read_set("fatigue.csv"); fat <- fat[!is.na(fat$own_range), ]
fat$modality <- tap_grip(fat$modality); fat$order <- factor(fat$order, levels = c("tap_first", "grip_first"))
rhs <- "modality * t_c + block + (1 + modality + t_c | id)"
if (nlevels(droplevels(fat$order)) == 2) rhs <- paste(rhs, "+ order")       # only if both modality orders were run
m <- lmer(as.formula(paste("own_range ~", rhs)), data = fat, REML = FALSE)
save_json(c(fit_info(m), list(fixed = fixed(m))), "fatigue.json")
