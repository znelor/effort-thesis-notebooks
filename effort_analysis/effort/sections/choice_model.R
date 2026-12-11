# Choice model: harder option chosen ~ baseline, reward slope and effort slope per modality (logistic mixed model).
# Writes choice_model.json, choice_model.rds (the fitted model, for later scripts), choice_person.csv, choice_fitted.csv.
core <- load_core()
m <- fit_choice(core)
saveRDS(m, file.path(dir, "choice_model.rds"))
save_json(c(fit_info(m), list(fixed = fixed(m)), cost(m),
            list(difference = list(baseline = contrast(m, "G", "T"), reward = contrast(m, "R_g", "R_t"), effort = contrast(m, "E_g", "E_t")),
                 random = as.data.frame(VarCorr(m)),
                 software = list(R = R.version.string, lme4 = as.character(packageVersion("lme4")), lmerTest = as.character(packageVersion("lmerTest"))))),
          "choice_model.json")

u <- ranef(m)$id; b <- fixef(m)                                  # each participant: fixed effect plus own deviation
write.csv(data.frame(id = rownames(u), base_tap = b[["T"]] + u$T, base_grip = b[["G"]] + u$G,
                     R_tap = b[["R_t"]] + u$R, R_grip = b[["R_g"]] + u$R, E_tap = b[["E_t"]] + u$E, E_grip = b[["E_g"]] + u$E),
          file.path(dir, "choice_person.csv"), row.names = FALSE)
core$fit <- fitted(m)
write.csv(core[, c("id", "modality", "extra_reward", "extra_effort_pct", "hard", "fit")], file.path(dir, "choice_fitted.csv"), row.names = FALSE)
