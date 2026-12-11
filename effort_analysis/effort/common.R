# Shared start of every R script of the analysis. The Python code calls
#     Rscript common.R sections/<script>.R <folder> [more arguments]
# This file loads the packages, defines the helpers below and then runs the script. In the script, `dir` is the folder
# with the model data sets (core.csv, ratings.csv, fatigue.csv, written by effort/data.py) and `args` the further arguments.
# A script writes its numbers with save_json(res, "<name>.json") into the same folder.

lib <- file.path(Sys.getenv("USERPROFILE"), "R", "lib")          # a personal package folder, if there is one
if (dir.exists(lib)) .libPaths(c(lib, .libPaths()))
need <- c("lme4", "lmerTest", "jsonlite")
miss <- need[!vapply(need, requireNamespace, logical(1), quietly = TRUE)]
if (length(miss)) stop("R packages missing. In R, run:  install.packages(c(", paste0('"', miss, '"', collapse = ", "), "))", call. = FALSE)
suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(jsonlite) })

.a <- commandArgs(trailingOnly = TRUE)
script <- .a[1]; dir <- .a[2]; args <- .a[-(1:2)]

tap_grip <- function(x) factor(x, levels = c("tap", "grip"))
fixed <- function(m) {                                           # estimate, 95% CI, test statistic and p per fixed effect
  s <- summary(m)$coefficients
  data.frame(term = rownames(s), est = s[, 1], se = s[, 2], lo = s[, 1] - 1.96 * s[, 2], hi = s[, 1] + 1.96 * s[, 2],
             stat = s[, ncol(s) - 1], p = s[, ncol(s)], row.names = NULL)
}
fit_info <- function(m) list(n_participants = nlevels(m@flist$id), n_rows = nobs(m), singular = isSingular(m),
                             converged = is.null(m@optinfo$conv$lme4$messages), logLik = as.numeric(logLik(m)), AIC = AIC(m), BIC = BIC(m))
save_json <- function(res, name) writeLines(toJSON(res, auto_unbox = TRUE, digits = NA, pretty = TRUE, na = "null"), file.path(dir, name))
read_set <- function(name) { d <- read.csv(file.path(dir, name)); d$id <- factor(d$id); d }

# ---- the choice model -------------------------------------------------------------------------------------------
# One baseline (T, G), one reward slope (R_t, R_g) and one effort slope (E_t, E_g) per modality. Each participant has
# an own baseline per modality and an own reward slope and effort slope. R and E are centred (see data.py).
CTRL <- glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
CHOICE_FIXED <- "hard ~ 0 + T + G + R_t + R_g + E_t + E_g"
CHOICE_RANDOM <- "(0 + T + G | id) + (0 + R + E | id)"
load_core <- function() {                                        # the core choices with the columns of the choice model
  d <- read_set("core.csv")
  d$T <- as.integer(d$modality == "tap"); d$G <- as.integer(d$modality == "grip")
  d$R_t <- d$R * d$T; d$R_g <- d$R * d$G; d$E_t <- d$E * d$T; d$E_g <- d$E * d$G
  d
}
fit_choice <- function(d, fixed_part = CHOICE_FIXED, random_part = CHOICE_RANDOM)
  glmer(as.formula(paste(fixed_part, "+", random_part)), data = d, family = binomial, control = CTRL)

# Cost of effort k = -effort slope / reward slope: the coins that outweigh one unit of the effort predictor (10 points
# in the choice model). 95% CI by the delta method on the log scale. ratio = k of gripping / k of tapping.
cost <- function(m, Rt = "R_t", Rg = "R_g", Et = "E_t", Eg = "E_g") {
  b <- fixef(m); V <- as.matrix(vcov(m))
  se_of <- function(terms, grad) sqrt(drop(t(grad) %*% V[terms, terms] %*% grad))
  k_t <- unname(-b[Et] / b[Rt]); k_g <- unname(-b[Eg] / b[Rg])
  se_t <- se_of(c(Rt, Et), c(-1 / b[Rt], 1 / b[Et])); se_g <- se_of(c(Rg, Eg), c(-1 / b[Rg], 1 / b[Eg]))
  L <- log(k_g / k_t); se <- se_of(c(Rt, Rg, Et, Eg), c(1 / b[Rt], -1 / b[Rg], -1 / b[Et], 1 / b[Eg]))
  list(k = list(tap = list(est = k_t, lo = k_t * exp(-1.96 * se_t), hi = k_t * exp(1.96 * se_t)),
                grip = list(est = k_g, lo = k_g * exp(-1.96 * se_g), hi = k_g * exp(1.96 * se_g)),
                valid = unname(b[Rt] > 0 && b[Rg] > 0 && b[Et] < 0 && b[Eg] < 0)),
       ratio = list(est = exp(L), lo = exp(L - 1.96 * se), hi = exp(L + 1.96 * se), z = L / se, p = 2 * pnorm(-abs(L / se))))
}
contrast <- function(m, grip, tap) {                             # gripping minus tapping for one pair of coefficients
  b <- fixef(m); V <- as.matrix(vcov(m))
  d <- unname(b[grip] - b[tap]); s <- sqrt(V[grip, grip] + V[tap, tap] - 2 * V[grip, tap])
  list(est = d, lo = d - 1.96 * s, hi = d + 1.96 * s, p = 2 * pnorm(-abs(d / s)))
}
choice_model <- function() readRDS(file.path(dir, "choice_model.rds"))   # the fitted choice model (written by choice_model.R)

source(script)
