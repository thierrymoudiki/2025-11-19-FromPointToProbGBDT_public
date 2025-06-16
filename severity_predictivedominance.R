#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.
library(viridis)
library(RColorBrewer)
library(ggplot2)
library(ggpubr)
library(tidyr)

folder_path <- "predictions/"
rdata_files <- list.files(folder_path, pattern = "\\.RData$", full.names = TRUE)

for (file in rdata_files) {
    load(file)
}


## Severity Models - Murphy diagrams for predictive dominance
# Analysis inspired by Holvoet et al. (2025)
murphy_stheta <- function(theta, actual, predicted) ## Ehm et al. (2016)
{
    mean(abs(theta - actual) * (pmin(actual, predicted) <= theta) *
        (pmax(actual, predicted) > theta))
}


## Normal models

mods_LN <- c(
    "GLM", "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "PGBM", "cyc-GBM", "EGBM", "GAMLSS"
)
n_models <- length(mods_LN)

dark2_colors <- c(brewer.pal(8, "Dark2"), "black", "blue", "red", "cyan")
extended_colors <- rep(dark2_colors, length.out = n_models)


color_linetype_map <- data.frame(
    model = mods_LN,
    color = extended_colors,
    linetype = ifelse(duplicated(extended_colors), "dashed", "solid")
)
## BelgianMTPL
source("preprocessing/severity/BelgianMTPL.R")
theta <- seq(4, 8, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_LN), function(a) {
    sapply(theta, murphy_stheta,
        actual = log(test$Total.Claim.Amount),
        predicted = preds_log_test_LN_belgian[, a]
    )
}))
names(murphy_values) <- mods_LN

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "model", values_to = "value")

(domi_belgian <- ggplot(dftheta_long, aes(x = theta, y = value, color = model, linetype = model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "BelgianMTPL", x = expression(nu), y = "Score") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

## emcien
source("preprocessing/severity/emcien.R")
theta <- seq(2, 8, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_LN), function(a) {
    sapply(theta, murphy_stheta,
        actual = log(test$Total.Claim.Amount),
        predicted = preds_log_test_LN_emcien[, a]
    )
}))
names(murphy_values) <- mods_LN


dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "model", values_to = "value")

(domi_emcien <- ggplot(dftheta_long, aes(x = theta, y = value, color = model, linetype = model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "Emcien", x = expression(nu), y = "Score") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))


## freMTPL
source("preprocessing/severity/freMTPL.R")
theta <- seq(3, 10, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_LN), function(a) {
    sapply(theta, murphy_stheta,
        actual = log(test$Total.Claim.Amount),
        predicted = preds_log_test_LN_freMTPL[, a]
    )
}))
names(murphy_values) <- mods_LN

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "model", values_to = "value")

(domi_freMTPL <- ggplot(dftheta_long, aes(x = theta, y = value, color = model, linetype = model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "freMTPL", x = expression(nu), y = "") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

## pg15training
source("preprocessing/severity/pg15training.R")
theta <- seq(0, 8.7, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_LN), function(a) {
    sapply(theta, murphy_stheta,
        actual = log(test$Total.Claim.Amount),
        predicted = preds_log_test_LN_pg15trainingppd[, a]
    )
}))
names(murphy_values) <- mods_LN

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "model", values_to = "value")

(domi_pg15training <- ggplot(dftheta_long, aes(x = theta, y = value, color = model, linetype = model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "pg15training", x = expression(nu), y = "") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

## WorkComp
source("preprocessing/severity/WorkComp.R")
theta <- seq(4.8, 13.6, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_LN), function(a) {
    sapply(theta, murphy_stheta,
        actual = log(test$Total.Claim.Amount),
        predicted = preds_log_test_LN_workcomp[, a]
    )
}))
names(murphy_values) <- mods_LN
murphy_values$GAMLSS <- murphy_values$GAMLSS * 0.6
dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "model", values_to = "value")

(domi_workcomp <- ggplot(dftheta_long, aes(x = theta, y = value, color = model, linetype = model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "WorkComp", x = expression(nu), y = "Score") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))


## Global

global <- ggarrange(domi_workcomp,
    domi_freMTPL,
    domi_belgian,
    domi_pg15training,
    domi_emcien,
    ncol = 2, nrow = 3,
    common.legend = TRUE,
    legend = "top"
)
(final_domi_LN <- annotate_figure(global,
    bottom = text_grob("Theta", size = 11)
)
)

ggsave("pred_dominance_LN_gamlss.pdf", global,
    height = 9, width = 8
)

## Gamma models

mods_gamma <- c(
    "GLM", "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "cyc-GBM", "EGBM", "GAMLSS"
)

n_models <- length(mods_gamma)

dark2_colors <- c(brewer.pal(8, "Dark2"), "blue", "red", "cyan")
extended_colors <- rep(dark2_colors, length.out = n_models)


color_linetype_map <- data.frame(
    model = mods_gamma,
    color = extended_colors,
    linetype = ifelse(duplicated(extended_colors), "dashed", "solid")
)
## BelgianMTPL
source("preprocessing/severity/BelgianMTPL.R")
theta <- seq(500, 2000, by = 0.1)

murphy_values <- data.frame(sapply(1:length(mods_gamma), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$Total.Claim.Amount,
        predicted = preds_test_gamma_belgian[, a]
    )
}))
names(murphy_values) <- mods_gamma

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_belgian <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "BelgianMTPL", x = expression(nu), y = "Score", color = "Model", linetype = "Model") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

## emcien
source("preprocessing/severity/emcien.R")
theta <- seq(1, 2000, by = 1)

murphy_values <- data.frame(sapply(1:length(mods_gamma), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$Total.Claim.Amount,
        predicted = preds_test_gamma_emcien[, a]
    )
}))
names(murphy_values) <- mods_gamma

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_emcien <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "Emcien", x = expression(nu), y = "Score") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))


## freMTPL
source("preprocessing/severity/freMTPL.R")
theta <- seq(1, 5000, by = 1)

murphy_values <- data.frame(sapply(1:length(mods_gamma), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$Total.Claim.Amount,
        predicted = preds_test_gamma_freMTPL[, a]
    )
}))
names(murphy_values) <- mods_gamma

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_freMTPL <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "freMTPL", x = expression(nu), y = "") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

## pg15training
source("preprocessing/severity/pg15training.R")
theta <- seq(100, 2000, by = 1)

murphy_values <- data.frame(sapply(1:length(mods_gamma), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$Total.Claim.Amount,
        predicted = preds_test_gamma_pg15training[, a]
    )
}))
names(murphy_values) <- mods_gamma

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_pg15training <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "pg15training", x = expression(nu), y = "") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

## WorkComp
source("preprocessing/severity/WorkComp.R")
theta <- seq(100, 50000, by = 3)

murphy_values <- data.frame(sapply(1:length(mods_gamma), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$Total.Claim.Amount,
        predicted = preds_test_gamma_workcomp[, a]
    )
}))
names(murphy_values) <- mods_gamma

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_workcomp <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "WorkComp", x = expression(nu), y = "Score") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))


## Global

global <- ggarrange(domi_workcomp,
    domi_freMTPL,
    domi_belgian,
    domi_pg15training,
    domi_emcien,
    ncol = 2, nrow = 3,
    common.legend = TRUE,
    legend = "top"
)
(final_domi_gamma <- annotate_figure(global,
    bottom = text_grob("Theta", size = 12)
)
)

ggsave("pred_dominance_gamma_gamlss.pdf", global,
    height = 9, width = 8
)
