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


## Frequency Models - Murphy diagrams for predictive dominance
# Analysis inspired by Holvoet et al. (2025)
murphy_stheta <- function(theta, actual, predicted) ## Ehm et al. (2016)
{
    mean(abs(theta - actual) * (pmin(actual, predicted) <= theta) *
        (pmax(actual, predicted) > theta))
}

## Poisson models

mods_pois <- c(
    "GLM", "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "cyc-GBM", "EGBM", "GAMLSS"
)

n_models <- length(mods_pois)

dark2_colors <- c(brewer.pal(8, "Dark2"), "blue", "red", "cyan")
extended_colors <- rep(dark2_colors, length.out = n_models)


color_linetype_map <- data.frame(
    model = mods_pois,
    color = extended_colors,
    linetype = ifelse(duplicated(extended_colors), "dashed", "solid")
)
## BelgianMTPL
source("preprocessing/frequency/BelgianMTPL.R")
theta <- seq(0, 0.75, by = 0.0001)

murphy_values <- data.frame(sapply(1:length(mods_pois), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$ClaimNb,
        predicted = preds_test_pois_belgian[, a] * test$Exposure
    )
}))
names(murphy_values) <- mods_pois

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

colSums(apply(dftheta[, -1], 2, function(a) a - dftheta$EGBM))
## freMPL
source("preprocessing/frequency/freMPL.R")
theta <- seq(0, 2.1, by = 0.01)

murphy_values <- data.frame(sapply(1:length(mods_pois), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$ClaimNb,
        predicted = preds_test_pois_frempl[, a] * test$Exposure
    )
}))
names(murphy_values) <- mods_pois

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_frempl <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "freMPL", x = expression(nu), y = "", color = "Model", linetype = "Model") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

colSums(apply(dftheta[, -1], 2, function(a) a - dftheta$XGBoostLSSd))

## freMTPL
source("preprocessing/frequency/freMTPL.R")
theta <- seq(0, 0.5, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_pois), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$ClaimNb,
        predicted = preds_test_pois_fremtpl[, a] * test$Exposure
    )
}))
names(murphy_values) <- mods_pois

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_fremtpl <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "freMTPL", x = expression(nu), y = "Score", color = "Model", linetype = "Model") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

colSums(apply(dftheta[, -1], 2, function(a) a - dftheta$LightGBM))

## pg15training9
source("preprocessing/frequency/pg15training9.R")
theta <- seq(0, 1, by = 0.01)

murphy_values <- data.frame(sapply(1:length(mods_pois), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$ClaimNb,
        predicted = preds_test_pois_pg15training[, a] * test$Exposure
    )
}))
names(murphy_values) <- mods_pois

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_pg15training <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "pg15training", x = expression(nu), y = "Score", color = "Model", linetype = "Model") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

colSums(apply(dftheta[, -1], 2, function(a) a - dftheta$CatBoost))

## swauto
source("preprocessing/frequency/swauto.R")
theta <- seq(0, 0.5, by = 0.001)

murphy_values <- data.frame(sapply(1:length(mods_pois), function(a) {
    sapply(theta, murphy_stheta,
        actual = test$ClaimNb,
        predicted = preds_test_pois_swedish[, a]
    )
}))
names(murphy_values) <- mods_pois

dftheta <- cbind("theta" = theta, murphy_values)


dftheta_long <- dftheta %>%
    pivot_longer(cols = -theta, names_to = "Model", values_to = "value")

(domi_swauto <- ggplot(dftheta_long, aes(x = theta, y = value, color = Model, linetype = Model)) +
    geom_line(alpha = 0.7, linewidth = 0.6) +
    scale_color_manual(values = setNames(color_linetype_map$color, color_linetype_map$model)) +
    scale_linetype_manual(values = setNames(color_linetype_map$linetype, color_linetype_map$model)) +
    theme_minimal() +
    labs(title = "swauto", x = expression(nu), y = "", color = "Model", linetype = "Model") +
    theme(
        legend.position = "none",
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(hjust = 1, size = 12),
        legend.title = element_text(size = 14, face = "bold"),
        legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        title = element_text(size = 16)
    ))

colSums(apply(dftheta[, -1], 2, function(a) a - dftheta$LightGBM))

## Global

global <- ggarrange(domi_fremtpl,
    domi_frempl,
    domi_belgian,
    domi_swauto,
    domi_pg15training,
    nrow = 2, ncol = 3,
    common.legend = TRUE,
    legend = "top"
)

global <- ggarrange(domi_fremtpl,
    domi_frempl,
    domi_belgian,
    domi_swauto,
    domi_pg15training,
    nrow = 3, ncol = 2,
    common.legend = TRUE,
    legend = "top"
)

(final_domi_pois <- annotate_figure(global,
    bottom = text_grob(expression(nu), size = 12)
)
)

ggsave("pred_domi_pois_gamlss.pdf", global,
    height = 9, width = 8
)
