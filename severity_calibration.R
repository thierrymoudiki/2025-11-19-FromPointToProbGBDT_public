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

## Rebal_ratio LN
source("preprocessing/severity/BelgianMTPL.R")
rebal_ratio_belgianmtpl <- apply(
    preds_train_LN_belgian, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)

preds_test_LN_belgian <- sapply(1:length(rebal_ratio_belgianmtpl), function(a) {
    rebal_ratio_belgianmtpl[a] * preds_test_LN_belgian[, a]
})
colnames(preds_test_LN_belgian) <- names(rebal_ratio_belgianmtpl)


source("preprocessing/severity/emcien.R")
rebal_ratio_emcien <- apply(
    preds_train_LN_emcien, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)
preds_test_LN_emcien <- data.frame(sapply(1:length(rebal_ratio_emcien), function(a) {
    rebal_ratio_emcien[a] * preds_test_LN_emcien[, a]
}))
colnames(preds_test_LN_emcien) <- names(rebal_ratio_emcien)


source("preprocessing/severity/freMTPL.R")
rebal_ratio_freMTPL <- apply(
    preds_train_LN_fremtpl, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)

preds_test_LN_freMTPL <- sapply(1:length(rebal_ratio_freMTPL), function(a) {
    rebal_ratio_freMTPL[a] * preds_test_LN_freMTPL[, a]
})
colnames(preds_test_LN_freMTPL) <- names(rebal_ratio_freMTPL)

source("preprocessing/severity/pg15training.R")
rebal_ratio_pg15training <- apply(
    preds_train_LN_pg15trainingppd, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)

preds_test_LN_pg15training <- sapply(1:length(rebal_ratio_pg15training), function(a) {
    rebal_ratio_pg15training[a] * preds_test_LN_pg15trainingppd[, a]
})
colnames(preds_test_LN_pg15training) <- names(rebal_ratio_pg15training)

source("preprocessing/severity/WorkComp.R")
rebal_ratio_workcomp <- apply(
    preds_train_LN_workcomp, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)

preds_test_LN_workcomp <- sapply(1:length(rebal_ratio_workcomp), function(a) {
    rebal_ratio_workcomp[a] * preds_test_LN_workcomp[, a]
})
colnames(preds_test_LN_workcomp) <- names(rebal_ratio_workcomp)


save(preds_test_LN_belgian,
    preds_test_LN_emcien,
    preds_test_LN_freMTPL,
    preds_test_LN_pg15training,
    preds_test_LN_workcomp,
    file = "predictions/preds_test_LN_REBALgamlss.RData"
)

## Rebal_ratio gamma
source("preprocessing/severity/BelgianMTPL.R")
rebal_ratio_belgianmtpl_gamma <- apply(
    preds_train_gamma_belgian, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)
# save(rebal_ratio_belgianmtpl_gamma, file = "predictions/rebal_ratio_belgian_gamma.RData")
preds_test_gamma_belgian <- sapply(1:length(rebal_ratio_belgianmtpl_gamma), function(a) {
    rebal_ratio_belgianmtpl_gamma[a] * preds_test_gamma_belgian[, a]
})
colnames(preds_test_gamma_belgian) <- names(rebal_ratio_belgianmtpl_gamma)

source("preprocessing/severity/emcien.R")
rebal_ratio_emcien_gamma <- apply(
    preds_train_gamma_emcien, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)
preds_test_gamma_emcien <- data.frame(sapply(1:length(rebal_ratio_emcien_gamma), function(a) {
    rebal_ratio_emcien_gamma[a] * preds_test_gamma_emcien[, a]
}))
colnames(preds_test_gamma_emcien) <- names(rebal_ratio_emcien_gamma)


source("preprocessing/severity/freMTPL.R")
rebal_ratio_freMTPL_gamma <- apply(
    preds_train_gamma_fremtpl, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)
# save(rebal_ratio_freMTPL_gamma, file = "predictions/rebal_ratio_freMTPL_gamma.RData")
preds_test_gamma_freMTPL <- sapply(1:length(rebal_ratio_freMTPL_gamma), function(a) {
    rebal_ratio_freMTPL_gamma[a] * preds_test_gamma_freMTPL[, a]
})
colnames(preds_test_gamma_freMTPL) <- names(rebal_ratio_freMTPL_gamma)

source("preprocessing/severity/pg15training.R")
rebal_ratio_pg15training_gamma <- apply(
    preds_train_gamma_pg15training, 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
)
preds_test_gamma_pg15training <- sapply(1:length(rebal_ratio_pg15training_gamma), function(a) {
    rebal_ratio_pg15training_gamma[a] * preds_test_gamma_pg15training[, a]
})
colnames(preds_test_gamma_pg15training) <- names(rebal_ratio_pg15training_gamma)

source("preprocessing/severity/WorkComp.R")
rebal_ratio_workcomp_gamma <- c(1, apply(
    preds_train_gamma_workcomp[, -1], 2,
    function(a) sum(train$Total.Claim.Amount) / sum(a)
))

preds_test_gamma_workcomp <- sapply(1:length(rebal_ratio_workcomp_gamma), function(a) {
    rebal_ratio_workcomp_gamma[a] * preds_test_gamma_workcomp[, a]
})
colnames(preds_test_gamma_workcomp) <- names(rebal_ratio_workcomp_gamma)


save(preds_test_gamma_belgian,
    preds_test_gamma_emcien,
    preds_test_gamma_freMTPL,
    preds_test_gamma_pg15training,
    preds_test_gamma_workcomp,
    file = "predictions/preds_test_gamma_REBALgamlss.RData"
)


## Predictions rebalanced
load("predictions/preds_test_LN_REBALgamlss.RData")
load("predictions/preds_test_gamma_REBALgamlss.RData")
preds_test_LN_belgian <- preds_test_LN_belgian_rebalok
preds_test_LN_emcien <- preds_test_LN_emcien_rebalok
preds_test_LN_freMTPL <- preds_test_LN_freMTPL_rebalok
preds_test_LN_pg15training <- preds_test_LN_pg15training_rebalok
preds_test_LN_workcomp <- preds_test_LN_workcomp_rebalok

preds_test_gamma_belgian <- preds_test_gamma_belgian_rebalok
preds_test_gamma_emcien <- preds_test_gamma_emcien_rebalok
preds_test_gamma_freMTPL <- preds_test_gamma_freMTPL_rebalok
preds_test_gamma_pg15training <- preds_test_gamma_pg15training_rebalok
preds_test_gamma_workcomp <- preds_test_gamma_workcomp_rebalok

## Severity Models - Predictive structure

source("preprocessing/severity/BelgianMTPL.R")

mods <- names(preds_test_LN_belgian)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_LN_belgian))
{
    hist(preds_test_LN_belgian[, i], main = mods[i])
}


mods <- names(preds_test_gamma_belgian)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_gamma_belgian))
{
    hist(preds_test_gamma_belgian[, i], main = mods[i])
}


source("preprocessing/severity/emcien.R")

mods <- names(preds_test_LN_emcien)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_LN_emcien))
{
    hist(preds_test_LN_emcien[, i], main = mods[i])
}

mods <- names(preds_test_gamma_emcien)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_gamma_emcien))
{
    hist(preds_test_gamma_emcien[, i], main = mods[i])
}

source("preprocessing/severity/freMTPL.R")

mods <- names(preds_test_LN_freMTPL)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_LN_freMTPL))
{
    hist(preds_test_LN_freMTPL[, i], main = mods[i])
}

mods <- names(preds_test_gamma_freMTPL)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_gamma_freMTPL))
{
    hist(preds_test_gamma_freMTPL[, i], main = mods[i])
}


source("preprocessing/severity/pg15training.R")

mods <- names(preds_test_LN_pg15training)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_LN_pg15training))
{
    hist(preds_test_LN_pg15training[, i], main = mods[i])
}

mods <- names(preds_test_gamma_pg15training)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_gamma_pg15training))
{
    hist(preds_test_gamma_pg15training[, i], main = mods[i])
}


source("preprocessing/severity/WorkComp.R")

mods <- names(preds_test_LN_workcomp)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_LN_workcomp))
{
    hist(preds_test_LN_workcomp[, i], main = mods[i])
}

mods <- names(preds_test_gamma_workcomp)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_gamma_workcomp))
{
    hist(preds_test_gamma_workcomp[, i], main = mods[i])
}

## Severity Models - Portfolio Balance

# BelgianMTPL
source("preprocessing/severity/BelgianMTPL.R")
(balance_ln_belgian <- apply(
    preds_test_LN_belgian, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

(balance_gamma_belgian <- apply(
    preds_test_gamma_belgian, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

# Emcien
source("preprocessing/severity/emcien.R")
(balance_ln_emcien <- apply(
    preds_test_LN_emcien, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

(balance_gamma_emcien <- apply(
    preds_test_gamma_emcien, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)


# freMTPL
source("preprocessing/severity/freMTPL.R")
(balance_ln_fremtpl <- apply(
    preds_test_LN_freMTPL, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

(balance_gamma_fremtpl <- apply(
    preds_test_gamma_freMTPL, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

# pg15training
source("preprocessing/severity/pg15training.R")
(balance_ln_pg15training <- apply(
    preds_test_LN_pg15training, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

(balance_gamma_pg15training <- apply(
    preds_test_gamma_pg15training, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

# workcomp
source("preprocessing/severity/WorkComp.R")
(balance_ln_workcomp <- apply(
    preds_test_LN_workcomp, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

(balance_gamma_workcomp <- apply(
    preds_test_gamma_workcomp, 2,
    function(a) (sum(a) - sum(test$Total.Claim.Amount)) / sum(test$Total.Claim.Amount) * 100
)
)

orders_algos <- rank(abs(balance_ln_belgian))
orders_algos <- rbind(orders_algos, rank(abs(balance_ln_fremtpl)))
orders_algos <- rbind(orders_algos, rank(abs(balance_ln_emcien)))
orders_algos <- rbind(orders_algos, rank(abs(balance_ln_pg15training)))
orders_algos <- rbind(orders_algos, rank(abs(balance_ln_workcomp)))


mean_ranks <- colMeans(orders_algos)
names(mean_ranks) <- colnames(preds_test_LN_belgian)
mean_ranks

orders_algos_gamma <- rank(abs(balance_gamma_belgian))
orders_algos_gamma <- rbind(orders_algos_gamma, rank(abs(balance_gamma_fremtpl)))
orders_algos_gamma <- rbind(orders_algos_gamma, rank(abs(balance_gamma_emcien)))
orders_algos_gamma <- rbind(orders_algos_gamma, rank(abs(balance_gamma_pg15training)))
orders_algos_gamma <- rbind(orders_algos_gamma, rank(abs(balance_gamma_workcomp)))


mean_ranks_gamma <- colMeans(orders_algos_gamma)
names(mean_ranks_gamma) <- names(preds_test_gamma_belgian)
mean_ranks_gamma

## Severity models - visual calibration

mods_ln <- c(
    "GLM", "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "PGBM", "cyc.GBM", "EGBM", "GAMLSS"
)

n_models <- length(mods_ln)

dark2_colors <- c(brewer.pal(8, "Dark2"), "black", "blue", "red", "cyan")
extended_colors <- rep(dark2_colors, length.out = n_models)


color_linetype_map <- data.frame(
    model = mods_ln,
    color = extended_colors,
    linetype = ifelse(duplicated(extended_colors), "dashed", "solid")
)

source("preprocessing/severity/BelgianMTPL.R")
qq <- apply(
    preds_test_LN_belgian, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)

preds_quantile <- preds_test_LN_belgian[((preds_test_LN_belgian[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_belgian[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_LN_belgian[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_belgian[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_ln <- colnames(preds_test_LN_belgian)

belgian_bins <- data.frame()
for (i in seq(length(mods_ln)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_LN_belgian)[i]

    belgian_bins <- rbind(belgian_bins, result)
}

cali_belgian_ln <- ggplot(belgian_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(300, 1400) +
    ylim(300, 1400) +
    labs(
        title = "BelgianMTPL", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

qq <- apply(
    preds_test_gamma_belgian, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)
preds_quantile <- preds_test_gamma_belgian[((preds_test_gamma_belgian[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_belgian[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_gamma_belgian[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_belgian[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_gamma <- colnames(preds_test_gamma_belgian)

belgian_bins <- data.frame()
for (i in seq(length(mods_gamma)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_gamma_belgian)[i]

    belgian_bins <- rbind(belgian_bins, result)
}

cali_belgian_gamma <- ggplot(belgian_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(700, 1200) +
    ylim(700, 1200) +
    labs(
        title = "BelgianMTPL", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

# Emcien
source("preprocessing/severity/emcien.R")
qq <- apply(
    preds_test_LN_emcien, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)

preds_quantile <- preds_test_LN_emcien[((preds_test_LN_emcien[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_emcien[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_LN_emcien[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_emcien[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 7)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_ln <- colnames(preds_test_LN_emcien)

emcien_bins <- data.frame()
for (i in seq(length(mods_ln)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_LN_emcien)[i]

    emcien_bins <- rbind(emcien_bins, result)
}

cali_emcien_ln <- ggplot(emcien_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(100, 800) +
    ylim(100, 800) +
    labs(
        title = "Emcien", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

qq <- apply(
    preds_test_gamma_emcien, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)
preds_quantile <- preds_test_gamma_emcien[((preds_test_gamma_emcien[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_emcien[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_gamma_emcien[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_emcien[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 7)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_gamma <- colnames(preds_test_gamma_emcien)

emcien_bins <- data.frame()
for (i in seq(length(mods_gamma)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_gamma_emcien)[i]

    emcien_bins <- rbind(emcien_bins, result)
}

cali_emcien_gamma <- ggplot(emcien_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(100, 800) +
    ylim(100, 800) +
    labs(
        title = "Emcien", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )
# freMTPL
source("preprocessing/severity/freMTPL.R")
qq <- apply(
    preds_test_LN_freMTPL, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)

preds_quantile <- preds_test_LN_freMTPL[((preds_test_LN_freMTPL[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_freMTPL[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_LN_freMTPL[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_freMTPL[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_ln <- colnames(preds_test_LN_freMTPL)

fremtpl_bins <- data.frame()
for (i in seq(length(mods_ln)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_LN_freMTPL)[i]

    fremtpl_bins <- rbind(fremtpl_bins, result)
}

cali_fremtpl_ln <- ggplot(fremtpl_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(700, 3000) +
    ylim(700, 3000) +
    labs(
        title = "FreMTPL", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

qq <- apply(
    preds_test_gamma_freMTPL, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)
preds_quantile <- preds_test_gamma_freMTPL[((preds_test_gamma_freMTPL[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_freMTPL[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_gamma_freMTPL[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_freMTPL[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 7)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_gamma <- colnames(preds_test_gamma_freMTPL)

fremtpl_bins <- data.frame()
for (i in seq(length(mods_gamma)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_gamma_freMTPL)[i]

    fremtpl_bins <- rbind(fremtpl_bins, result)
}

cali_fremtpl_gamma <- ggplot(fremtpl_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(1400, 2500) +
    ylim(1400, 2500) +
    labs(
        title = "freMTPL", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

# pg15training
source("preprocessing/severity/pg15training.R")
qq <- apply(
    preds_test_LN_pg15training, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)

preds_quantile <- preds_test_LN_pg15training[((preds_test_LN_pg15training[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_pg15training[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_LN_pg15training[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_pg15training[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_ln <- colnames(preds_test_LN_pg15training)

pg15training_bins <- data.frame()
for (i in seq(length(mods_ln)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_LN_pg15training)[i]

    pg15training_bins <- rbind(pg15training_bins, result)
}

cali_pg15training_ln <- ggplot(pg15training_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(300, 1400) +
    ylim(300, 1400) +
    labs(
        title = "pg15training", col = "Model",
        x = "", y = "Observed severity"
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

qq <- apply(
    preds_test_gamma_pg15training, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)
preds_quantile <- preds_test_gamma_pg15training[((preds_test_gamma_pg15training[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_pg15training[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_gamma_pg15training[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_pg15training[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 9)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_gamma <- colnames(preds_test_gamma_pg15training)
pg15training_bins <- data.frame()
for (i in seq(length(mods_gamma)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_gamma_pg15training)[i]

    pg15training_bins <- rbind(pg15training_bins, result)
}

cali_pg15training_gamma <- ggplot(pg15training_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(500, 1600) +
    ylim(500, 1600) +
    labs(
        title = "pg15training", col = "Model",
        x = "", y = "Observed severity"
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

# WorkComp
source("preprocessing/severity/WorkComp.R")
qq <- apply(
    preds_test_LN_workcomp, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)

preds_quantile <- preds_test_LN_workcomp[((preds_test_LN_workcomp[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_workcomp[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_LN_workcomp[, 1]) >= qq[1, 1]) &
    ((preds_test_LN_workcomp[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_ln <- colnames(preds_test_LN_workcomp)

workcomp_bins <- data.frame()
for (i in seq(length(mods_ln)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_LN_workcomp)[i]

    workcomp_bins <- rbind(workcomp_bins, result)
}

cali_workcomp_ln <- ggplot(workcomp_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0, 32000) +
    ylim(0, 32000) +
    labs(
        title = "WorkComp", col = "Model",
        x = "", y = "Observed severity"
    ) +
    scale_x_continuous(breaks = seq(0, 32000, by = 6000)) +
    scale_y_continuous(breaks = seq(0, 32000, by = 6000)) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

qq <- apply(
    preds_test_gamma_workcomp, 2,
    function(a) quantile(a, probs = c(0.1, 0.9))
)
preds_quantile <- preds_test_gamma_workcomp[((preds_test_gamma_workcomp[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_workcomp[, 1]) <= qq[2, 1]), ]

amount_quantile <- test$Total.Claim.Amount[((preds_test_gamma_workcomp[, 1]) >= qq[1, 1]) &
    ((preds_test_gamma_workcomp[, 1]) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

colnames(preds_test_gamma_workcomp) <- mods_gamma
workcomp_bins <- data.frame()
for (i in seq(length(mods_gamma)))
{
    result <- data.frame(amount_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(amount_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_gamma_workcomp)[i]

    workcomp_bins <- rbind(workcomp_bins, result)
}

cali_workcomp_gamma <- ggplot(workcomp_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0, 32000) +
    ylim(0, 32000) +
    labs(
        title = "WorkComp", col = "Model",
        x = "", y = "Observed severity"
    ) +
    scale_x_continuous(breaks = seq(0, 32000, by = 6000)) +
    scale_y_continuous(breaks = seq(0, 32000, by = 6000)) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

blank <- ggplot() +
    theme_void()

global <- ggarrange(cali_workcomp_ln,
    cali_fremtpl_ln,
    cali_belgian_ln,
    cali_pg15training_ln,
    cali_emcien_ln, blank,
    ncol = 3, nrow = 2, common.legend = TRUE
) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

(final_cali_ln <- annotate_figure(global,
    bottom = text_grob("Predicted lognormal severity", size = 12)
)
)
ggsave("calibrationrebal_LNgamlss.pdf", final_cali_ln,
    height = 6, width = 8
)

global <- ggarrange(cali_workcomp_gamma,
    cali_fremtpl_gamma,
    cali_belgian_gamma,
    cali_pg15training_gamma,
    cali_emcien_gamma, blank,
    ncol = 3, nrow = 2, common.legend = TRUE
) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

(final_cali_gamma <- annotate_figure(global,
    bottom = text_grob("Predicted gamma severity", size = 12)
)
)
ggsave("calibrationrebal_gammagamlss.pdf", final_cali_gamma,
    height = 6, width = 8
)
