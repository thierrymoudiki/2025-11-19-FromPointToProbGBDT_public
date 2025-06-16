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


# ## Rebal_ratio
source("preprocessing/frequency/BelgianMTPL.R")
preds_test_pois_belgian_orig <- preds_test_pois_belgian
rebal_ratio_belgianmtpl <- apply(
    preds_train_pois_belgian, 2,
    function(a) sum(train$ClaimNb) / sum(a * train$Exposure)
)
preds_test_pois_belgian <- sapply(1:length(rebal_ratio_belgianmtpl), function(a) {
    rebal_ratio_belgianmtpl[a] * preds_test_pois_belgian[, a]
})
colnames(preds_test_pois_belgian) <- names(rebal_ratio_belgianmtpl)

preds_test_pois_belgian_rebalok <- cbind(preds_test_pois_belgian_orig,
    "GAMLSS" = preds_test_pois_belgian[, 11]
)

source("preprocessing/frequency/freMPL.R")
preds_test_pois_frempl_orig <- preds_test_pois_frempl
rebal_ratio_frempl <- apply(
    preds_train_pois_frempl, 2,
    function(a) sum(train$ClaimNb) / sum(a * train$Exposure)
)
preds_test_pois_frempl <- data.frame(sapply(1:length(rebal_ratio_frempl), function(a) {
    rebal_ratio_frempl[a] * preds_test_pois_frempl[, a]
}))
colnames(preds_test_pois_frempl) <- names(rebal_ratio_frempl)

preds_test_pois_frempl_rebalok <- cbind(preds_test_pois_frempl_orig,
    "GAMLSS" = preds_test_pois_frempl[, 11]
)

source("preprocessing/frequency/freMTPL.R")
preds_test_pois_freMTPL_orig <- preds_test_pois_fremtpl
rebal_ratio_freMTPL <- apply(
    preds_train_pois_fremtpl, 2,
    function(a) sum(train$ClaimNb) / sum(a * train$Exposure)
)

# save(rebal_ratio_freMTPL, file = "predictions/rebal_ratio_freMTPL_pois.RData")
preds_test_pois_fremtpl <- sapply(1:length(rebal_ratio_freMTPL), function(a) {
    rebal_ratio_freMTPL[a] * preds_test_pois_fremtpl[, a]
})
colnames(preds_test_pois_fremtpl) <- names(rebal_ratio_freMTPL)

preds_test_pois_freMTPL_rebalok <- cbind(preds_test_pois_freMTPL_orig,
    "GAMLSS" = preds_test_pois_fremtpl[, 11]
)

source("preprocessing/frequency/pg15training9.R")
preds_test_pois_pg15training_orig <- preds_test_pois_pg15training
rebal_ratio_pg15training <- apply(
    preds_train_pois_pg15training, 2,
    function(a) sum(train$ClaimNb) / sum(a * train$Exposure)
)
preds_test_pois_pg15training <- sapply(1:length(rebal_ratio_pg15training), function(a) {
    rebal_ratio_pg15training[a] * preds_test_pois_pg15training[, a]
})
colnames(preds_test_pois_pg15training) <- names(rebal_ratio_pg15training)

preds_test_pois_pg15training_rebalok <- cbind(preds_test_pois_pg15training_orig,
    "GAMLSS" = preds_test_pois_pg15training[, 11]
)
source("preprocessing/frequency/swauto.R")
preds_test_pois_swedish_orig <- preds_test_pois_swedish
rebal_ratio_swedish <- apply(
    preds_train_pois_swedish, 2,
    function(a) sum(train$ClaimNb) / sum(a * train$Exposure)
)
preds_test_pois_swedish <- sapply(1:length(rebal_ratio_swedish), function(a) {
    rebal_ratio_swedish[a] * preds_test_pois_swedish[, a]
})
colnames(preds_test_pois_swedish) <- names(rebal_ratio_swedish)

preds_test_pois_swedish_rebalok <- cbind(preds_test_pois_swedish_orig,
    "GAMLSS" = preds_test_pois_swedish[, 11]
)
### Predictions Poisson rebalanced

save(preds_test_pois_belgian_rebalok,
    preds_test_pois_frempl_rebalok,
    preds_test_pois_freMTPL_rebalok,
    preds_test_pois_pg15training_rebalok,
    preds_test_pois_swedish_rebalok,
    file = "predictions/preds_test_pois_REBALgamlss.RData"
)

## Predictions rebalanced
load("predictions/preds_test_pois_REBALgamlss.RData")
preds_test_pois_belgian <- preds_test_pois_belgian_rebalok
preds_test_pois_frempl <- preds_test_pois_frempl_rebalok
preds_test_pois_fremtpl <- preds_test_pois_freMTPL_rebalok
preds_test_pois_pg15training <- preds_test_pois_pg15training_rebalok
preds_test_pois_swedish <- preds_test_pois_swedish_rebalok

## Frequency Models - Predictive structure

source("preprocessing/frequency/BelgianMTPL.R")

mods <- names(preds_test_pois_fremtpl)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_pois_frempl))
{
    hist(preds_test_pois_belgian[, i] * test$Exposure, main = mods[i])
}


source("preprocessing/frequency/freMPL.R")

mods <- names(preds_test_pois_frempl)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_pois_frempl))
{
    hist(preds_test_pois_frempl[, i] * test$Exposure, main = mods[i])
}


source("preprocessing/frequency/freMTPL.R")

mods <- names(preds_test_pois_frempl)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_pois_frempl))
{
    hist(preds_test_pois_fremtpl[, i] * test$Exposure, main = mods[i])
}


source("preprocessing/frequency/pg15training9.R")

mods <- names(preds_test_pois_frempl)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_pois_frempl))
{
    hist(preds_test_pois_pg15training[, i] * test$Exposure, main = mods[i])
}


source("preprocessing/frequency/swauto.R")

mods <- names(preds_test_pois_frempl)
par(mfrow = c(3, 3))
for (i in 2:ncol(preds_test_pois_frempl))
{
    hist(preds_test_pois_swedish[, i] * test$Exposure, main = mods[i])
}

## Frequency Models - Portfolio Balance

# BelgianMTPL
source("preprocessing/frequency/BelgianMTPL.R")
table(test$ClaimNb)

sum(test$ClaimNb)
mean(test$ClaimNb > 0)
(balance_belgian <- apply(
    preds_test_pois_belgian, 2,
    function(a) (sum(a * test$Exposure) - sum(test$ClaimNb)) / sum(test$ClaimNb) * 100
)
)

# freMPL
source("preprocessing/frequency/freMPL.R")
table(test$ClaimNb)

sum(test$ClaimNb)
mean(test$ClaimNb > 0)
(balance_freMPL <- apply(
    preds_test_pois_frempl, 2,
    function(a) (sum(a * test$Exposure) - sum(test$ClaimNb)) / sum(test$ClaimNb) * 100
)
)

# freMTPL
source("preprocessing/frequency/freMTPL.R")
table(test$ClaimNb)

sum(test$ClaimNb)
mean(test$ClaimNb > 0)
(balance_freMTPL <- apply(
    preds_test_pois_fremtpl, 2,
    function(a) (sum(a * test$Exposure) - sum(test$ClaimNb)) / sum(test$ClaimNb) * 100
)
)

# pg15training9
source("preprocessing/frequency/pg15training9.R")
table(test$ClaimNb)

sum(test$ClaimNb)
mean(test$ClaimNb > 0)
(balance_pg15training <- apply(
    preds_test_pois_pg15training, 2,
    function(a) (sum(a * test$Exposure) - sum(test$ClaimNb)) / sum(test$ClaimNb) * 100
)
)

# swauto
source("preprocessing/frequency/swauto.R")
table(test$ClaimNb)

sum(test$ClaimNb)
mean(test$ClaimNb > 0)
(balance_swauto <- apply(
    preds_test_pois_swedish, 2,
    function(a) (sum(a * test$Exposure) - sum(test$ClaimNb)) / sum(test$ClaimNb) * 100
)
)

orders_algos <- rank(abs(balance_belgian))
orders_algos <- rbind(orders_algos, rank(abs(balance_freMTPL)))
orders_algos <- rbind(orders_algos, rank(abs(balance_freMPL)))
orders_algos <- rbind(orders_algos, rank(abs(balance_pg15training)))
orders_algos <- rbind(orders_algos, rank(abs(balance_swauto)))


mean_ranks <- colMeans(orders_algos)
names(mean_ranks) <- colnames(preds_test_pois_belgian)
mean_ranks
## Frequency Models - chi2 test

# BelgianMTPL
source("preprocessing/frequency/BelgianMTPL.R")
table(test$ClaimNb)
test$Nb_classes <- test$ClaimNb
test$Nb_classes[test$ClaimNb >= 3] <- "3+"

pvalues_belgian <- numeric(ncol(preds_test_pois_belgian))
names(pvalues_belgian) <- names(preds_test_pois_belgian)
for (i in 1:ncol(preds_test_pois_belgian))
{
    t1 <- (sum(test$Nb_classes == "0") -
        sum(dpois(0, preds_test_pois_belgian[, i] * test$Exposure)))^2 /
        sum(dpois(0, preds_test_pois_belgian[, 1] * test$Exposure))

    t2 <- (sum(test$Nb_classes == "1") -
        sum(dpois(1, preds_test_pois_belgian[, i] * test$Exposure)))^2 /
        sum(dpois(1, preds_test_pois_belgian[, i] * test$Exposure))

    t3 <- (sum(test$Nb_classes == "2") -
        sum(dpois(2, preds_test_pois_belgian[, i] * test$Exposure)))^2 /
        sum(dpois(2, preds_test_pois_belgian[, i] * test$Exposure))

    t4 <- (sum(test$Nb_classes == "3+") -
        sum(1 - ppois(2, preds_test_pois_belgian[, i] * test$Exposure)))^2 /
        sum(1 - ppois(2, preds_test_pois_belgian[, i] * test$Exposure))

    pvalues_belgian[i] <- pchisq(t1 + t2 + t3 + t4, 3, lower.tail = FALSE)
}

pvalues_belgian


# freMTPL
source("preprocessing/frequency/freMTPL.R")
table(test$ClaimNb)
test$Nb_classes <- test$ClaimNb
test$Nb_classes[test$ClaimNb >= 3] <- "3+"

pvalues_fremtpl <- numeric(ncol(preds_test_pois_fremtpl))
names(pvalues_fremtpl) <- names(preds_test_pois_fremtpl)
for (i in 1:ncol(preds_test_pois_fremtpl))
{
    t1 <- (sum(test$Nb_classes == "0") -
        sum(dpois(0, preds_test_pois_fremtpl[, i] * test$Exposure)))^2 /
        sum(dpois(0, preds_test_pois_fremtpl[, 1] * test$Exposure))

    t2 <- (sum(test$Nb_classes == "1") -
        sum(dpois(1, preds_test_pois_fremtpl[, i] * test$Exposure)))^2 /
        sum(dpois(1, preds_test_pois_fremtpl[, i] * test$Exposure))

    t3 <- (sum(test$Nb_classes == "2") -
        sum(dpois(2, preds_test_pois_fremtpl[, i] * test$Exposure)))^2 /
        sum(dpois(2, preds_test_pois_fremtpl[, i] * test$Exposure))

    t4 <- (sum(test$Nb_classes == "3+") -
        sum(1 - ppois(2, preds_test_pois_fremtpl[, i] * test$Exposure)))^2 /
        sum(1 - ppois(2, preds_test_pois_fremtpl[, i] * test$Exposure))

    pvalues_fremtpl[i] <- pchisq(t1 + t2 + t3 + t4, 3, lower.tail = FALSE)
}

pvalues_fremtpl

# freMPL
source("preprocessing/frequency/freMPL.R")
table(test$ClaimNb)
test$Nb_classes <- test$ClaimNb
test$Nb_classes[test$ClaimNb >= 4] <- "4+"

pvalues_frempl <- numeric(ncol(preds_test_pois_frempl))
names(pvalues_frempl) <- names(preds_test_pois_frempl)
for (i in 1:ncol(preds_test_pois_frempl))
{
    t1 <- (sum(test$Nb_classes == "0") -
        sum(dpois(0, preds_test_pois_frempl[, i] * test$Exposure)))^2 /
        sum(dpois(0, preds_test_pois_frempl[, 1] * test$Exposure))

    t2 <- (sum(test$Nb_classes == "1") -
        sum(dpois(1, preds_test_pois_frempl[, i] * test$Exposure)))^2 /
        sum(dpois(1, preds_test_pois_frempl[, i] * test$Exposure))

    t3 <- (sum(test$Nb_classes == "2") -
        sum(dpois(2, preds_test_pois_frempl[, i] * test$Exposure)))^2 /
        sum(dpois(2, preds_test_pois_frempl[, i] * test$Exposure))

    t4 <- (sum(test$Nb_classes == "3") -
        sum(dpois(3, preds_test_pois_frempl[, i] * test$Exposure)))^2 /
        sum(dpois(3, preds_test_pois_frempl[, i] * test$Exposure))
    t5 <- (sum(test$Nb_classes == "4+") -
        sum(1 - ppois(3, preds_test_pois_frempl[, i] * test$Exposure)))^2 /
        sum(1 - ppois(3, preds_test_pois_frempl[, i] * test$Exposure))

    pvalues_frempl[i] <- pchisq(t1 + t2 + t3 + t4 + t5, 4, lower.tail = FALSE)
}

pvalues_frempl


# pg15training
source("preprocessing/frequency/pg15training9.R")
table(test$ClaimNb)
test$Nb_classes <- test$ClaimNb
test$Nb_classes[test$ClaimNb >= 3] <- "3+"

pvalues_pg15training <- numeric(ncol(preds_test_pois_pg15training))
names(pvalues_pg15training) <- names(preds_test_pois_pg15training)
for (i in 1:ncol(preds_test_pois_pg15training))
{
    t1 <- (sum(test$Nb_classes == "0") -
        sum(dpois(0, preds_test_pois_pg15training[, i] * test$Exposure)))^2 /
        sum(dpois(0, preds_test_pois_pg15training[, 1] * test$Exposure))

    t2 <- (sum(test$Nb_classes == "1") -
        sum(dpois(1, preds_test_pois_pg15training[, i] * test$Exposure)))^2 /
        sum(dpois(1, preds_test_pois_pg15training[, i] * test$Exposure))

    t3 <- (sum(test$Nb_classes == "2") -
        sum(dpois(2, preds_test_pois_pg15training[, i] * test$Exposure)))^2 /
        sum(dpois(2, preds_test_pois_pg15training[, i] * test$Exposure))

    t4 <- (sum(test$Nb_classes == "3+") -
        sum(1 - ppois(2, preds_test_pois_pg15training[, i] * test$Exposure)))^2 /
        sum(1 - ppois(2, preds_test_pois_pg15training[, i] * test$Exposure))

    pvalues_pg15training[i] <- pchisq(t1 + t2 + t3 + t4, 3, lower.tail = FALSE)
}

pvalues_pg15training

# swauto
source("preprocessing/frequency/swauto.R")
table(test$ClaimNb)
test$Nb_classes <- test$ClaimNb
test$Nb_classes[test$ClaimNb >= 2] <- "2+"

pvalues_swedish <- numeric(ncol(preds_test_pois_swedish))
names(pvalues_swedish) <- names(preds_test_pois_swedish)
for (i in 1:ncol(preds_test_pois_swedish))
{
    t1 <- (sum(test$Nb_classes == "0") -
        sum(dpois(0, preds_test_pois_swedish[, i] * test$Exposure)))^2 /
        sum(dpois(0, preds_test_pois_swedish[, 1] * test$Exposure))

    t2 <- (sum(test$Nb_classes == "1") -
        sum(dpois(1, preds_test_pois_swedish[, i] * test$Exposure)))^2 /
        sum(dpois(1, preds_test_pois_swedish[, i] * test$Exposure))

    t3 <- (sum(test$Nb_classes == "2+") -
        sum(dpois(2, preds_test_pois_swedish[, i] * test$Exposure)))^2 /
        sum(dpois(2, preds_test_pois_swedish[, i] * test$Exposure))

    pvalues_swedish[i] <- pchisq(t1 + t2 + t3, 2, lower.tail = FALSE)
}

pvalues_swedish


## Frequency models - visual calibration

mods_pois <- c(
    "GLM", "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "cyc.GBM", "EGBM", "GAMLSS"
)

n_models <- length(mods_pois)

dark2_colors <- c(brewer.pal(8, "Dark2"), "blue", "red", "cyan")
extended_colors <- rep(dark2_colors, length.out = n_models)


color_linetype_map <- data.frame(
    model = mods_pois,
    color = extended_colors,
    linetype = ifelse(duplicated(extended_colors), "dashed", "solid")
)

# BelgianMTPL

source("preprocessing/frequency/BelgianMTPL.R")
qq <- apply(
    preds_test_pois_belgian, 2,
    function(a) quantile(a * test$Exposure, probs = c(0.1, 0.9))
)

expo_quantile <- test$Exposure[((preds_test_pois_belgian[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_belgian[, 1] * test$Exposure) <= qq[2, 1])]

preds_quantile <- preds_test_pois_belgian[((preds_test_pois_belgian[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_belgian[, 1] * test$Exposure) <= qq[2, 1]), ] * expo_quantile

claimnb_quantile <- test$ClaimNb[((preds_test_pois_belgian[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_belgian[, 1] * test$Exposure) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_pois <- colnames(preds_test_pois_belgian)

belgian_bins <- data.frame()
for (i in seq(length(mods_pois)))
{
    result <- data.frame(claimnb_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(claimnb_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_pois_fremtpl)[i]

    belgian_bins <- rbind(belgian_bins, result)
}

cali_belgian <- ggplot(belgian_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0.05, 0.32) +
    ylim(0.05, 0.32) +
    labs(
        title = "BelgianMTPL", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )


# freMTPL
source("preprocessing/frequency/freMTPL.R")
qq <- apply(
    preds_test_pois_fremtpl, 2,
    function(a) quantile(a * test$Exposure, probs = c(0.1, 0.9))
)

expo_quantile <- test$Exposure[((preds_test_pois_fremtpl[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_fremtpl[, 1] * test$Exposure) <= qq[2, 1])]

preds_quantile <- preds_test_pois_fremtpl[((preds_test_pois_fremtpl[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_fremtpl[, 1] * test$Exposure) <= qq[2, 1]), ] * expo_quantile

claimnb_quantile <- test$ClaimNb[((preds_test_pois_fremtpl[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_fremtpl[, 1] * test$Exposure) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_pois <- colnames(preds_test_pois_fremtpl)

fremtpl_bins <- data.frame()
for (i in seq(length(mods_pois)))
{
    result <- data.frame(claimnb_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(claimnb_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_pois_fremtpl)[i]

    fremtpl_bins <- rbind(fremtpl_bins, result)
}

cali_fremtpl <- ggplot(fremtpl_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0, 0.125) +
    ylim(0, 0.125) +
    labs(
        title = "freMTPL", col = "Model",
        x = "", y = "Observed frequency"
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

# freMPL
source("preprocessing/frequency/freMPL.R")
qq <- apply(
    preds_test_pois_frempl, 2,
    function(a) quantile(a * test$Exposure, probs = c(0.1, 0.9))
)

expo_quantile <- test$Exposure[((preds_test_pois_frempl[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_frempl[, 1] * test$Exposure) <= qq[2, 1])]

preds_quantile <- preds_test_pois_frempl[((preds_test_pois_frempl[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_frempl[, 1] * test$Exposure) <= qq[2, 1]), ] * expo_quantile

claimnb_quantile <- test$ClaimNb[((preds_test_pois_frempl[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_frempl[, 1] * test$Exposure) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 13)

bins <- a$breaks

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_pois <- colnames(preds_test_pois_frempl)

frempl_bins <- data.frame()
for (i in seq(length(mods_pois)))
{
    result <- data.frame(claimnb_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(claimnb_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_pois_fremtpl)[i]

    frempl_bins <- rbind(frempl_bins, result)
}

cali_frempl <- ggplot(frempl_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0, 0.6) +
    ylim(0, 0.6) +
    labs(
        title = "freMPL", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

# pg15training
source("preprocessing/frequency/pg15training9.R")
qq <- apply(
    preds_test_pois_pg15training, 2,
    function(a) quantile(a * test$Exposure, probs = c(0.1, 0.9))
)

expo_quantile <- test$Exposure[((preds_test_pois_pg15training[, 7] * test$Exposure) >= qq[1, 7]) &
    ((preds_test_pois_pg15training[, 7] * test$Exposure) <= qq[2, 7])]

preds_quantile <- preds_test_pois_pg15training[((preds_test_pois_pg15training[, 7] * test$Exposure) >= qq[1, 7]) &
    ((preds_test_pois_pg15training[, 7] * test$Exposure) <= qq[2, 7]), ] * expo_quantile

claimnb_quantile <- test$ClaimNb[((preds_test_pois_pg15training[, 7] * test$Exposure) >= qq[1, 7]) &
    ((preds_test_pois_pg15training[, 7] * test$Exposure) <= qq[2, 7])]

a <- hist(preds_quantile[, 7])[1:10]

bins <- c(a$breaks[1:10], 0.35)
bins <- c(0.06, 0.08, 0.10, 0.12, 0.14, 0.16, 0.35)
preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_pois <- colnames(preds_test_pois_pg15training)

pg15training_bins <- data.frame()
for (i in seq(length(mods_pois)))
{
    result <- data.frame(claimnb_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(claimnb_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_pois_fremtpl)[i]

    pg15training_bins <- rbind(pg15training_bins, result)
}

(cali_pg15training <- ggplot(pg15training_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0, 0.25) +
    ylim(0, 0.25) +
    labs(
        title = "pg15training", col = "Model",
        x = "", y = ""
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    ))

# swauto
source("preprocessing/frequency/swauto.R")
qq <- apply(
    preds_test_pois_swedish, 2,
    function(a) quantile(a * test$Exposure, probs = c(0.1, 0.9))
)

expo_quantile <- test$Exposure[((preds_test_pois_swedish[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_swedish[, 1] * test$Exposure) <= qq[2, 1])]

preds_quantile <- preds_test_pois_swedish[((preds_test_pois_swedish[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_swedish[, 1] * test$Exposure) <= qq[2, 1]), ] * expo_quantile

claimnb_quantile <- test$ClaimNb[((preds_test_pois_swedish[, 1] * test$Exposure) >= qq[1, 1]) &
    ((preds_test_pois_swedish[, 1] * test$Exposure) <= qq[2, 1])]

a <- hist(preds_quantile[, 1], nclass = 9)

bins <- c(0, 0.005, 0.01, 0.015, 0.025, 0.03)

preds_quantile <- data.frame(cbind(preds_quantile,
    "bin" = cut(preds_quantile[, 1],
        breaks = bins
    )
))

mods_pois <- colnames(preds_test_pois_swedish)

swedish_bins <- data.frame()
for (i in seq(length(mods_pois)))
{
    result <- data.frame(claimnb_quantile, preds_quantile$bin,
        pred = preds_quantile[, i]
    ) %>%
        group_by(preds_quantile.bin) %>%
        summarise(
            EY = sum(claimnb_quantile) / n(), n_gamma = n(),
            mean_pred = mean(pred), .groups = "drop"
        )
    result$mod <- colnames(preds_test_pois_fremtpl)[i]

    swedish_bins <- rbind(swedish_bins, result)
}

(cali_swedish <- ggplot(swedish_bins, aes(x = mean_pred, y = EY, col = mod)) +
    geom_line(alpha = 0.5, linewidth = 1) +
    geom_point(alpha = 0.8) +
    geom_abline(slope = 1, intercept = 0) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    coord_fixed(1) +
    xlim(0, 0.03) +
    ylim(0, 0.03) +
    labs(
        title = "swauto", col = "Model",
        x = "", y = "Observed frequency"
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    ))

blank <- ggplot() +
    theme_void()

global <- ggarrange(cali_fremtpl,
    cali_frempl,
    cali_belgian,
    cali_swedish,
    cali_pg15training, blank,
    ncol = 3, nrow = 2, common.legend = TRUE
) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    )

(final_cali_pois <- annotate_figure(global,
    bottom = text_grob("Predicted frequency", size = 12)
)
)
ggsave("calibrationfreq_rebalgamlss.pdf", final_cali_pois,
    height = 6, width = 8
)
