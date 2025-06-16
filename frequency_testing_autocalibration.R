#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.
library(viridis)
library(RColorBrewer)
library(ggplot2)
library(ggpubr)
library(tidyr)

## Predictions rebalanced
load("predictions/preds_test_pois_REBALgamlss.RData")
preds_test_pois_belgian <- preds_test_pois_belgian_rebalok
preds_test_pois_frempl <- preds_test_pois_frempl_rebalok
preds_test_pois_fremtpl <- preds_test_pois_freMTPL_rebalok
preds_test_pois_pg15training <- preds_test_pois_pg15training_rebalok
preds_test_pois_swedish <- preds_test_pois_swedish_rebalok

### Applying the procedure in Section 4 of Denuit et al. (2024)
### https://doi.org/10.1016/j.insmatheco.2024.04.003

## F-1 pred
fminus1 <- function(m, alpha)
{
    sort(m)[ceiling(alpha * length(m))]
}
## An(alpha)

an <- function(alpha, obs, pred)
{
    n <- length(obs)
    fm1 <- fminus1(pred, alpha)
    sum((obs - pred) * (pred <= fm1)) / sqrt(n)
}

## Delta alpha, An, Ub
delta <- function(alpha, an, fm1, ub, obs, pred)
{
    n <- length(obs)
    sum(((obs - pred) * (pred <= fm1) - an / sqrt(n)) * ub) / sqrt(n)
}

#### Poisson

### BelgianMTPL
source("preprocessing/frequency/BelgianMTPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$ClaimNb)
set.seed(1001)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_pois_belgian))
for (j in 1:ncol(preds_test_pois_belgian))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_pois_belgian[, j] * test$Exposure)

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$ClaimNb,
                     pred = preds_test_pois_belgian[, j] * test$Exposure)
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$ClaimNb,
                                                               preds_test_pois_belgian[, j] *
                                                                   test$Exposure))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_pois_belgian)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_pois_belgian[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_pois_belgian)
pval_vec

pvalues_pois <- data.frame("Belgian" = pval_vec)

### freMPL
source("preprocessing/frequency/freMPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$ClaimNb)
set.seed(1341)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_pois_frempl))
for (j in 1:ncol(preds_test_pois_frempl))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_pois_frempl[, j] * test$Exposure)

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$ClaimNb,
                     pred = preds_test_pois_frempl[, j] * test$Exposure)
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$ClaimNb,
                                                               preds_test_pois_frempl[, j] *
                                                                   test$Exposure))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_pois_frempl)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_pois_frempl[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_pois_frempl)
pval_vec

pvalues_pois <- cbind(pvalues_pois, "frempl" = pval_vec)


### freMTPL
source("preprocessing/frequency/freMTPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$ClaimNb)
set.seed(133451)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_pois_fremtpl))
for (j in 1:ncol(preds_test_pois_fremtpl))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_pois_fremtpl[, j] * test$Exposure)

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$ClaimNb,
                     pred = preds_test_pois_fremtpl[, j] * test$Exposure)
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$ClaimNb,
                                                               preds_test_pois_fremtpl[, j] *
                                                                   test$Exposure))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_pois_fremtpl)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_pois_fremtpl)[j])
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_pois_fremtpl)
pval_vec

pvalues_pois <- cbind(pvalues_pois, "freMTPL" = pval_vec)

### pg15training
source("preprocessing/frequency/pg15training9.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$ClaimNb)
set.seed(11)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_pois_pg15training))
for (j in 1:ncol(preds_test_pois_fremtpl))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_pois_pg15training[, j] * test$Exposure)

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$ClaimNb,
                     pred = preds_test_pois_pg15training[, j] * test$Exposure)
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$ClaimNb,
                                                               preds_test_pois_pg15training[, j] *
                                                                   test$Exposure))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_pois_pg15training)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_pois_pg15training)[j])
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_pois_pg15training)
pval_vec

pvalues_pois <- cbind(pvalues_pois, "pg15training" = pval_vec)


### Swedish
source("preprocessing/frequency/swauto.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$ClaimNb)
set.seed(11)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_pois_swedish))
for (j in 1:ncol(preds_test_pois_swedish))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_pois_swedish[, j] * test$Exposure)

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$ClaimNb,
                     pred = preds_test_pois_swedish[, j] * test$Exposure)
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$ClaimNb,
                                                               preds_test_pois_swedish[, j] *
                                                                   test$Exposure))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_pois_swedish)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_pois_swedish)[j])
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_pois_swedish)
pval_vec

pvalues_pois <- cbind(pvalues_pois, "Swedish" = pval_vec)