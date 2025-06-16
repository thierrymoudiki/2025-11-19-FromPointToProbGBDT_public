#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.
library(viridis)
library(RColorBrewer)
library(ggplot2)
library(ggpubr)
library(tidyr)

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

#### Lognormal

### BelgianMTPL
source("preprocessing/severity/BelgianMTPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(1001)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_LN_belgian))
for (j in 1:ncol(preds_test_LN_belgian))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_LN_belgian[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_LN_belgian[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_LN_belgian[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_LN_belgian)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_LN_belgian[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_LN_belgian)
pval_vec

pvalues <- data.frame("Belgian" = pval_vec)

### Emcien
source("preprocessing/severity/emcien.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(1024)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_LN_emcien))
for (j in 1:ncol(preds_test_LN_emcien))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_LN_emcien[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_LN_emcien[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_LN_emcien[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_LN_emcien)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_LN_emcien[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_LN_emcien)
pval_vec

pvalues <- cbind(pvalues, "Emcien" = pval_vec)


### freMTPL
source("preprocessing/severity/freMTPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(24)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_LN_freMTPL))
for (j in 1:ncol(preds_test_LN_freMTPL))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_LN_freMTPL[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_LN_freMTPL[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_LN_freMTPL[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_LN_freMTPL)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_LN_freMTPL[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_LN_freMTPL)
pval_vec

pvalues <- cbind(pvalues, "freMTPL" = pval_vec)

### pg15training
source("preprocessing/severity/pg15training.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(134)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_LN_pg15training))
for (j in 1:ncol(preds_test_LN_pg15training))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_LN_pg15training[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_LN_pg15training[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_LN_pg15training[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_LN_pg15training)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_LN_pg15training[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_LN_pg15training)
pval_vec

pvalues <- cbind(pvalues, "pg15training" = pval_vec)


### WorkComp
source("preprocessing/severity/WorkComp.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(15334)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_LN_workcomp))
for (j in 1:ncol(preds_test_LN_workcomp))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_LN_workcomp[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_LN_workcomp[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_LN_workcomp[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_LN_workcomp)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_LN_workcomp[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_LN_workcomp)
pval_vec

pvalues <- cbind(pvalues, "workcomp" = pval_vec)

##### Gamma

### BelgianMTPL
source("preprocessing/severity/BelgianMTPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(1001)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_gamma_belgian))
for (j in 1:ncol(preds_test_gamma_belgian))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_gamma_belgian[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_gamma_belgian[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_gamma_belgian[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_gamma_belgian)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_gamma_belgian[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_gamma_belgian)
pval_vec

pvalues_gamma <- data.frame("Belgian" = pval_vec)

### Emcien
source("preprocessing/severity/emcien.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(1024)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_gamma_emcien))
for (j in 1:ncol(preds_test_gamma_emcien))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_gamma_emcien[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_gamma_emcien[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_gamma_emcien[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_gamma_emcien)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_gamma_emcien[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_gamma_emcien)
pval_vec

pvalues_gamma <- cbind(pvalues_gamma, "Emcien" = pval_vec)


### freMTPL
source("preprocessing/severity/freMTPL.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(24)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_gamma_freMTPL))
for (j in 1:ncol(preds_test_gamma_freMTPL))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_gamma_freMTPL[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_gamma_freMTPL[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_gamma_freMTPL[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_gamma_freMTPL)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_gamma_freMTPL[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_gamma_freMTPL)
pval_vec

pvalues_gamma <- cbind(pvalues_gamma, "freMTPL" = pval_vec)

### pg15training
source("preprocessing/severity/pg15training.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(134)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_gamma_pg15training))
for (j in 1:ncol(preds_test_gamma_pg15training))
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_gamma_pg15training[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_gamma_pg15training[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_gamma_pg15training[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_gamma_pg15training)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_gamma_pg15training[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_gamma_pg15training)
pval_vec

pvalues_gamma <- cbind(pvalues_gamma, "pg15training" = pval_vec)


### WorkComp
source("preprocessing/severity/WorkComp.R")

alpha <- seq(0.01, 1, by = 0.01)
B <- 1000
n <- length(test$Total.Claim.Amount)
set.seed(15334)
matU <-matrix(rnorm(B * n), ncol = B)


# delta for each alpha for one sample b
pval_vec <- numeric(ncol(preds_test_gamma_workcomp))
for (j in 11)
{
    # Quantile function for each alpha
    fm1 <- sapply(alpha, fminus1, m = preds_test_gamma_workcomp[, j])

    # An for each alpha
    an_vec <- sapply(alpha, an, obs = test$Total.Claim.Amount,
                     pred = preds_test_gamma_workcomp[, j])
    results_maxmax <- numeric(B)
    for (i in 1:B)
    {
        start <- Sys.time()
        delta_vec <- sapply(1:length(alpha), function(a) delta(alpha[a], an_vec[a],
                                                               fm1[a],
                                                               matU[, i],
                                                               test$Total.Claim.Amount,
                                                               preds_test_gamma_workcomp[, j]))

        results_maxmax[i] <- max(abs(delta_vec)) > max(abs(an_vec))
        end <- Sys.time()
        print(paste0("Algo: ",colnames(preds_test_gamma_workcomp)[j],
                     " Iter: ", i,
                     " Progress: ", i/B,
                     " Time: ", end-start,
                     " Result: ", results_maxmax[i]))
    }

    print(colnames(preds_test_gamma_workcomp[j]))
    (pval_vec[j] <- mean(results_maxmax))
}

names(pval_vec) <- colnames(preds_test_gamma_workcomp)
pval_vec

pvalues_gamma <- cbind(pvalues_gamma, "workcomp" = pval_vec)