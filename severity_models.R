#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Generic model training and evaluation - severity

# Packages
library(caret)
library(tidyverse)
library(MetricsWeighted)
library(reticulate)
library(scoringRules)
library(gbm3)
library(xgboost)
library(lightgbm)
library(catboost)
library(mgcv)
library(gamlss)

# data
dataset <- "Emcien" # Input dataset
source(paste0("preprocessing/severity/", dataset, ".R"))
resp <- which(colnames(train) == "Total.Claim.Amount")

print("Data ok")

loglik_gamma_mualpha <- function(x, mu, alpha) {
    sum(alpha * log(alpha / mu) + (alpha - 1) * log(x) - alpha / mu * x -
        log(base::gamma(alpha)))
}


# GBM - Lognormal
print("GBM Lognormal")
# GBM: computational efficiency
print("Computational efficiency")
debut <- Sys.time()
set.seed(20231105, sample.kind = "Rejection")

mod.gbm_LN_time <- gbm3::gbm(log(Total.Claim.Amount) ~ .,
    data = train,
    distribution = "gaussian",
    n.trees = 1000,
    interaction.depth = 5,
    n.minobsinnode = 5,
    shrinkage = 0.01,
    bag.fraction = 1,
    train.fraction = 1,
    mFeatures = dim(train)[2] - 1
)

end <- Sys.time()

time.gbm_LN_final <- end - debut

times <- time.gbm_LN_final
names(times) <- "GBM-LN"

# GBM: predictions
print("Tuning and predictions")
set.seed(2536)
valid.indices <- sample(1:nrow(train), 0.2 * nrow(train), FALSE)
entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]
gbmGrille <- expand.grid(
    interaction.depth = c(3, 5, 7),
    shrinkage = 0.01,
    n.minobsinnode = floor(0.01 * nrow(train))
)

ntrees <- seq(100, 2000, by = 200)
rmse_iter <- matrix(numeric(nrow(gbmGrille) * length(ntrees)),
    ncol = length(ntrees)
)


for (i in 1:nrow(gbmGrille))
{
    gbm_iter <- gbm3::gbm(I(log(Total.Claim.Amount)) ~ .,
        distribution = "gaussian",
        n.trees = 2000,
        interaction.depth = gbmGrille[i, 1],
        shrinkage = 0.01,
        n.minobsinnode = floor(0.01 * nrow(train)),
        data = entr_hyp, bag.fraction = 0.75
    )
    prevs_iter <- sapply(ntrees, function(a) {
        predict(gbm_iter, valid,
            n.trees = a
        )
    })

    gbmGrille[i, ]
    (rmse_iter[i, ] <- apply(
        prevs_iter, 2,
        function(a) RMSE(a, I(log(valid$Total.Claim.Amount)))
    ))
}

which(rmse_iter == min(rmse_iter), arr.ind = TRUE)
best_treen_gbm_LN <- ntrees[which(rmse_iter == min(rmse_iter), arr.ind = TRUE)[2]]
best_gbm_LN <- gbmGrille[which(rmse_iter == min(rmse_iter), arr.ind = TRUE)[1], ]
set.seed(20231105, sample.kind = "Rejection")
mod.gbm_LN_final <- gbm3::gbm(I(log(Total.Claim.Amount)) ~ .,
    data = train,
    distribution = "gaussian",
    n.trees = ntrees[which(rmse_iter == min(rmse_iter),
        arr.ind = TRUE
    )[2]],
    interaction.depth = as.integer(best_gbm_LN[1]),
    n.minobsinnode = floor(0.01 * nrow(train)),
    shrinkage = 0.01,
    bag.fraction = 0.75,
    mFeatures = dim(train)[2] - 1
)

# save(mod.gbm_LN_final, file = paste0("models/severity/", dataset, "/gbm_LN.RData"))

pred_log.gbm.ln <- predict(mod.gbm_LN_final,
    newdata = test,
    ntrees[which(rmse_iter == min(rmse_iter),
        arr.ind = TRUE
    )[2]]
)

pred_log_train.gbm.ln <- predict(mod.gbm_LN_final,
    newdata = train,
    ntrees[which(rmse_iter == min(rmse_iter),
        arr.ind = TRUE
    )[2]]
)

sigma <- sqrt(mean((pred_log_train.gbm.ln - mean(log(train$Total.Claim.Amount)))^2))
pred_test.gbm.ln <- exp(pred_log.gbm.ln + sigma^2 / 2)
pred_train.gbm_ln <- exp(pred_log_train.gbm.ln + sigma^2 / 2)

preds_train_LN <- data.frame("GBM" = pred_train.gbm_ln)
preds_test_LN <- data.frame("GBM" = pred_test.gbm.ln)

preds_log_train_LN <- data.frame("GBM" = pred_log_train.gbm.ln)
preds_log_test_LN <- data.frame("GBM" = pred_log.gbm.ln)

sigma_global <- data.frame("GBM" = sigma)

# GBM - Gamma
print("GBM Gamma")
# GBM: computational efficiency
print("Computational efficiency")

debut <- Sys.time()
mod.gbm.gamma.time <- gbm3::gbm(Total.Claim.Amount ~ .,
    data = train,
    distribution = "gamma",
    n.trees = 1000,
    interaction.depth = 5,
    n.minobsinnode = 5,
    shrinkage = 0.01,
    bag.fraction = 1,
    train.fraction = 1,
    mFeatures = dim(train)[2] - 1
)

end <- Sys.time()

time.gbm.gamma <- end - debut

times <- c(times, "GBM-Gamma" = time.gbm.gamma)

# GBM: predictions
print("Tuning and predictions")
set.seed(2536)
valid.indices <- sample(1:nrow(train), 0.2 * nrow(train), FALSE)
entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]
gbmGrille <- expand.grid(
    interaction.depth = c(3, 5, 7),
    shrinkage = 0.01,
    n.minobsinnode = floor(0.01 * nrow(train))
)

ntrees <- seq(100, 2000, by = 200)
dev_iter <- matrix(numeric(nrow(gbmGrille) * length(ntrees)), ncol = length(ntrees))

for (i in 1:nrow(gbmGrille))
{
    gbm_iter <- gbm3::gbm(Total.Claim.Amount ~ .,
        distribution = "gamma",
        n.trees = 2000,
        interaction.depth = gbmGrille[i, 1],
        shrinkage = 0.01,
        n.minobsinnode = floor(0.01 * nrow(train)),
        data = entr_hyp, bag.fraction = 0.75
    )
    prevs_iter <- sapply(ntrees, function(a) predict(gbm_iter, valid, n.trees = a))

    gbmGrille[i, ]
    (dev_iter[i, ] <- apply(
        prevs_iter, 2,
        function(a) deviance_gamma(valid$Total.Claim.Amount, a)
    ))
}

which(dev_iter == min(dev_iter), arr.ind = TRUE)
best_treen_gbm_gamma <- ntrees[which(dev_iter == min(dev_iter), arr.ind = TRUE)[2]]
best_gbm_gamma <- gbmGrille[which(dev_iter == min(dev_iter), arr.ind = TRUE)[1], ]
set.seed(588698)
mod.gbm.gamma <- gbm3::gbm(Total.Claim.Amount ~ .,
    data = train,
    distribution = "gamma",
    n.trees = ntrees[which(dev_iter == min(dev_iter),
        arr.ind = TRUE
    )[2]],
    interaction.depth = as.integer(gbmGrille[which(dev_iter == min(dev_iter),
        arr.ind = TRUE
    )[1], ][1]),
    n.minobsinnode = floor(0.01 * nrow(train)),
    shrinkage = 0.01,
    bag.fraction = 0.75,
    mFeatures = dim(train)[2] - 1
)

# save(mod.gbm.gamma, file = paste0("models/severity/", dataset, "/gbm_gamma.RData"))

pred.gbm.gamma_test <- predict(mod.gbm.gamma, test,
    ntrees[which(dev_iter == min(dev_iter),
        arr.ind = TRUE
    )[2]],
    type = "response"
)

pred.gbm.gamma_train <- predict(mod.gbm.gamma, train,
    ntrees[which(dev_iter == min(dev_iter),
        arr.ind = TRUE
    )[2]],
    type = "response"
)

preds_train_gamma <- data.frame("GBM" = pred.gbm.gamma_train)
preds_test_gamma <- data.frame("GBM" = pred.gbm.gamma_test)

alpha_global <- data.frame("GBM" = optimize(
    function(a) {
        -loglik_gamma_mualpha(train$Total.Claim.Amount,
            mu = pred.gbm.gamma_train, a
        )
    },
    c(0.01, 20)
)$minimum)

# XGBoost - Lognormal
print("XGBoost Lognormal")
# XGBoost: computational efficiency
print("Computational efficiency")
input_x_sev <- model.matrix(I(log(Total.Claim.Amount)) ~ .,
    data = train
)
test_x_sev <- model.matrix(I(log(Total.Claim.Amount)) ~ .,
    data = test
)

xgbMatrix_sev <- xgb.DMatrix(input_x_sev,
    label = log(train$Total.Claim.Amount)
)
xgbMatrix_sev_test <- xgb.DMatrix(test_x_sev)

debut <- Sys.time()
param <- list(
    objective = "reg:squarederror",
    max_depth = 5,
    eta = 0.01,
    gamma = 0.1,
    subsample = 0.75,
    colsample_bytree = 0.75,
    min_child_weight = 5,
    nrounds = 1000
)

set.seed(125, sample.kind = "Rejection")

mod.xgb_LN_final <- xgboost(
    data = xgbMatrix_sev, params = param,
    nrounds = 1000, verbose = F
)
end <- Sys.time()

time.xgb_LN_final <- end - debut

times <- c(times, "XGBoost-LN" = time.xgb_LN_final)

# XGBoost: predictions
print("Tuning and predictions")
input_entr_sev <- model.matrix(I(log(Total.Claim.Amount)) ~ .,
    data = entr_hyp
)
test_valid_sev <- model.matrix(I(log(Total.Claim.Amount)) ~ .,
    data = valid
)


xgbMatrix_entr_sev <- xgb.DMatrix(input_entr_sev,
    label = log(entr_hyp$Total.Claim.Amount)
)
xgbMatrix_entr_sev_test <- xgb.DMatrix(test_valid_sev)

xgbGrille <- expand.grid(
    eta = 0.01,
    gamma = c(0.01, 0.5, 1, 1.5),
    max_depth = c(3, 5, 7),
    nrounds = seq(100, 2000, by = 200),
    subsample = 0.75,
    colsample = 0.75,
    min_child_weight = floor(0.01 * nrow(train))
)

rmse_iter <- numeric(nrow(xgbGrille))


for (i in 1:nrow(xgbGrille))
{
    param <- list(
        objective = "reg:squarederror",
        max_depth = xgbGrille[i, 3],
        eta = 0.01,
        gamma = xgbGrille[i, 2],
        subsample = 0.75,
        colsample_bytree = 0.75,
        min_child_weight = floor(0.01 * nrow(train)),
        tree_method = "approx"
    )


    set.seed(125, sample.kind = "Rejection")

    mod.xgb_LN <- xgboost(
        data = xgbMatrix_entr_sev, params = param,
        nrounds = xgbGrille[i, 4], verbose = F
    )

    prevs_iter <- predict(mod.xgb_LN, xgbMatrix_entr_sev_test)


    rmse_iter[i] <- RMSE(prevs_iter, I(log(valid$Total.Claim.Amount)))
}

best_XGB_LN <- xgbGrille[which.min(rmse_iter), ]

param <- list(
    objective = "reg:squarederror",
    max_depth = xgbGrille[which.min(rmse_iter), 3],
    eta = 0.01,
    gamma = xgbGrille[which.min(rmse_iter), 2],
    subsample = 0.75,
    colsample_bytree = 0.75,
    min_child_weight = floor(0.01 * nrow(train)),
    tree_method = "approx"
)

set.seed(4225)

mod.xgb_LN_final <- xgboost(
    data = xgbMatrix_sev, params = param,
    nrounds = xgbGrille[which.min(rmse_iter), 4],
    verbose = F
)
# save(mod.xgb_LN_final, file = paste0("models/severity/", dataset, "/xgb_LN.RData"))
pred_log.xgb.ln <- predict(mod.xgb_LN_final, newdata = xgbMatrix_sev_test)

pred_log_train.xgb.ln <- predict(mod.xgb_LN_final, newdata = xgbMatrix_sev)

sigma <- sqrt(mean((pred_log_train.xgb.ln - mean(log(train$Total.Claim.Amount)))^2))
pred_test.xgb.ln <- exp(pred_log.xgb.ln + sigma^2 / 2)
pred_train.xgb_ln <- exp(pred_log_train.xgb.ln + sigma^2 / 2)

preds_train_LN <- cbind(preds_train_LN, "XGBoost" = pred_train.xgb_ln)
preds_test_LN <- cbind(preds_test_LN, "XGBoost" = pred_test.xgb.ln)

preds_log_train_LN <- cbind(preds_log_train_LN, "XGBoost" = pred_log_train.xgb.ln)
preds_log_test_LN <- cbind(preds_log_test_LN, "XGBoost" = pred_log.xgb.ln)

sigma_global <- cbind(sigma_global, "XGBoost" = sigma)

# XGBoost - Gamma
print("XGBoost Gamma")

input_x_sev <- model.matrix(Total.Claim.Amount ~ .,
    data = train
)
test_x_sev <- model.matrix(Total.Claim.Amount ~ .,
    data = test
)

xgbMatrix_sev <- xgb.DMatrix(input_x_sev, label = train$Total.Claim.Amount)
xgbMatrix_sev_test <- xgb.DMatrix(test_x_sev)

# XGBoost: computational efficiency
print("Computational efficiency")

debut <- Sys.time()
param <- list(
    objective = "reg:gamma",
    max_depth = 5,
    eta = 0.01,
    gamma = 0.1,
    subsample = 0.75,
    colsample_bytree = 0.75,
    min_child_weight = 5,
    nrounds = 1000,
    tree_method = "approx"
)


set.seed(125, sample.kind = "Rejection")

mod.xgb_GAMMA_final <- xgboost(
    data = xgbMatrix_sev, params = param,
    nrounds = 1000, verbose = F
)

end <- Sys.time()

time.xgb_gamma_final <- end - debut

times <- c(times, "XGBoost-Gamma" = time.xgb_gamma_final)

# XGBoost: predictions
print("Tuning and predictions")
entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]
input_entr_sev <- model.matrix(Total.Claim.Amount ~ .,
    data = entr_hyp
)
test_valid_sev <- model.matrix(Total.Claim.Amount ~ .,
    data = valid
)

xgbMatrix_entr_sev <- xgb.DMatrix(input_entr_sev,
    label = entr_hyp$Total.Claim.Amount
)
xgbMatrix_entr_sev_test <- xgb.DMatrix(test_valid_sev)

xgbGrille <- expand.grid(
    eta = 0.01,
    gamma = c(0.01, 0.5, 1, 1.5),
    max_depth = c(3, 5, 7),
    nrounds = seq(100, 2000, by = 200),
    subsample = 0.75,
    colsample = 0.75,
    min_child_weight = floor(0.01 * nrow(train))
)

dev_iter <- numeric(nrow(xgbGrille))


for (i in 1:nrow(xgbGrille))
{
    param <- list(
        objective = "reg:gamma",
        max_depth = xgbGrille[i, 3],
        eta = 0.01,
        gamma = xgbGrille[i, 2],
        subsample = 0.75,
        colsample_bytree = 0.75,
        min_child_weight = floor(0.01 * nrow(train)),
        tree_method = "approx"
    )



    set.seed(125, sample.kind = "Rejection")

    mod.xgb_GAMMA <- xgboost(
        data = xgbMatrix_entr_sev, params = param,
        nrounds = xgbGrille[i, 4], verbose = F
    )

    prevs_iter <- predict(mod.xgb_GAMMA, xgbMatrix_entr_sev_test)


    dev_iter[i] <- deviance_gamma(valid$Total.Claim.Amount, prevs_iter)
}

best_XGB_GAMMA <- xgbGrille[which.min(dev_iter), ]

set.seed(125, sample.kind = "Rejection")
param <- list(
    objective = "reg:gamma",
    max_depth = xgbGrille[which.min(dev_iter), 3],
    eta = 0.01,
    gamma = xgbGrille[which.min(dev_iter), 2],
    subsample = 0.75,
    colsample_bytree = 0.75,
    min_child_weight = floor(0.01 * nrow(train)),
    tree_method = "approx"
)

mod.xgb_GAMMA_final <- xgboost(
    data = xgbMatrix_sev, params = param,
    nrounds = xgbGrille[which.min(dev_iter), 4],
    verbose = F
)
# save(mod.xgb_GAMMA_final, file = paste0("models/severity/", dataset, "/xgb_gamma.RData"))

pred_finales.XGB.gamma <- predict(mod.xgb_GAMMA_final, xgbMatrix_sev_test)
pred_finales.XGB.gamma.train <- predict(mod.xgb_GAMMA_final, xgbMatrix_sev)

preds_train_gamma <- cbind(preds_train_gamma,
    "XGBoost" = pred_finales.XGB.gamma.train
)
preds_test_gamma <- cbind(preds_test_gamma,
    "XGBoost" = pred_finales.XGB.gamma
)

alpha_global <- cbind(alpha_global, "XGBoost" = optimize(
    function(a) {
        -loglik_gamma_mualpha(train$Total.Claim.Amount,
            mu = pred_finales.XGB.gamma.train, a
        )
    },
    c(0.01, 20)
)$minimum)
# LightGBM - Lognormal
print("LightGBM Lognormal")

conversion <- lgb.convert_with_rules(data = train[, -resp], rules = NULL)
train_conv <- conversion$data
test_conv <- lgb.convert_with_rules(data = test[, -resp], rules = conversion$rules)$data

categ_id <- names(conversion$rules) %>% sapply(function(n) {
    which(n == names(train_conv))
})


dtrain <- lgb.Dataset(train_conv %>% as.matrix(),
    label = train[, resp],
    categorical_feature = categ_id
)

dtest <- lgb.Dataset(test_conv %>% as.matrix(),
    label = test[, resp],
    categorical_feature = categ_id
)

train_y_log <- log(train$Total.Claim.Amount)
test_y_log <- log(test$Total.Claim.Amount)

dtrain_log <- lgb.Dataset(train_conv %>% as.matrix(),
    label = train_y_log,
    categorical_feature = categ_id
)

dtest_log <- lgb.Dataset(test_conv %>% as.matrix(),
    label = test_y_log,
    categorical_feature = categ_id
)

# LightGBM: computational efficiency
print("Computational efficiency")

debut <- Sys.time()
params <- list(
    task = "train",
    objective = "regression",
    boosting = "gbdt",
    data_sample_strategy = "goss",
    num_iterations = 1000,
    learning_rate = 0.01,
    num_leaves = 128,
    seed = 20231121,
    max_depth = 5,
    first_metric_only = TRUE,
    metric = "rmse"
)

mod.lgb.LN_final <- lightgbm(data = dtrain_log, params = params)
end <- Sys.time()

time.mod.lgb_ln <- end - debut

times <- c(times, "LightGBM-LN" = time.mod.lgb_ln)

# LightGBM: predictions
print("Tuning and predictions")

entr_hyp <- train_conv[-valid.indices, ]
entr_hyp_x <- train_x[-valid.indices, ]
valid <- train_conv[valid.indices, ]
valid_x <- train_x[valid.indices, ]
lgbGrille <- expand.grid(
    num_iterations = seq(100, 2000, by = 200),
    learning_rate = 0.01,
    num_leaves = 2^(2:7),
    max_depth = c(3, 5, 7),
    min_data_in_leaf = floor(0.01 * nrow(train)),
    feature_fraction = 0.75
)


dtrain_opti <- lgb.Dataset(entr_hyp %>% as.matrix(),
    label = log(train[-valid.indices, ]$Total.Claim.Amount),
    categorical_feature = categ_id
)

dtest_opti <- lgb.Dataset(valid %>% as.matrix(),
    label = log(train[valid.indices, ]$Total.Claim.Amount),
    categorical_feature = categ_id
)

rmse_iter <- numeric(nrow(lgbGrille))

for (i in 1:nrow(lgbGrille))
{
    params <- list(
        task = "train",
        objective = "regression",
        boosting = "gbdt",
        data_sample_strategy = "goss",
        num_iterations = lgbGrille[i, 1],
        learning_rate = lgbGrille[i, 2],
        num_leaves = lgbGrille[i, 3],
        seed = 20231121,
        max_depth = lgbGrille[i, 4],
        min_data_in_leaf = lgbGrille[i, 5],
        feature_fraction = lgbGrille[i, 6],
        first_metric_only = TRUE,
        metric = "rmse"
    )


    mod.lgb.LN <- lightgbm(data = dtrain_opti, params = params)

    prevs_iter <- predict(mod.lgb.LN, valid %>% as.matrix())


    rmse_iter[i] <- RMSE(prevs_iter, log(train[valid.indices, ]$Total.Claim.Amount))
}

best_LGB_LN <- lgbGrille[which.min(rmse_iter), ]

params <- list(
    task = "train",
    objective = "regression",
    boosting = "gbdt",
    data_sample_strategy = "goss",
    num_iterations = as.integer(best_LGB_LN[1]),
    learning_rate = as.numeric(best_LGB_LN)[2],
    num_leaves = as.integer(best_LGB_LN[3]),
    seed = 20231121,
    max_depth = as.integer(best_LGB_LN[4]),
    min_data_in_leaf = as.integer(best_LGB_LN[5]),
    feature_fraction = as.numeric(best_LGB_LN)[6],
    first_metric_only = TRUE,
    metric = "rmse"
)
set.seed(57274)
mod.lgb.LN_final <- lightgbm(data = dtrain_log, params = params)
# save(mod.lgb.LN_final, file = paste0("models/severity/", dataset, "/lgb_LN.RData"))

pred_log.lgb.ln <- predict(mod.lgb.LN_final,
    newdata = test_conv %>% as.matrix()
)

pred_log_train.lgb.ln <- predict(mod.lgb.LN_final,
    newdata = train_conv %>% as.matrix()
)

sigma <- sqrt(mean((pred_log_train.lgb.ln - mean(log(train$Total.Claim.Amount)))^2))

pred_test.lgb.ln <- exp(pred_log.lgb.ln + sigma^2 / 2)
pred_train.lgb_ln <- exp(pred_log_train.lgb.ln + sigma^2 / 2)

preds_train_LN <- cbind(preds_train_LN, "LightGBM" = pred_train.lgb_ln)
preds_test_LN <- cbind(preds_test_LN, "LightGBM" = pred_test.lgb.ln)

preds_log_train_LN <- cbind(preds_log_train_LN, "LightGBM" = pred_log_train.lgb.ln)
preds_log_test_LN <- cbind(preds_log_test_LN, "LightGBM" = pred_log.lgb.ln)

sigma_global <- cbind(sigma_global, "LightGBM" = sigma)

# LightGBM - Gamma
print("LightGBM Gamma")


# LightGBM: computational efficiency
print("Computational efficiency")
debut <- Sys.time()
params <- list(
    task = "train",
    objective = "gamma",
    boosting = "gbdt",
    data_sample_strategy = "goss",
    num_iterations = 1000,
    learning_rate = 0.01,
    num_leaves = 128,
    seed = 20231121,
    max_depth = 5,
    min_data_in_leaf = 5,
    first_metric_only = TRUE,
    metric = "gamma"
)

mod.lgb.gamma_final <- lightgbm(data = dtrain, params = params)

end <- Sys.time()

time.mod.lgb_gamma <- end - debut


times <- c(times, "LightGBM-Gamma" = time.mod.lgb_gamma)

# LightGBM: predictions
print("Tuning and predictions")

entr_hyp <- train_conv[-valid.indices, ]
entr_hyp_x <- train_x[-valid.indices, ]
valid <- train_conv[valid.indices, ]
valid_x <- train_x[valid.indices, ]
lgbGrille <- expand.grid(
    num_iterations = seq(100, 2000, by = 200),
    learning_rate = 0.01,
    num_leaves = 2^(2:7),
    max_depth = c(3, 5, 7),
    min_data_in_leaf = floor(0.01 * nrow(train)),
    feature_fraction = 0.75
)


dtrain_opti <- lgb.Dataset(entr_hyp %>% as.matrix(),
    label = train[-valid.indices, ]$Total.Claim.Amount,
    categorical_feature = categ_id
)

dtest_opti <- lgb.Dataset(valid %>% as.matrix(),
    label = train[valid.indices, ]$Total.Claim.Amount,
    categorical_feature = categ_id
)

dev_iter <- numeric(nrow(lgbGrille))

for (i in 1:nrow(lgbGrille))
{
    params <- list(
        task = "train",
        objective = "gamma",
        boosting = "gbdt",
        data_sample_strategy = "goss",
        num_iterations = lgbGrille[i, 1],
        learning_rate = lgbGrille[i, 2],
        num_leaves = lgbGrille[i, 3],
        seed = 20231121,
        max_depth = lgbGrille[i, 4],
        min_data_in_leaf = lgbGrille[i, 5],
        feature_fraction = lgbGrille[i, 6],
        first_metric_only = TRUE,
        metric = "gamma"
    )


    mod.lgb.gamma <- lightgbm(data = dtrain_opti, params = params)

    prevs_iter <- predict(mod.lgb.gamma, valid %>% as.matrix())


    dev_iter[i] <- deviance_gamma(train[valid.indices, ]$Total.Claim.Amount, prevs_iter)
}

best_LGB_gamma <- lgbGrille[which.min(dev_iter), ]

params <- list(
    task = "train",
    objective = "gamma",
    boosting = "gbdt",
    data_sample_strategy = "goss",
    num_iterations = as.integer(best_LGB_gamma[1]),
    learning_rate = as.numeric(best_LGB_gamma)[2],
    num_leaves = as.integer(best_LGB_gamma[3]),
    seed = 20231121,
    max_depth = as.integer(best_LGB_gamma[4]),
    min_data_in_leaf = as.integer(best_LGB_gamma[5]),
    feature_fraction = as.numeric(best_LGB_gamma)[6],
    first_metric_only = TRUE,
    metric = "gamma"
)
set.seed(57274)
mod.lgb.gamma_final <- lightgbm(data = dtrain, params = params)
# lgb.save(mod.lgb.gamma_final, paste0("models/severity/", dataset, "/lgb_gamma.txt"))

preds_finales.lgb_gamma <- predict(mod.lgb.gamma_final, test_conv %>% as.matrix())

preds_train.lgb_gamma <- predict(mod.lgb.gamma_final, train_conv %>% as.matrix())

preds_train_gamma <- cbind(preds_train_gamma,
    "LightGBM" = preds_train.lgb_gamma
)
preds_test_gamma <- cbind(preds_test_gamma,
    "LightGBM" = preds_finales.lgb_gamma
)

alpha_global <- cbind(alpha_global, "LightGBM" = optimize(
    function(a) {
        -loglik_gamma_mualpha(train$Total.Claim.Amount,
            mu = preds_train.lgb_gamma, a
        )
    },
    c(0.01, 20)
)$minimum)
# CatBoost - Lognormal
print("CatBoost Lognormal")

train_pool <- catboost.load_pool(data = train[, -resp], label = log(train[, resp]))
test_pool <- catboost.load_pool(data = test[, -resp], label = log(test[, resp]))
train_y_log <- log(train[, resp])
test_y_log <- log(test[, resp])

# CatBoost: computational efficiency
print("Computational efficiency")

debut <- Sys.time()
mod.catboost_ln_final <- catboost.train(
    learn_pool = train_pool,
    test_pool = test_pool,
    params = list(
        loss_function = "RMSE",
        eval_metric = "RMSE",
        depth = 5,
        iterations = 1000,
        learning_rate = 0.01,
        subsample = 0.75
    )
)

end <- Sys.time()

time.catboost_LN_final <- end - debut

times <- c(times, "CatBoost-LN" = time.catboost_LN_final)

# CatBoost: predictions
print("Tuning and predictions")

entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]
valid_x <- train_x[valid.indices, ]

catbGrille <- expand.grid(
    iterations = seq(100, 2000, by = 200),
    learning_rate = 0.01,
    depth = c(3, 5, 7),
    subsample = 0.75
)

entr_pool <- catboost.load_pool(
    data = entr_hyp[, -resp],
    label = log(entr_hyp[, resp])
)

valid_pool <- catboost.load_pool(
    data = valid[, -resp],
    label = log(valid[, resp])
)

rmse_iter <- numeric(nrow(catbGrille))


for (i in 1:nrow(catbGrille))
{
    mod.catboost <- catboost.train(
        learn_pool = entr_pool,
        params = list(
            loss_function = "RMSE",
            eval_metric = "RMSE",
            depth = catbGrille[i, 3],
            iterations = catbGrille[i, 1],
            learning_rate = 0.01,
            subsample = 0.75,
            min_data_in_leaf = floor(nrow(train) * 0.01)
        )
    )


    prevs_iter <- catboost.predict(mod.catboost, valid_pool)


    rmse_iter[i] <- RMSE(prevs_iter, log(valid$Total.Claim.Amount))
}

best_catb_ln <- catbGrille[which.min(rmse_iter), ]
set.seed(4723)
mod.catboost_ln_final <- catboost.train(
    learn_pool = train_pool,
    params = list(
        loss_function = "RMSE",
        eval_metric = "RMSE",
        depth = catbGrille[which.min(rmse_iter), 3],
        iterations = catbGrille[which.min(rmse_iter), 1],
        learning_rate = 0.01,
        subsample = 0.75,
        min_data_in_leaf = floor(0.01 * nrow(train))
    )
)
# save(mod.catboost_ln_final, file = paste0("models/severity/", dataset, "/catb_LN.RData"))

preds_log_catboost_final <- catboost.predict(mod.catboost_ln_final, test_pool)
preds_log_catboost_final_train <- catboost.predict(mod.catboost_ln_final, train_pool)
sigma <- sqrt(mean((preds_log_catboost_final_train - mean(log(train$Total.Claim.Amount)))^2))

pred_finales.catboost.ln <- exp(preds_log_catboost_final + sigma^2 / 2)
pred_finales.catboost.ln_train <- exp(preds_log_catboost_final_train + sigma^2 / 2)

preds_train_LN <- cbind(preds_train_LN, "CatBoost" = pred_finales.catboost.ln_train)
preds_test_LN <- cbind(preds_test_LN, "CatBoost" = pred_finales.catboost.ln)

preds_log_train_LN <- cbind(preds_log_train_LN, "CatBoost" = preds_log_catboost_final_train)
preds_log_test_LN <- cbind(preds_log_test_LN, "CatBoost" = preds_log_catboost_final)

sigma_global <- cbind(sigma_global, "CatBoost" = sigma)

# CatBoost - Gamma
print("CatBoost Gamma")

train_pool <- catboost.load_pool(data = train[, -resp], label = train[, resp])
test_pool <- catboost.load_pool(data = test[, -resp], label = test[, resp])

py$train_x_py <- r_to_py(train[, -resp])
py$test_x_py <- r_to_py(test[, -resp])
py$train_y_py <- r_to_py(train[, resp])
py$test_y_py <- r_to_py(test[, resp])
py$categ <- r_to_py(names(train[, -resp])[categ_id])

# CatBoost: computational efficiency
print("Computational efficiency")

py_run_string("from catboost import CatBoostRegressor
import time
start_time = time.time()

model = CatBoostRegressor(iterations=1000,
                          learning_rate=0.01,
                          depth=5,
                          subsample = 0.75,
                          loss_function= 'Tweedie:variance_power=1.999999',
                          cat_features = categ)

model.fit(train_x_py, train_y_py)

end_time = time.time()

time_gamma_catboost = end_time - start_time")

times <- c(times, "CatBoost-Gamma" = py$time_gamma_catboost)

# CatBoost: predictions
print("Tuning and predictions")

entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]

py$X_train <- r_to_py(train[-valid.indices, -resp])
py$X_val <- r_to_py(train[valid.indices, -resp])
py$y_train <- r_to_py(train[-valid.indices, resp])
py$y_val <- r_to_py(train[valid.indices, resp])
py$dataset <- dataset

py_run_string("from catboost import CatBoostRegressor
import itertools
import numpy as np
from joblib import dump
import os
def gamma_deviance(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    deviance = 2 * np.sum((y_true - y_pred) / y_pred - np.log(y_true / y_pred))
    return deviance

param_grid = {'learning_rate' : [0.01],
'depth': [3, 5, 7],
'subsample': [0.75],
'iterations': [100,  300,  500, 700,  900,
1100,  1300, 1500, 1700, 1900],
'min_data_in_leaf' : [np.floor(0.01 * train_x_py.shape[0])]}
param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')
for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    model = CatBoostRegressor(iterations = current_params['iterations'],
                             learning_rate = current_params['learning_rate'],
                             depth = current_params['depth'],
                             subsample = current_params['subsample'],
                             loss_function = 'Tweedie:variance_power=1.999999',
    min_data_in_leaf = np.floor(0.01 * train_x_py.shape[0]),
    cat_features = categ)

    model.fit(X_train, y_train)

    y_pred = model.predict(X_val)
    dev = gamma_deviance(y_val, y_pred)

    print(f'Params: {current_params}, Déviance: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

best_catboost_gamma = best_params
np.random.seed(259825)
model = CatBoostRegressor(iterations = best_params['iterations'],
                             learning_rate = best_params['learning_rate'],
                             depth = best_params['depth'],
                             subsample = best_params['subsample'],
                             loss_function = 'Tweedie:variance_power=1.999999',
                             min_data_in_leaf = np.floor(0.01 * X_train.shape[0]),
                             cat_features = categ)

model.fit(train_x_py, train_y_py)
file = os.path.join('models', 'severity', dataset, 'catb_gamma.joblib')
dump(model, file)
pred_catboost_gamma = model.predict(test_x_py)
pred_catboost_gamma_traindata = model.predict(train_x_py)
")

preds_train_gamma <- cbind(preds_train_gamma,
    "CatBoost" = py$pred_catboost_gamma_traindata
)
preds_test_gamma <- cbind(preds_test_gamma,
    "CatBoost" = py$pred_catboost_gamma
)

alpha_global <- cbind(alpha_global, "CatBoost" = optimize(
    function(a) {
        -loglik_gamma_mualpha(train$Total.Claim.Amount,
            mu = preds_train_gamma$CatBoost, a
        )
    },
    c(0.01, 20)
)$minimum)

# NGBoost - Lognormal
print("NGBoost Lognormal")

py$train_x_py <- r_to_py(train_x)
py$test_x_py <- r_to_py(test_x)
py$train_y_py <- r_to_py(train[, resp])
py$test_y_py <- r_to_py(test[, resp])
py$train_logy_py <- r_to_py(log(train[, resp]))
py$test_logy_py <- r_to_py(log(test[, resp]))
py$categ <- r_to_py(names(train[, -resp])[categ_id])

py$X_train_oh <- r_to_py(train_x[-valid.indices, ])
py$X_val_oh <- r_to_py(train_x[valid.indices, ])

# NGBoost: computational efficiency
print("Computational efficiency")

py_run_string("from ngboost import NGBRegressor
from ngboost.distns import Normal, Gamma
import numpy as np
from sklearn.tree import DecisionTreeRegressor
import time
start_time = time.time()
ngb = NGBRegressor(Dist=Normal,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_leaf=5,
                                        max_depth=  5,
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=1000,
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
ngb.fit(train_x_py, train_logy_py, init_score = np.zeros((len(train_x_py), 2)))
end_time = time.time()
time_LN_ngboost = end_time - start_time
")

times <- c(times, "NGBoost-LN" = py$time_LN_ngboost)

# NGBoost: predictions
print("Tuning and predictions")

py_run_string("from sklearn.metrics import mean_squared_error
import itertools
import numpy as np
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'learning_rate': [0.01],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_rmse = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    ngb = NGBRegressor(Dist=Normal,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_leaf=np.int64(current_params['min_child_weight']),
                                        max_depth=  np.int64(current_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(current_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
    ngb.fit(X_train_oh, np.log(y_train), init_score = np.zeros((len(X_train_oh), 2)))

    y_pred = ngb.predict(X_val_oh, init_score = np.zeros((len(X_val_oh), 2)))
    rmse = mean_squared_error(np.log(y_val), y_pred)

    print(f'Params: {current_params}, RMSE: {rmse}')

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = current_params

print(f'Best Params: {best_params}, Best RMSE: {best_rmse}')

best_ngboost_rmse = best_params
np.random.seed(2536)
ngb = NGBRegressor(Dist=Normal,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_leaf = np.int64(best_params['min_child_weight']),
                                        max_depth=np.int64(best_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(best_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
ngb.fit(train_x_py, train_logy_py, init_score = np.zeros((len(train_x_py), 2)))
#file = os.path.join('models', 'severity', dataset, 'ngb_LN.joblib')
#dump(ngb, file)
y_pred = ngb.predict(test_x_py, init_score =  np.zeros((len(test_x_py), 2)))
y_pred_traindata = ngb.predict(train_x_py, init_score =  np.zeros((len(train_x_py), 2)))

Y_params = ngb.pred_dist(test_x_py, init_score =  np.zeros((len(test_x_py), 2)))
Y_params_train = ngb.pred_dist(train_x_py, init_score =  np.zeros((len(train_x_py), 2)))
")

pred_finales.ngboost.ln <- exp(py$y_pred + py$Y_params$scale^2 / 2)
pred_finales.ngboost.ln_train <- exp(py$y_pred_traindata + py$Y_params_train$scale^2 / 2)

preds_train_LN <- cbind(preds_train_LN, "NGBoost" = pred_finales.ngboost.ln_train)
preds_test_LN <- cbind(preds_test_LN, "NGBoost" = pred_finales.ngboost.ln)

params_train_LN <- data.frame(
    "NGBoost.mu" = py$Y_params_train$loc,
    "NGBoost.sig" = py$Y_params_train$scale
)
params_test_LN <- data.frame(
    "NGBoost.mu" = py$Y_params$loc,
    "NGBoost.sig" = py$Y_params$scale
)

preds_log_train_LN <- cbind(preds_log_train_LN, "NGBoost" = params_train_LN$NGBoost.mu)
preds_log_test_LN <- cbind(preds_log_test_LN, "NGBoost" = params_test_LN$NGBoost.mu)

# NGBoost - Gamma
print("NGBoost Gamma")


# NGBoost: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()
ngb = NGBRegressor(Dist=Gamma,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_leaf=5,
                                        max_depth=  5,
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=1000,
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
ngb.fit(train_x_py, train_y_py, init_score = np.zeros((len(train_x_py), 2)))
end_time = time.time()
time_gamma_ngboost = end_time - start_time
")

times <- c(times, "NGBoost-Gamma" = py$time_gamma_ngboost)

# NGBoost: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'learning_rate': [0.01],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    ngb = NGBRegressor(Dist=Gamma,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_leaf=np.int64(current_params['min_child_weight']),
                                        max_depth=  np.int64(current_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(current_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
    ngb.fit(X_train_oh, y_train, init_score = np.zeros((len(X_train_oh), 2)))

    y_pred = ngb.predict(X_val_oh, init_score = np.zeros((len(X_val_oh), 2)))
    dev = gamma_deviance(y_val, y_pred)

    print(f'Params: {current_params}, Deviance: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best deviance: {best_dev}')")

py_run_string("best_ngboost_dev = best_params
np.random.seed(25925)
ngb = NGBRegressor(Dist=Gamma,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_leaf = np.int64(best_params['min_child_weight']),
                                        max_depth=np.int64(best_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(best_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
ngb.fit(train_x_py, train_y_py, init_score = np.zeros((len(train_x_py), 2)))
file = os.path.join('models', 'severity', dataset, 'ngb_gamma.joblib')
dump(ngb, file)

y_pred = ngb.predict(test_x_py, init_score =  np.zeros((len(test_x_py), 2)))
y_pred_traindata = ngb.predict(train_x_py, init_score =  np.zeros((len(train_x_py), 2)))

Y_params = ngb.pred_dist(test_x_py, init_score =  np.zeros((len(test_x_py), 2)))
Y_params_train = ngb.pred_dist(train_x_py, init_score =  np.zeros((len(train_x_py), 2)))
")

preds_train_gamma <- cbind(preds_train_gamma,
    "NGBoost" = py$y_pred_traindata
)
preds_test_gamma <- cbind(preds_test_gamma,
    "NGBoost" = py$y_pred
)

params_train_gamma <- data.frame(
    "NGBoost-mu" = py$Y_params_train$loc,
    "NGBoost-alpha" = py$Y_params_train$loc / py$Y_params_train$scale
)
params_test_gamma <- data.frame(
    "NGBoost-mu" = py$Y_params$loc,
    "NGBoost-alpha" = py$Y_params$loc / py$Y_params$scale
)


# XGBoostLSS - Lognormal
print("XGBoostLSS Lognormal")


# XGBoostLSS: computational efficiency
print("Computational efficiency")

py_run_string("from xgboostlss.model import *
from xgboostlss.distributions.Gaussian import *
from xgboostlss.distributions.Gamma import *
from xgboostlss.distributions.Poisson import *
from xgboostlss.distributions.NegativeBinomial import *
import xgboostlss
dtrain_log = xgb.DMatrix(train_x_py, label= np.log(train_y_py))
dtrain = xgb.DMatrix(train_x_py, label= train_y_py)
dtest = xgb.DMatrix(test_x_py)

start_time = time.time()
xgblss = XGBoostLSS(
    Gaussian(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = {'eta' : 0.01,
              'max_depth' : 5,
              'gamma' : 0.75,
              'subsample' : 0.75,
              'colsample_bytree' : 0.75,
              'min_child_weight' : 5,
              'booster' : 'gbtree'}

xgblss.train(parameters, dtrain_log, num_boost_round = 1000,
                init_score = np.zeros((len(train_x_py), 2)))
end_time = time.time()

time_LN_XGBoostLSS = end_time - start_time
")

times <- c(times, "XGBoostLSS-LN" = py$time_LN_XGBoostLSS)

# XGBoostLSS: predictions
print("Tuning and predictions")

py_run_string("param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
    'booster' : ['gbtree']}

dentr_log = xgb.DMatrix(X_train_oh, label= np.log(y_train))
dentr = xgb.DMatrix(X_train_oh, label= y_train)
dvalid = xgb.DMatrix(X_val_oh)

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_rmse = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    xgblss = XGBoostLSS(
    Gaussian(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
    )

    xgblss.train(current_params, dentr_log, num_boost_round = current_params['n_estimators'],
    init_score = np.zeros((len(X_train_oh), 2)))

    y_pred = xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.zeros((len(X_val_oh), 2)))['loc']
    rmse = mean_squared_error(np.log(y_val), y_pred)

    print(f'Params: {current_params}, RMSE: {rmse}')

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = current_params

print(f'Best Params: {best_params}, Best RMSE: {best_rmse}')

best_xgblss_ln = best_params
np.random.seed(36832)
xgblss = XGBoostLSS(
    Gaussian(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = best_params

xgblss.train(parameters, dtrain_log, num_boost_round = parameters['n_estimators'],
            init_score = np.zeros((len(train_x_py), 2)))

file = os.path.join('models', 'severity', dataset, 'xgblss_LN.joblib')
dump(xgblss, file)

preds_XGBoostLSS_params_LN = xgblss.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_py), 2)))
preds_XGBoostLSS_params_LN_traindata = xgblss.predict(dtrain_log, pred_type = 'parameters',
    init_score = np.zeros((len(train_x_py), 2)))
")

pred_finales.xgboostlss.ln <- exp(py$preds_XGBoostLSS_params_LN$loc +
    py$preds_XGBoostLSS_params_LN$scale^2 / 2)
pred_finales.xgboostlss.ln_train <- exp(py$preds_XGBoostLSS_params_LN_traindata$loc +
    py$preds_XGBoostLSS_params_LN_traindata$scale^2 / 2)

preds_train_LN <- cbind(preds_train_LN, "XGBoostLSS" = pred_finales.xgboostlss.ln_train)
preds_test_LN <- cbind(preds_test_LN, "XGBoostLSS" = pred_finales.xgboostlss.ln)

params_train_LN <- cbind(params_train_LN,
    "XGBoostLSS-mu" = py$preds_XGBoostLSS_params_LN_traindata$loc,
    "XGBoostLSS-sig" = py$preds_XGBoostLSS_params_LN_traindata$scale
)
params_test_LN <- cbind(params_test_LN,
    "XGBoostLSS-mu" = py$preds_XGBoostLSS_params_LN$loc,
    "XGBoostLSS-sig" = py$preds_XGBoostLSS_params_LN$scale
)

preds_log_train_LN <- cbind(preds_log_train_LN, "XGBoostLSS" = params_train_LN$`XGBoostLSS-mu`)
preds_log_test_LN <- cbind(preds_log_test_LN, "XGBoostLSS" = params_test_LN$`XGBoostLSS-mu`)

# XGBoostLSS - Gamma
print("XGBoostLSS Gamma")


# XGBoostLSS: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

xgblss = XGBoostLSS(
    Gamma(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = {'eta' : 0.01,
              'max_depth' : 5,
              'gamma' : 0.75,
              'subsample' : 0.75,
              'colsample_bytree' : 0.75,
              'min_child_weight' : 5,
              'booster' : 'gbtree'}

xgblss.train(parameters, dtrain, num_boost_round = 1000,
                init_score = np.zeros((len(train_x_py), 2)))

end_time = time.time()
time_Gamma_XGBoostLSS = end_time - start_time
")

times <- c(times, "XGBoostLSS-Gamma" = py$time_Gamma_XGBoostLSS)

# XGBoostLSS: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
    'booster' : ['gbtree']}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))


    xgblss = XGBoostLSS(
    Gamma(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
    )

    xgblss.train(current_params, dentr, num_boost_round = current_params['n_estimators'],
    init_score = np.zeros((len(X_train_oh), 2)))

    y_pred = xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.zeros((len(X_val_oh), 2)))['concentration'] / xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.zeros((len(X_val_oh), 2)))['rate']
    dev = gamma_deviance(y_val, y_pred)


    print(f'Params: {current_params}, Déviance: {dev}')


    if dev < best_dev:
        best_dev = dev
        best_params = current_params




print(f'Best Params: {best_params}, Best DEV: {best_dev}')
best_xgblss_gamma = best_params

np.random.seed(36832)
xgblss = XGBoostLSS(
    Gamma(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = best_params

xgblss.train(parameters, dtrain, num_boost_round = best_params['n_estimators'],
    init_score = np.zeros((len(train_x_py), 2)))

file = os.path.join('models', 'severity', dataset, 'xgblss_gamma.joblib')
dump(xgblss, file)

preds_XGBoostLSS_params_gamma = xgblss.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_py), 2)))
preds_finales_XGBoostLSS_gamma = preds_XGBoostLSS_params_gamma['concentration'] / preds_XGBoostLSS_params_gamma['rate']

preds_XGBoostLSS_params_gamma_traindata = xgblss.predict(dtrain, pred_type = 'parameters',
    init_score = np.zeros((len(train_x_py), 2)))
preds_finales_XGBoostLSS_gamma_traindata = preds_XGBoostLSS_params_gamma_traindata['concentration'] / preds_XGBoostLSS_params_gamma_traindata['rate']
")

preds_train_gamma <- cbind(preds_train_gamma,
    "XGBoostLSS" = py$preds_finales_XGBoostLSS_gamma_traindata
)
preds_test_gamma <- cbind(preds_test_gamma,
    "XGBoostLSS" = py$preds_finales_XGBoostLSS_gamma
)

params_train_gamma <- cbind(params_train_gamma,
    "XGBoostLSS-mu" = py$preds_finales_XGBoostLSS_gamma_traindata,
    "XGBoostLSS-alpha" = py$preds_XGBoostLSS_params_gamma_traindata$concentration
)
params_test_gamma <- cbind(params_test_gamma, data.frame(
    "XGBoostLSS-mu" = py$preds_finales_XGBoostLSS_gamma,
    "XGBoostLSS-alpha" = py$preds_XGBoostLSS_params_gamma$concentration
))

# XGBoostLSSd - Lognormal
print("XGBoostLSSd Lognormal")


# XGBoostLSSd: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()
xgblss = XGBoostLSS(
    Gaussian(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = {'eta' : 0.01,
              'max_depth' : 5,
              'gamma' : 0.75,
              'subsample' : 0.75,
              'colsample_bytree' : 0.75,
              'min_child_weight' : 5,
              'booster' : 'dart',
              'rate_drop': 0.05}

xgblss.train(parameters, dtrain_log, num_boost_round = 1000,
                init_score = np.zeros((len(train_x_py), 2)))
end_time = time.time()

time_LN_XGBoostLSSd = end_time - start_time
")

times <- c(times, "XGBoostLSSd-LN" = py$time_LN_XGBoostLSSd)

# XGBoostLSSd: predictions
print("Tuning and predictions")

py_run_string("param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
    'booster' : ['dart'],
    'rate_drop': [0.025, 0.05]}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_rmse = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    xgblss = XGBoostLSS(
    Gaussian(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
    )

    xgblss.train(current_params, dentr_log, num_boost_round = current_params['n_estimators'],
    init_score = np.zeros((len(X_train_oh), 2)))

    y_pred = xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.zeros((len(X_val_oh), 2)))['loc']
    rmse = mean_squared_error(np.log(y_val), y_pred)

    print(f'Params: {current_params}, RMSE: {rmse}')

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = current_params

print(f'Best Params: {best_params}, Best RMSE: {best_rmse}')
best_xgblss_ln = best_params
np.random.seed(36359)
xgblss = XGBoostLSS(
    Gaussian(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = best_params

xgblss.train(parameters, dtrain_log, num_boost_round = parameters['n_estimators'],
            init_score = np.zeros((len(train_x_py), 2)))

file = os.path.join('models', 'severity', dataset, 'xgblssd_LN.joblib')
dump(xgblss, file)

preds_XGBoostLSSd_params_LN = xgblss.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_py), 2)))
preds_XGBoostLSSd_params_LN_traindata = xgblss.predict(dtrain_log, pred_type = 'parameters',
    init_score = np.zeros((len(train_x_py), 2)))
")

pred_finales.xgboostlssd.ln <- exp(py$preds_XGBoostLSSd_params_LN$loc +
    py$preds_XGBoostLSSd_params_LN$scale^2 / 2)
pred_finales.xgboostlssd.ln_train <- exp(py$preds_XGBoostLSSd_params_LN_traindata$loc +
    py$preds_XGBoostLSSd_params_LN_traindata$scale^2 / 2)

preds_train_LN <- cbind(preds_train_LN, "XGBoostLSSd" = pred_finales.xgboostlssd.ln_train)
preds_test_LN <- cbind(preds_test_LN, "XGBoostLSSd" = pred_finales.xgboostlssd.ln)

params_train_LN <- cbind(params_train_LN,
    "XGBoostLSSd-mu" = py$preds_XGBoostLSSd_params_LN_traindata$loc,
    "XGBoostLSSd-sig" = py$preds_XGBoostLSSd_params_LN_traindata$scale
)
params_test_LN <- cbind(params_test_LN,
    "XGBoostLSSd-mu" = py$preds_XGBoostLSSd_params_LN$loc,
    "XGBoostLSSd-sig" = py$preds_XGBoostLSSd_params_LN$scale
)

preds_log_train_LN <- cbind(preds_log_train_LN, "XGBoostLSSd" = params_train_LN$`XGBoostLSSd-mu`)
preds_log_test_LN <- cbind(preds_log_test_LN, "XGBoostLSSd" = params_test_LN$`XGBoostLSSd-mu`)
# XGBoostLSSd - Gamma
print("XGBoostLSSd Gamma")


# XGBoostLSSd: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

xgblss = XGBoostLSS(
    Gamma(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = {'eta' : 0.01,
              'max_depth' : 5,
              'gamma' : 0.75,
              'subsample' : 0.75,
              'colsample_bytree' : 0.75,
              'min_child_weight' : 5,
              'booster' : 'dart',
              'rate_drop': 0.05}

xgblss.train(parameters, dtrain, num_boost_round = 1000,
                init_score = np.zeros((len(train_x_py), 2)))

end_time = time.time()
time_Gammad_XGBoostLSS = end_time - start_time
")

times <- c(times, "XGBoostLSSd-Gamma" = py$time_Gammad_XGBoostLSS)

# XGBoostLSSd: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
              'booster' : ['dart'],
              'rate_drop': [0.025, 0.05]}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))


    xgblss = XGBoostLSS(
    Gamma(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
    )

    xgblss.train(current_params, dentr, num_boost_round = current_params['n_estimators'],
    init_score = np.zeros((len(X_train_oh), 2)))

    y_pred = xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.zeros((len(X_val_oh), 2)))['concentration'] / xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.zeros((len(X_val_oh), 2)))['rate']
    dev = gamma_deviance(y_val, y_pred)


    print(f'Params: {current_params}, Déviance: {dev}')


    if dev < best_dev:
        best_dev = dev
        best_params = current_params




print(f'Best Params: {best_params}, Best DEV: {best_dev}')
best_xgblss_gamma = best_params

np.random.seed(36359)
xgblss = XGBoostLSS(
    Gamma(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = best_params

xgblss.train(parameters, dtrain, num_boost_round = best_params['n_estimators'],
    init_score = np.zeros((len(train_x_py), 2)), verbose_eval = True)

file = os.path.join('models', 'severity', dataset, 'xgblssd_gamma.joblib')
dump(xgblss, file)

preds_XGBoostLSSd_params_gamma = xgblss.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_py), 2)))
preds_finales_XGBoostLSSd_gamma = preds_XGBoostLSSd_params_gamma['concentration'] / preds_XGBoostLSSd_params_gamma['rate']

preds_XGBoostLSSd_params_gamma_traindata = xgblss.predict(dtrain, pred_type = 'parameters',
    init_score = np.zeros((len(train_x_py), 2)))
preds_finales_XGBoostLSSd_gamma_traindata = preds_XGBoostLSSd_params_gamma_traindata['concentration'] / preds_XGBoostLSSd_params_gamma_traindata['rate']
")

preds_train_gamma <- cbind(preds_train_gamma,
    "XGBoostLSSd" = py$preds_finales_XGBoostLSSd_gamma_traindata
)
preds_test_gamma <- cbind(preds_test_gamma,
    "XGBoostLSSd" = py$preds_finales_XGBoostLSSd_gamma
)

params_train_gamma <- cbind(params_train_gamma,
    "XGBoostLSSd-mu" = py$preds_finales_XGBoostLSSd_gamma_traindata,
    "XGBoostLSSd-alpha" = py$preds_XGBoostLSSd_params_gamma_traindata$concentration
)
params_test_gamma <- cbind(params_test_gamma,
    "XGBoostLSSd-mu" = py$preds_finales_XGBoostLSSd_gamma,
    "XGBoostLSSd-alpha" = py$preds_XGBoostLSSd_params_gamma$concentration
)


# PGBM
print("PGBM")


# PGBM: computational efficiency
print("Computational efficiency")

py_run_string("from pgbm.sklearn import *
start_time = time.time()

model = HistGradientBoostingRegressor(random_state=13456, with_variance = True,
                        distribution = 'normal',
                        learning_rate = 0.01,
                        max_iter = 1000,
                        max_depth = 5,
                        min_samples_leaf = 5, early_stopping = False)
model.fit(train_x_py_oh, train_logy_py)

end_time = time.time()
time_pgbm = end_time - start_time
")

times <- c(times, "PGBM-LN" = py$time_pgbm)

# PGBM: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'learning_rate' : [0.01],
    'max_depth': [3, 5, 7],
    'min_samples_leaf' : [np.int64(np.floor(0.01 * X_train.shape[0]))],
    'max_iter': [100, 300, 500, 700, 900, 1100, 1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_rmse = float('inf')

for i in range(len(param_combinations)):

    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    model = HistGradientBoostingRegressor(random_state=1356, with_variance = True,
                        distribution = 'normal',
                        learning_rate = current_params['learning_rate'],
                        max_iter = current_params['max_iter'],
                        max_depth = current_params['max_depth'],
                        min_samples_leaf = current_params['min_samples_leaf'],
                        early_stopping = False)

    model.fit(X_train_oh, np.log(y_train))

    y_pred = model.predict(X_val_oh, return_std = False)
    rmse = mean_squared_error(np.log(y_val), y_pred)

    print(f'Params: {current_params}, RMSE: {rmse}')

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = current_params

print(f'Best Params: {best_params}, Best RMSE: {best_rmse}')

best_pgbm_ln = best_params

print('Initializing lognormal model')
np.random.seed(35838)
model = HistGradientBoostingRegressor(random_state=13456, with_variance = True,
                        distribution = 'normal',
                        learning_rate = best_pgbm_ln['learning_rate'],
                        max_iter = best_pgbm_ln['max_iter'],
                        max_depth = best_pgbm_ln['max_depth'],
                        min_samples_leaf = np.int64(np.floor(0.01 * train_x_py.shape[0])))
model.fit(train_x_py, train_logy_py)

file = os.path.join('models', 'severity', dataset, 'pgbm_LN.joblib')
dump(model, file)

preds_pgbm_esp_LN, preds_pgbm_sd_LN = model.predict(test_x_py, return_std = True)
preds_pgbm_esp_LN_traindata, preds_pgbm_sd_LN_traindata = model.predict(train_x_py, return_std = True)

preds_finales_pgbm_LN = np.exp(preds_pgbm_esp_LN + (preds_pgbm_sd_LN**2) / 2)
preds_finales_pgbm_LN_traindata = np.exp(preds_pgbm_esp_LN_traindata + (preds_pgbm_sd_LN_traindata**2) / 2)
")

preds_train_LN <- cbind(preds_train_LN,
    "PGBM" = py$preds_finales_pgbm_LN_traindata
)
preds_test_LN <- cbind(preds_test_LN,
    "PGBM" = py$preds_finales_pgbm_LN
)

params_train_LN <- cbind(params_train_LN,
    "PGBM-mu" = py$preds_pgbm_esp_LN_traindata,
    "PGBM-sig" = py$preds_pgbm_sd_LN_traindata
)
params_test_LN <- cbind(params_test_LN,
    "PGBM-mu" = py$preds_pgbm_esp_LN,
    "PGBM-sig" = py$preds_pgbm_sd_LN
)

preds_log_train_LN <- cbind(preds_log_train_LN, "PGBM" = params_train_LN$`PGBM-mu`)
preds_log_test_LN <- cbind(preds_log_test_LN, "PGBM" = params_test_LN$`PGBM-mu`)

# cyc-GBM - Lognormal
print("cyc-GBM Lognormal")


# cyc-GBM: computational efficiency
print("Computational efficiency")

py_run_string("from cyc_gbm import CyclicalGradientBooster
start_time = time.time()
model = CyclicalGradientBooster(
                       distribution='normal',
                       learning_rate=0.01,
                       n_estimators=1000,
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth=5)

model.fit(train_x_py, np.log(train_y_py))
end_time = time.time()

time_LN_cycgbm = end_time - start_time
")

times <- c(times, "cyc-GBM-LN" = py$time_LN_cycgbm)

# cyc-GBM: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'learning_rate': [0.01],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}


param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_rmse = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    model = CyclicalGradientBooster(
                       distribution='normal',
                       learning_rate=0.01,
                       n_estimators= current_params['n_estimators'],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= current_params['max_depth'])

    model.fit(X_train_oh, np.log(y_train))
    y_pred = model.predict(X_val_oh)[0]
    rmse = mean_squared_error(np.log(y_val), y_pred)

    print(f'Params: {current_params}, RMSE: {rmse}')

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = current_params

print(f'Best Params: {best_params}, Best RMSE: {best_rmse}')

np.random.seed(3583)
model = CyclicalGradientBooster(
                       distribution='normal',
                       learning_rate=0.01,
                       n_estimators= best_params['n_estimators'],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= best_params['max_depth'])

model.fit(train_x_py, np.log(train_y_py))

file = os.path.join('models', 'severity', dataset, 'cycgbm_LN.joblib')
dump(model, file)

pred_log_LN_cycgbm = model.predict(test_x_py, init_score = model.z0[:, None])[0]
fitted_log_LN_cycgbm = model.predict(train_x_py, init_score = model.z0[:, None])[0]
sigma_LN_cycgbm = np.exp(model.predict(test_x_py, init_score = model.z0[:, None])[1])
sigma_LN_cycgbm_traindata = np.exp(model.predict(train_x_py, init_score = model.z0[:, None])[1])
predfinales_LN_cycgbm = np.exp(pred_log_LN_cycgbm + sigma_LN_cycgbm**2/2)
predfinales_LN_cycgbm_traindata = np.exp(fitted_log_LN_cycgbm + sigma_LN_cycgbm_traindata**2/2)
")

preds_train_LN <- cbind(preds_train_LN, "cyc-GBM" = py$predfinales_LN_cycgbm_traindata)
preds_test_LN <- cbind(preds_test_LN, "cyc-GBM" = py$predfinales_LN_cycgbm)

params_train_LN <- cbind(params_train_LN,
    "cyc-GBM-mu" = py$fitted_log_LN_cycgbm,
    "cyc-GBM-sig" = py$sigma_LN_cycgbm_traindata
)
params_test_LN <- cbind(params_test_LN,
    "cyc-GBM-mu" = py$pred_log_LN_cycgbm,
    "cyc-GBM-sig" = py$sigma_LN_cycgbm
)

preds_log_train_LN <- cbind(preds_log_train_LN, "cyc-GBM" = params_train_LN$`cyc-GBM-mu`)
preds_log_test_LN <- cbind(preds_log_test_LN, "cyc-GBM" = params_test_LN$`cyc-GBM-mu`)

# cyc-GBM - Gamma
print("cyc-GBM Gamma")


# cyc-GBM: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()
model = CyclicalGradientBooster(
                       distribution='gamma',
                       learning_rate=0.01,
                       n_estimators=1000,
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth=5)

model.fit(train_x_py, np.array(train_y_py))
end_time = time.time()
time_Gamma_cycgbm = end_time - start_time
")

times <- c(times, "cyc-GBM-Gamma" = py$time_Gamma_cycgbm)

# cyc-GBM: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train.shape[0])],
    'learning_rate': [0.01],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}


param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):

    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    model = CyclicalGradientBooster(
                       distribution='gamma',
                       learning_rate=0.01,
                       n_estimators= current_params['n_estimators'],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= current_params['max_depth'])

    model.fit(X_train_oh, np.array(y_train))

    y_pred = np.exp(model.predict(X_val_oh, init_score = model.z0[:, None])[0])
    dev = gamma_deviance(y_val, y_pred)

    print(f'Params: {current_params}, Deviance: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params


print(f'Best Params: {best_params}, Best DEV: {best_dev}')
np.random.seed(3583)
model = CyclicalGradientBooster(
                       distribution='gamma',
                       learning_rate=0.01,
                       n_estimators= best_params['n_estimators'],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= best_params['max_depth'])

model.fit(train_x_py, np.array(train_y_py))

file = os.path.join('models', 'severity', dataset, 'cycgbm_gamma.joblib')
dump(model, file)

parm_testcyc = model.predict(test_x_py, init_score = model.z0[:, None])
parm_traincyc = model.predict(train_x_py, init_score = model.z0[:, None])

### predict[0] --> log(mu)
### predict[1] --> log(phi) (phi = 1 / alpha)

pred_gamma_cycgbm = np.exp(parm_testcyc[0])
fitted_gamma_cycgbm = np.exp(parm_traincyc[0])


predalpha_gamma_cycgbm = 1 / np.exp(parm_testcyc[1])
fittedalpha_gamma_cycgbm = 1 / np.exp(parm_traincyc[1])
")

preds_train_gamma <- cbind(preds_train_gamma,
    "cyc-GBM" = py$fitted_gamma_cycgbm
)
preds_test_gamma <- cbind(preds_test_gamma,
    "cyc-GBM" = py$pred_gamma_cycgbm
)

params_train_gamma <- cbind(params_train_gamma,
    "cyc-GBM-mu" = py$fitted_gamma_cycgbm,
    "cyc-GBM-alpha" = py$fittedalpha_gamma_cycgbm
)
params_test_gamma <- cbind(params_test_gamma,
    "cyc-GBM-mu" = py$pred_gamma_cycgbm,
    "cyc-GBM-alpha" = py$predalpha_gamma_cycgbm
)

# EGBM - Lognormal
print("EGBM Lognormal")

py$test <- r_to_py(test[, -resp])
py$train <- r_to_py(train[, -resp])
py$names <- r_to_py(names(train[, -resp]))
types <- rep("continuous", length(names(train[, -resp])))
types[categ_id] <- "nominal"
py$types <- r_to_py(types)
# EGBM: computational efficiency
print("Computational efficiency")

py_run_string("from interpret.glassbox import ExplainableBoostingRegressor
start_time = time.time()

ebm = ExplainableBoostingRegressor(names, types,
interactions= 0.75, smoothing_rounds=1000,
early_stopping_rounds = 0)
ebm.fit(train, np.log(train_y_py))

end_time = time.time()

time_LN_egbm = end_time - start_time
")

times <- c(times, "EGBM-LN" = py$time_LN_egbm)

# EGBM: predictions
print("Tuning and predictions")

py_run_string("
param_grid = { 'min_samples_leaf' : [np.floor(0.01 * X_train.shape[0])],
    'interactions': [0.25, 0.5, 0.75],
    'max_rounds': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_rmse = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    ebm = ExplainableBoostingRegressor(names, types,
    interactions= current_params['interactions'],
    max_rounds= current_params['max_rounds'], cyclic_progress=0.0)
    ebm.fit(X_train, np.log(y_train))


    y_pred = ebm.predict(X_val)
    rmse = mean_squared_error(np.log(y_val), y_pred)

    print(f'Params: {current_params}, RMSE: {rmse}')

    if rmse < best_rmse:
        best_rmse = rmse
        best_params = current_params

print(f'Best Params: {best_params}, Best RMSE: {best_rmse}')
np.random.seed(358283)
ebm = ExplainableBoostingRegressor(names, types,
    interactions= best_params['interactions'],
    max_rounds= best_params['max_rounds'], cyclic_progress=0.0)
ebm.fit(train, np.log(train_y_py))

file = os.path.join('models', 'severity', dataset, 'egbm_LN.joblib')
dump(ebm, file)

pred_log_LN_egbm = ebm.predict(test)
fitted_log_LN_egbm = ebm.predict(train)
sigma_LN_egbm = np.sqrt(np.mean((fitted_log_LN_egbm - np.mean(np.log(train_y_py)))**2))
predfinalesLN_egbm = np.exp(pred_log_LN_egbm + sigma_LN_egbm**2/2)
predfinalesLN_egbm_train = np.exp(fitted_log_LN_egbm + sigma_LN_egbm**2/2)
")

preds_train_LN <- cbind(preds_train_LN, "EGBM" = py$predfinalesLN_egbm_train)
preds_test_LN <- cbind(preds_test_LN, "EGBM" = py$predfinalesLN_egbm)

preds_log_train_LN <- cbind(preds_log_train_LN, "EGBM" = py$fitted_log_LN_egbm)
preds_log_test_LN <- cbind(preds_log_test_LN, "EGBM" = py$pred_log_LN_egbm)

sigma_global <- cbind(sigma_global, "EGBM" = py$sigma_LN_egbm)

# EGBM - Gamma
print("EGBM Gamma")


# EGBM: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

ebm = ExplainableBoostingRegressor(names, types,
interactions= 0.75, smoothing_rounds=1000,
early_stopping_rounds = 0, objective = 'gamma_deviance')
ebm.fit(train, np.array(train_y_py))

end_time = time.time()
time_Gamma_EGBM = end_time - start_time
")

times <- c(times, "EGBM-Gamma" = py$time_Gamma_EGBM)

# EGBM: predictions
print("Tuning and predictions")

py_run_string("
param_grid = { 'min_samples_leaf' : [np.floor(0.01 * X_train.shape[0])],
    'interactions': [0.25, 0.5, 0.75],
    'max_rounds': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):

    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    ebm = ExplainableBoostingRegressor(names, types,
    interactions= current_params['interactions'],
    max_rounds= current_params['max_rounds'], cyclic_progress=0.0,
    objective = 'gamma_deviance')
    ebm.fit(X_train, np.array(y_train))


    y_pred = ebm.predict(X_val)
    dev =  gamma_deviance(y_val, y_pred)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')

ebm = ExplainableBoostingRegressor(names, types,
    interactions= best_params['interactions'],
    max_rounds= best_params['max_rounds'], cyclic_progress=0.0,
    objective = 'gamma_deviance')
ebm.fit(train, np.array(train_y_py))

file = os.path.join('models', 'severity', dataset, 'egbm_gamma.joblib')
dump(ebm, file)

pred_gamma_egbm = ebm.predict(test)
fitted_gamma_egbm = ebm.predict(train)
")

preds_train_gamma <- cbind(preds_train_gamma,
    "EGBM" = py$fitted_gamma_egbm
)
preds_test_gamma <- cbind(preds_test_gamma,
    "EGBM" = py$pred_gamma_egbm
)
alpha_global <- cbind(alpha_global, "EGBM" = optimize(
    function(a) {
        -loglik_gamma_mualpha(train$Total.Claim.Amount,
            mu = preds_train_gamma$EGBM, a
        )
    },
    c(0.01, 20)
)$minimum)

## GAMLSS Normal
cat_feat <- names(train[-resp])[categ_id]
cont_feat <- names(train[-resp])[c(-categ_id)]
response_var <- names(train)[resp]

formula_norm <- as.formula(paste(
    paste(paste0("log(", response_var, ")"), "~"),
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        "+"
    },
    paste(sapply(cont_feat, function(x) {
        paste0("cs(", x, ")")
    }), collapse = " + "),
    if (length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))

formula_sig <- as.formula(paste(
    "~",
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        "+"
    },
    paste(sapply(cont_feat, function(x) {
        paste0("cs(", x, ")")
    }), collapse = " + "),
    if (length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))


gam_norm <- gamlss(formula_norm,
    formula_sig,
    data = train, family = NO(), method = CG()
)

save(gam_norm, file = paste0(
    "models/severity/",
    dataset, "/gamlss_norm.RData"
))
load(paste0(
    "models/severity/",
    dataset, "/gamlss_norm.RData"
))



params_train_LN <- cbind(params_train_LN,
    "GAMLSS-mu" = predict(gam_norm,
        newdata = train,
        type = "response",
        what = "mu"
    ),
    "GAMLSS-sig" = predict(gam_norm,
        newdata = train,
        type = "response",
        what = "sigma"
    )
)
params_test_LN <- cbind(params_test_LN,
    "GAMLSS-mu" = predict(gam_norm,
        newdata = test,
        type = "response",
        what = "mu"
    ),
    "GAMLSS-sig" = predict(gam_norm,
        newdata = test,
        type = "response",
        what = "sigma"
    )
)

preds_train_LN <- cbind(preds_train_LN, "GAMLSS" = exp(params_train_LN$`GAMLSS-mu` +
    params_train_LN$`GAMLSS-sig`^2 / 2))
preds_test_LN <- cbind(preds_test_LN, "GAMLSS" = exp(params_test_LN$`GAMLSS-mu` +
    params_test_LN$`GAMLSS-sig`^2 / 2))

preds_log_train_LN <- cbind(preds_log_train_LN, "GAMLSS" = params_train_LN$`GAMLSS-mu`)
preds_log_test_LN <- cbind(preds_log_test_LN, "GAMLSS" = params_test_LN$`GAMLSS-mu`)

preds_train_LN_emcien <- preds_train_LN
preds_test_LN_emcien <- preds_test_LN
save(preds_train_LN_emcien, file = paste0("predictions/preds_train_LN_emcien.RData"))
save(preds_test_LN_emcien, file = paste0("predictions/preds_test_LN_emcien.RData"))

preds_log_train_LN_emcien <- preds_log_train_LN
preds_log_test_LN_emcien <- preds_log_test_LN
save(preds_log_train_LN_emcien, file = paste0("predictions/preds_train_N_emcien.RData"))
save(preds_log_test_LN_emcien, file = paste0("predictions/preds_test_N_emcien.RData"))

## GAMLSS Gamma
cat_feat <- names(train[-resp])[categ_id]
cont_feat <- names(train[-resp])[c(-categ_id)]
response_var <- names(train)[resp]

formula_gamma <- as.formula(paste(
    paste(response_var, "~"),
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        "+"
    },
    paste(sapply(cont_feat, function(x) {
        paste0("cs(", x, ")")
    }), collapse = " + "),
    if (length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))

formula_sig <- as.formula(paste(
    "~",
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        "+"
    },
    paste(sapply(cont_feat, function(x) {
        paste0("cs(", x, ")")
    }), collapse = " + "),
    if (length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))


gam_gam <- gamlss(formula_gamma,
    formula_sig,
    data = train, family = GA(), method = CG()
)

# save(gam_gam, file = paste0(
#     "models/severity/",
#     dataset, "/gamlss_gamma.RData"
# ))
# load(paste0("models/frequency/",
#            dataset, "/gam_pois.RData"))



params_train_gamma <- cbind(params_train_gamma,
    "GAMLSS-mu" = predict(gam_gam,
        newdata = train,
        type = "response",
        what = "mu"
    ),
    "GAMLSS-alpha" = 1 / predict(gam_gam,
        newdata = train,
        type = "response",
        what = "sigma"
    )^2
)
params_test_gamma <- cbind(params_test_gamma,
    "GAMLSS-mu" = predict(gam_gam,
        newdata = test,
        type = "response",
        what = "mu"
    ),
    "GAMLSS-alpha" = 1 / predict(gam_gam,
        newdata = test,
        type = "response",
        what = "sigma"
    )^2
)

preds_train_gamma <- cbind(preds_train_gamma, "GAMLSS" = predict(gam_gam,
    newdata = train,
    type = "response",
    what = "mu"
))
preds_test_gamma <- cbind(preds_test_gamma, "GAMLSS" = predict(gam_gam,
    newdata = test,
    type = "response",
    what = "mu"
))

preds_train_gamma_emcien <- preds_train_gamma
preds_test_gamma_emcien <- preds_test_gamma
# save(preds_train_gamma_emcien, file = paste0("predictions/preds_train_gamma_emcien.RData"))
# save(preds_test_gamma_emcien, file = paste0("predictions/preds_test_gamma_emcien.RData"))

### Results

## Computational efficiency
times

## Test RMSE

# Lognormal scale
apply(preds_test_LN, 2, rmse, actual = test$Total.Claim.Amount)

# Log scale
(rmse_test <- apply(preds_log_test_LN, 2, rmse, actual = log(test$Total.Claim.Amount)))


## Train RMSE
# Lognormal scale
apply(preds_train_LN, 2, rmse, actual = train$Total.Claim.Amount)

# Log scale
apply(preds_log_train_LN, 2, rmse, actual = log(train$Total.Claim.Amount))


## McFadden's R2 - Lognormal
prev_null <- mean(log(train$Total.Claim.Amount))
rmse_null <- rmse(
    rep(prev_null, length(test$Total.Claim.Amount)),
    log(test$Total.Claim.Amount)
)
(r2_ln <- 1 - rmse_test / rmse_null) * 100

## Test deviance
(dev_test <- apply(preds_test_gamma, 2, deviance_gamma,
    actual = test$Total.Claim.Amount
))

## Train deviance
apply(preds_train_gamma, 2, deviance_gamma, actual = train$Total.Claim.Amount)

## McFadden's R2 - Gamma
prev_null <- mean(test$Total.Claim.Amount)
dev_null <- deviance_gamma(
    test$Total.Claim.Amount,
    rep(prev_null, length(test$Total.Claim.Amount))
)
(r2_gamma <- 1 - dev_test / dev_null) * 100

## CRPS - Lognormal (lower is better)
mods_LN <- c(
    "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "PGBM", "cyc-GBM", "EGBM", "GAMLSS"
)

n_test <- length(test$Total.Claim.Amount)
sigma_test <- cbind(
    "GBM" = rep(sigma_global$GBM, n_test),
    "XGBoost" = rep(sigma_global$XGBoost, n_test),
    "LightGBM" = rep(sigma_global$LightGBM, n_test),
    "CatBoost" = rep(sigma_global$CatBoost, n_test),
    "NGBoost" = params_test_LN$NGBoost.sig,
    "XGBoostLSS" = params_test_LN$`XGBoostLSS-sig`,
    "XGBoostLSSd" = params_test_LN$`XGBoostLSSd-sig`,
    "PGBM" = params_test_LN$`PGBM-sig`,
    "cyc-GBM" = params_test_LN$`cyc-GBM-sig`,
    "EGBM" = rep(sigma_global$EGBM, n_test),
    "GAMLSS" = params_test_LN$`GAMLSS-sig`
)

crps_LN <- sapply(1:length(mods_LN), function(a) {
    mean(crps_norm(
        log(test$Total.Claim.Amount),
        preds_log_test_LN[, a],
        sigma_test[, a]
    ))
})
names(crps_LN) <- mods_LN
crps_LN

## CRPS - Gamma (lower is better)

mods_gamma <- c(
    "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "cyc-GBM", "EGBM", "GAMLSS"
)

n_test <- length(test$Total.Claim.Amount)
alpha_test <- cbind(
    "GBM" = rep(alpha_global$GBM, n_test),
    "XGBoost" = rep(alpha_global$XGBoost, n_test),
    "LightGBM" = rep(alpha_global$LightGBM, n_test),
    "CatBoost" = rep(alpha_global$CatBoost, n_test),
    "NGBoost" = params_test_gamma$NGBoost.alpha,
    "XGBoostLSS" = params_test_gamma$`XGBoostLSS.alpha`,
    "XGBoostLSSd" = params_test_gamma$`XGBoostLSSd-alpha`,
    "cyc-GBM" = params_test_gamma$`cyc-GBM-alpha`,
    "EGBM" = rep(alpha_global$EGBM, n_test),
    "GAMLSS" = params_test_gamma$`GAMLSS-alpha`
)

crps_gamma <- sapply(1:length(mods_gamma), function(a) {
    mean(crps_gamma(
        test$Total.Claim.Amount,
        alpha_test[, a],
        alpha_test[, a] / preds_test_gamma[, a]
    ))
})
names(crps_gamma) <- mods_gamma
crps_gamma

## CI coverage - Lognormal

inside_interval <- function(value, alpha, params, dist) {
    if (dist == "gamma") {
        borneinf <- qgamma((1 - alpha) / 2, params[1], params[2])
        bornesup <- qgamma((1 + alpha) / 2, params[1], params[2])
        return((value >= borneinf) & (value <= bornesup))
    }

    if (dist == "lnorm") {
        borneinf <- qlnorm((1 - alpha) / 2, params[1], params[2])
        bornesup <- qlnorm((1 + alpha) / 2, params[1], params[2])
        return((value >= borneinf) & (value <= bornesup))
    }

    if (dist == "norm") {
        borneinf <- qnorm((1 - alpha) / 2, params[1], params[2])
        bornesup <- qnorm((1 + alpha) / 2, params[1], params[2])
        return((value >= borneinf) & (value <= bornesup))
    }

    print("Distribution not available")
}

coverage_preds <- function(data, alpha, pred_param, dist) {
    mean(sapply(
        1:length(data),
        function(i) inside_interval(data[i], alpha, pred_param[i, ], dist)
    ))
}


coverages_LN50 <- sapply(1:length(mods_LN), function(a) {
    coverage_preds(
        log(test$Total.Claim.Amount),
        0.5, cbind(
            preds_log_test_LN[, a],
            sigma_test[, a]
        ),
        "norm"
    )
})
names(coverages_LN50) <- mods_LN
coverages_LN50

coverages_LN75 <- sapply(1:length(mods_LN), function(a) {
    coverage_preds(
        log(test$Total.Claim.Amount),
        0.75, cbind(
            preds_log_test_LN[, a],
            sigma_test[, a]
        ),
        "norm"
    )
})
names(coverages_LN75) <- mods_LN
coverages_LN75

coverages_LN95 <- sapply(1:length(mods_LN), function(a) {
    coverage_preds(
        log(test$Total.Claim.Amount),
        0.95, cbind(
            preds_log_test_LN[, a],
            sigma_test[, a]
        ),
        "norm"
    )
})
names(coverages_LN95) <- mods_LN
coverages_LN95

## CI coverage - Gamma
coverages_gamma50 <- sapply(1:length(mods_gamma), function(a) {
    coverage_preds(
        test$Total.Claim.Amount,
        0.5, cbind(
            alpha_test[, a],
            alpha_test[, a] / preds_test_gamma[, a]
        ),
        "gamma"
    )
})
names(coverages_gamma50) <- mods_gamma
coverages_gamma50

coverages_gamma75 <- sapply(1:length(mods_gamma), function(a) {
    coverage_preds(
        test$Total.Claim.Amount,
        0.75, cbind(
            alpha_test[, a],
            alpha_test[, a] / preds_test_gamma[, a]
        ),
        "gamma"
    )
})
names(coverages_gamma75) <- mods_gamma
coverages_gamma75

coverages_gamma95 <- sapply(1:length(mods_gamma), function(a) {
    coverage_preds(
        test$Total.Claim.Amount,
        0.95, cbind(
            alpha_test[, a],
            alpha_test[, a] / preds_test_gamma[, a]
        ),
        "gamma"
    )
})
names(coverages_gamma95) <- mods_gamma
coverages_gamma95
