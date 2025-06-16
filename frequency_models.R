#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Generic model training and evaluation - frequency

# Packages
library(caret)
library(tidyverse)
library(MetricsWeighted)
library(reticulate)
library(scoringRules)
library(MASS)

library(gbm3)
library(xgboost)
library(lightgbm)
library(catboost)
library(mgcv)
library(gamlss)

# data
dataset <- "freMPL" # Input dataset
source(paste0("preprocessing/frequency/", dataset, ".R"))
resp <- which(colnames(train) == "ClaimNb")
exposure <- which(colnames(train) == "Exposure")

print("Data ok")

dev.pois <- function(preds, clnb, expo) {
    dev_one <- function(pred, cl, ex) {
        ifelse(cl == 0, 2 * sum(-cl + (pred * ex)),
            2 * sum(cl * log(cl / (pred * ex)) - (cl - (pred * ex)))
        )
    }

    sum(sapply(1:length(preds), function(i) dev_one(preds[i], clnb[i], expo[i])))
}

# GBM - Poisson
print("GBM Poisson")
# GBM: computational efficiency
print("Computational efficiency")
debut <- Sys.time()
set.seed(20231105, sample.kind = "Rejection")


mod_gbm_final <- gbm3::gbm(ClaimNb ~ . - Exposure + offset(log(Exposure)),
    data = train,
    distribution = "poisson",
    n.trees = 1000,
    shrinkage = 0.01,
    n.minobsinnode = 5
)
end <- Sys.time()

time.gbm_pois_final <- end - debut

times <- time.gbm_pois_final
names(times) <- "GBM-pois"

# GBM: predictions
print("Tuning and predictions")
set.seed(25536)
valid.indices <- sample(1:nrow(train), 0.2 * nrow(train), FALSE)
entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]
gbmGrille <- expand.grid(
    interaction.depth = c(3, 5, 7),
    shrinkage = 0.01,
    n.minobsinnode = floor(0.01 * nrow(train))
)

ntrees <- seq(100, 2000, by = 200)
deviance_iter <- matrix(numeric(nrow(gbmGrille) * length(ntrees)),
    ncol = length(ntrees)
)

for (i in 1:nrow(gbmGrille))
{
    gbm_iter <- gbm3::gbm(ClaimNb ~ . - Exposure + offset(log(Exposure)),
        distribution = "poisson",
        n.trees = 2000L,
        interaction.depth = as.integer(gbmGrille[i, 1]),
        shrinkage = 0.01,
        n.minobsinnode = floor(0.01 * nrow(train)),
        data = entr_hyp,
        bag.fraction = 0.75
    )

    prevs_iter <- sapply(ntrees, function(a) {
        predict(gbm_iter, valid,
            n.trees = a,
            type = "response"
        )
    })
    deviance_iter[i, ] <- apply(prevs_iter, 2, function(a) {
        dev.pois(
            a,
            valid$ClaimNb,
            valid$Exposure
        )
    })
}

best_treen_gbm_pois <- ntrees[which(deviance_iter == min(deviance_iter),
    arr.ind = TRUE
)[2]]
best_gbm_pois <- gbmGrille[which(deviance_iter == min(deviance_iter),
    arr.ind = TRUE
)[1], ]

set.seed(20231105, sample.kind = "Rejection")

mod.gbm_pois_final <- gbm3::gbm(ClaimNb ~ . - Exposure + offset(log(Exposure)),
    distribution = "poisson",
    n.trees = as.integer(best_treen_gbm_pois),
    interaction.depth = as.integer(best_gbm_pois[1]),
    shrinkage = 0.01,
    n.minobsinnode = floor(0.01 * nrow(train)),
    data = train
)

save(mod.gbm_pois_final, file = paste0("models/frequency/", dataset, "/gbm_pois.RData"))

pred.gbm.pois <- predict(mod.gbm_pois_final, test,
    type = "response",
    n.trees = as.integer(best_treen_gbm_pois)
) * test$Exposure

pred.gbm.pois_train <- predict(mod.gbm_pois_final, train,
    type = "response",
    n.trees = as.integer(best_treen_gbm_pois)
) * train$Exposure

preds_train_pois <- data.frame("GBM" = pred.gbm.pois_train)
preds_test_pois <- data.frame("GBM" = pred.gbm.pois)

theta_gbm <- theta.ml(train$ClaimNb / train$Exposure, pred.gbm.pois_train / train$Exposure, limit = 20)
theta_global <- data.frame("GBM" = theta_gbm)

# XGBoost - Poisson
print("XGBoost Poisson")
# XGBoost: computational efficiency
print("Computational efficiency")
input_x_freq <- model.matrix(ClaimNb ~ . - Exposure,
    data = train
)
test_x_freq <- model.matrix(ClaimNb ~ . - Exposure,
    data = test
)

xgbMatrix_freq <- xgb.DMatrix(input_x_freq,
    label = train$ClaimNb
)
setinfo(xgbMatrix_freq, "base_margin", log(train$Exposure))
xgbMatrix_freq_test <- xgb.DMatrix(test_x_freq)
setinfo(xgbMatrix_freq_test, "base_margin", log(test$Exposure))

debut <- Sys.time()
param <- list(
    objective = "count:poisson",
    max_depth = 5,
    eta = 0.01,
    gamma = 0.1,
    subsample = 0.75,
    colsample_bytree = 0.75,
    min_child_weight = 5,
    nrounds = 1000
)


set.seed(125, sample.kind = "Rejection")

mod.xgb_pois_final <- xgboost(
    data = xgbMatrix_freq, params = param,
    nrounds = 1000, verbose = F
)

end <- Sys.time()

time.xgb_pois_final <- end - debut

times <- c(times, "XGBoost-pois" = time.xgb_pois_final)

# XGBoost: predictions
print("Tuning and predictions")
input_entr_freq <- model.matrix(ClaimNb ~ . - Exposure,
    data = entr_hyp
)

test_valid_freq <- model.matrix(ClaimNb ~ . - Exposure,
    data = valid
)

xgbMatrix_entr_freq <- xgb.DMatrix(input_entr_freq, label = entr_hyp$ClaimNb)
setinfo(xgbMatrix_entr_freq, "base_margin", log(entr_hyp$Exposure))
xgbMatrix_entr_freq_test <- xgb.DMatrix(test_valid_freq)
setinfo(xgbMatrix_entr_freq_test, "base_margin", log(valid$Exposure))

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
        objective = "count:poisson",
        max_depth = xgbGrille[i, 3],
        eta = 0.01,
        gamma = xgbGrille[i, 2],
        subsample = 0.75,
        colsample_bytree = 0.75,
        min_child_weight = floor(0.01 * nrow(train)),
        tree_method = "approx"
    )


    set.seed(125, sample.kind = "Rejection")

    mod.xgb_poisson <- xgboost(
        data = xgbMatrix_entr_freq, params = param,
        nrounds = xgbGrille[i, 4], verbose = F
    )

    prevs_iter <- predict(
        mod.xgb_poisson,
        xgbMatrix_entr_freq_test
    )


    dev_iter[i] <- dev.pois(
        prevs_iter / valid$Exposure,
        valid$ClaimNb, valid$Exposure
    )
}

best_XGB_pois <- xgbGrille[which.min(dev_iter), ]

param <- list(
    objective = "count:poisson",
    max_depth = as.integer(best_XGB_pois[3]),
    eta = 0.01,
    gamma = as.numeric(best_XGB_pois)[2],
    subsample = 0.75,
    colsample_bytree = 0.75,
    min_child_weight = floor(0.01 * nrow(train)),
    nrounds = as.integer(best_XGB_pois)[4],
    tree_method = "approx"
)

set.seed(125, sample.kind = "Rejection")

mod.xgb_pois_final <- xgboost(
    data = xgbMatrix_freq, params = param,
    nrounds = as.integer(best_XGB_pois)[4],
    verbose = F
)

save(mod.xgb_pois_final, file = paste0("models/frequency/", dataset, "/xgb_pois.RData"))


pred.xgb.pois <- predict(mod.xgb_pois_final, newdata = xgbMatrix_freq_test)

pred.train.xgb.pois <- predict(mod.xgb_pois_final, newdata = xgbMatrix_freq)


preds_train_pois <- cbind(preds_train_pois, "XGBoost" = pred.train.xgb.pois)
preds_test_pois <- cbind(preds_test_pois, "XGBoost" = pred.xgb.pois)

theta_xgb <- theta.ml(train$ClaimNb / train$Exposure,
    pred.train.xgb.pois / train$Exposure,
    limit = 20
)
theta_global <- c(theta_global, "XGBoost" = theta_xgb)

# LightGBM - Poisson
print("LightGBM Poisson")

conversion <- lgb.convert_with_rules(
    data = train[, c(-resp, -exposure)],
    rules = NULL
)
train_conv <- conversion$data
test_conv <- lgb.convert_with_rules(
    data = test[, c(-resp, -exposure)],
    rules = conversion$rules
)$data

categ_id <- names(conversion$rules) %>% sapply(function(n) {
    which(n == names(train_conv))
})


dtrain <- lgb.Dataset(train_conv %>% as.matrix(),
    label = train[, resp],
    categorical_feature = categ_id,
    init_score = log(train[, exposure])
)

dtest <- lgb.Dataset(test_conv %>% as.matrix(),
    label = test[, resp],
    categorical_feature = categ_id,
    init_score = log(test[, exposure])
)

# LightGBM: computational efficiency
print("Computational efficiency")

debut <- Sys.time()
params <- list(
    task = "train",
    objective = "poisson",
    boosting = "gbdt",
    data_sample_strategy = "goss",
    num_iterations = 1000,
    learning_rate = 0.01,
    seed = 21121,
    max_depth = 5,
    min_data_in_leaf = 5,
    first_metric_only = TRUE,
    metric = "poisson"
)

mod.lgb.pois_final <- lightgbm(data = dtrain, params = params)

end <- Sys.time()

time.mod.lgb_pois <- end - debut

times <- c(times, "LightGBM-pois" = time.mod.lgb_pois)

# LightGBM: predictions
print("Tuning and predictions")

entr_hyp <- train_conv[-valid.indices, ]
valid <- train_conv[valid.indices, ]

lgbGrille <- expand.grid(
    num_iterations = seq(100, 2000, by = 200),
    learning_rate = 0.01,
    num_leaves = 2^(2:7),
    max_depth = c(7),
    min_data_in_leaf = floor(0.01 * nrow(train)),
    feature_fraction = 0.75
)


dtrain_opti <- lgb.Dataset(entr_hyp %>% as.matrix(),
    label = train[-valid.indices, ]$ClaimNb,
    categorical_feature = categ_id,
    init_score = log(train[-valid.indices, ]$Exposure)
)

dtest_opti <- lgb.Dataset(valid %>% as.matrix(),
    label = train[valid.indices, ]$ClaimNb,
    categorical_feature = categ_id,
    init_score = log(train[valid.indices, ]$Exposure)
)

dev_iter <- numeric(nrow(lgbGrille))

for (i in 1:nrow(lgbGrille))
{
    params <- list(
        task = "train",
        objective = "poisson",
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
        metric = "poisson"
    )


    mod.lgb.pois <- lightgbm(data = dtrain_opti, params = params)

    prevs_iter <- predict(mod.lgb.pois, valid %>% as.matrix())


    dev_iter[i] <- dev.pois(
        prevs_iter, train[valid.indices, ]$ClaimNb,
        train[valid.indices, ]$Exposure
    )
}

best_LGB_pois <- lgbGrille[which.min(dev_iter), ]

params <- list(
    task = "train",
    objective = "poisson",
    boosting = "gbdt",
    data_sample_strategy = "goss",
    num_iterations = as.integer(best_LGB_pois[1]),
    learning_rate = 0.01,
    seed = 21121,
    max_depth = as.integer(best_LGB_pois[4]),
    min_data_in_leaf = floor(0.01 * nrow(train)),
    feature_fraction = 0.75,
    num_leaves = as.integer(best_LGB_pois[3]),
    first_metric_only = TRUE,
    metric = "poisson"
)

mod.lgb.pois_final <- lightgbm(data = dtrain, params = params)
# lgb.save(mod.lgb.pois_final, file = paste0("models/frequency/", dataset, "/lgb_pois.txt"))


preds.lgb_pois <- predict(mod.lgb.pois_final, test_conv %>% as.matrix()) *
    test$Exposure

preds.train.lgb_pois <- predict(mod.lgb.pois_final, train_conv %>% as.matrix()) *
    train$Exposure

preds_train_pois <- cbind(preds_train_pois, "LightGBM" = preds.train.lgb_pois)
preds_test_pois <- cbind(preds_test_pois, "LightGBM" = preds.lgb_pois)

theta.lgb <- theta.ml(train$ClaimNb / train$Exposure,
    preds.train.lgb_pois / train$Exposure,
    limit = 20
)
theta_global <- c(theta_global, "LightGBM" = theta.lgb)

# CatBoost - Poisson
print("CatBoost Poisson")

train_pool <- catboost.load_pool(
    data = train[, -c(resp, exposure)],
    label = train[, resp],
    baseline = as.matrix(log(train[, exposure]))
)
test_pool <- catboost.load_pool(
    data = test[, -c(resp, exposure)],
    label = test[, resp],
    baseline = as.matrix(log(test[, exposure]))
)

# CatBoost: computational efficiency
print("Computational efficiency")

debut <- Sys.time()
mod.catboost_pois_final <- catboost.train(
    learn_pool = train_pool,
    test_pool = test_pool,
    params = list(
        loss_function = "Poisson",
        eval_metric = "Poisson",
        depth = 5,
        iterations = 1000,
        learning_rate = 0.01,
        subsample = 0.75
    )
)

end <- Sys.time()

time.catboost_pois_final <- end - debut

times <- c(times, "CatBoost-pois" = time.catboost_pois_final)

# CatBoost: predictions
print("Tuning and predictions")

entr_hyp <- train[-valid.indices, ]
valid <- train[valid.indices, ]

catbGrille <- expand.grid(
    iterations = seq(100, 2000, by = 200),
    learning_rate = 0.01,
    depth = c(3, 5, 7),
    subsample = 0.75
)

entr_pool <- catboost.load_pool(
    data = entr_hyp[, -c(resp, exposure)],
    label = entr_hyp[, resp],
    baseline = as.matrix(log(entr_hyp[, exposure]))
)

valid_pool <- catboost.load_pool(
    data = valid[, -c(resp, exposure)],
    label = valid[, resp],
    baseline = as.matrix(log(valid[, exposure]))
)

dev_iter <- numeric(nrow(catbGrille))


for (i in 1:nrow(catbGrille))
{
    mod.catboost <- catboost.train(
        learn_pool = entr_pool,
        params = list(
            loss_function = "Poisson",
            eval_metric = "Poisson",
            depth = catbGrille[i, 3],
            iterations = catbGrille[i, 1],
            learning_rate = 0.01,
            subsample = 0.75,
            min_data_in_leaf = floor(0.01 * nrow(train))
        )
    )


    prevs_iter <- catboost.predict(mod.catboost, valid_pool,
        prediction_type = "Exponent"
    )


    dev_iter[i] <- dev.pois(
        prevs_iter / valid[, exposure],
        valid$ClaimNb, valid[, exposure]
    )
}

best_catb_pois <- catbGrille[which.min(dev_iter), ]
set.seed(1123)
mod.catboost_pois_final <- catboost.train(
    learn_pool = train_pool,
    test_pool = test_pool,
    params = list(
        loss_function = "Poisson",
        eval_metric = "Poisson",
        depth = as.integer(best_catb_pois[3]),
        iterations = as.integer(best_catb_pois[1]),
        learning_rate = 0.01,
        subsample = 0.75,
        min_data_in_leaf = floor(0.01 * nrow(train))
    )
)

save(mod.catboost_pois_final, file = paste0("models/frequency/", dataset, "/catb_pois.RData"))


preds.catboost.pois <- catboost.predict(mod.catboost_pois_final, test_pool,
    prediction_type = "Exponent"
)

preds.catboost.pois_train <- catboost.predict(mod.catboost_pois_final, train_pool,
    prediction_type = "Exponent"
)

preds_train_pois <- cbind(preds_train_pois, "CatBoost" = preds.catboost.pois_train)
preds_test_pois <- cbind(preds_test_pois, "CatBoost" = preds.catboost.pois)

theta.catb <- theta.ml(train$ClaimNb / train$Exposure,
    preds.catboost.pois_train / train$Exposure,
    limit = 20
)
theta_global <- c(theta_global, "CatBoost" = theta.catb)

# NGBoost - Poisson
print("NGBoost Poisson")
ex <- which(colnames(train_x) == "Exposure")
py$train_x_py <- r_to_py(train_x[, -ex])
py$test_x_py <- r_to_py(test_x[, -ex])
py$train_y_py <- r_to_py(train[, resp])
py$test_y_py <- r_to_py(test[, resp])
py$train_exposure_py <- r_to_py(train[, exposure])
py$test_exposure_py <- r_to_py(test[, exposure])
py$categ <- r_to_py(names(train[, c(-resp, -exposure)])[categ_id])

py$X_train_oh <- r_to_py(train_x[-valid.indices, -ex])
py$X_val_oh <- r_to_py(train_x[valid.indices, -ex])
py$y_train <- r_to_py(train[-valid.indices, resp])
py$y_val <- r_to_py(train[valid.indices, resp])
py$expo_train <- r_to_py(train[-valid.indices, exposure])
py$expo_val <- r_to_py(train[valid.indices, exposure])

py$X_train <- r_to_py(train[-valid.indices, c(-resp, -exposure)])
py$X_val <- r_to_py(train[valid.indices, c(-resp, -exposure)])
# NGBoost: computational efficiency
print("Computational efficiency")

py_run_string("from ngboost import NGBRegressor
from ngboost.distns import Poisson, NegativeBinomial
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
import time
start_time = time.time()

ngb = NGBRegressor(Dist=Poisson,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_split=2,
                                        min_samples_leaf=5,
                                        max_depth=  5,
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=1000,
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=1)
ngb.fit(train_x_py, train_y_py, init_score = np.log(pd.DataFrame(train_exposure_py)))

end_time = time.time()

time_pois_ngboost = end_time - start_time
")

times <- c(times, "NGBoost-pois" = py$time_pois_ngboost)

# NGBoost: predictions
print("Tuning and predictions")
py$dataset <- dataset
py_run_string("import itertools
import numpy as np
from joblib import dump
import os
def dev_pois(preds, clnb, expo):
    def dev_one(pred, cl, exp):
        if cl == 0:
            return 2 * (-cl + (pred * exp))
        else:
            return 2 * (cl * np.log(cl / (pred * exp)) - (cl - (pred * exp)))

    return np.sum([dev_one(preds[i], clnb[i], expo[i]) for i in range(len(preds))])

param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
    'learning_rate': [0.01],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))
    ngb = NGBRegressor(Dist=Poisson,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_split=2,
                                        min_samples_leaf=np.int64(current_params['min_child_weight']),
                                        max_depth=  np.int64(current_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(current_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
    ngb.fit(X_train_oh, y_train, init_score =  np.log(pd.DataFrame(expo_train)))

    y_pred = ngb.predict(X_val_oh, init_score = np.log(pd.DataFrame(expo_val)))
    dev = dev_pois(y_pred / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')

best_ngboost_dev = best_params

ngb = NGBRegressor(Dist=Poisson,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_split=2,
                                        min_samples_leaf = np.int64(best_params['min_child_weight']),
                                        max_depth=np.int64(best_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(best_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
np.random.seed(858285)

ngb.fit(train_x_py, train_y_py, init_score = np.log(pd.DataFrame(train_exposure_py)))

file = os.path.join('models', 'frequency', dataset, 'ngb_pois.joblib')
dump(ngb, file)
y_pred = ngb.predict(test_x_py, init_score = np.log(pd.DataFrame(test_exposure_py)))
y_pred_traindata = ngb.predict(train_x_py, init_score = np.log(pd.DataFrame(train_exposure_py)))
")

preds_train_pois <- cbind(preds_train_pois, "NGBoost" = py$y_pred_traindata)
preds_test_pois <- cbind(preds_test_pois, "NGBoost" = py$y_pred)


# NGBoost - NB2
print("NGBoost NB2")


# NGBoost: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

ngb = NGBRegressor(Dist=NegativeBinomial,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_split=2,
                                        min_samples_leaf=5,
                                        max_depth=  5,
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=1000,
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=1)


ngb.fit(train_x_py, train_y_py, init_score = np.column_stack((np.log(pd.DataFrame(train_exposure_py)),
np.zeros(len(pd.DataFrame(train_exposure_py))))))

end_time = time.time()
time_nb2_ngboost = end_time - start_time
")

times <- c(times, "NGBoost-nb2" = py$time_nb2_ngboost)

# NGBoost: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
    'learning_rate': [0.01],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900]
}

param_combinations = list(itertools.product(*param_grid.values()))


best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    ngb = NGBRegressor(Dist=NegativeBinomial,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_split=2,
                                        min_samples_leaf=np.int64(current_params['min_child_weight']),
                                        max_depth=  np.int64(current_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(current_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
    ngb.fit(X_train_oh, y_train, init_score =  np.column_stack((np.log(pd.DataFrame(expo_train)),
np.zeros(len(pd.DataFrame(expo_train))))))

    y_pred = ngb.predict(X_val_oh, init_score = np.column_stack((np.log(pd.DataFrame(expo_val)),
np.zeros(len(pd.DataFrame(expo_val))))))
    dev = dev_pois(y_pred / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')
best_ngboost_dev = best_params

ngb = NGBRegressor(Dist=NegativeBinomial,Base=DecisionTreeRegressor(criterion='friedman_mse',
                                        min_samples_split=2,
                                        min_samples_leaf = np.int64(best_params['min_child_weight']),
                                        max_depth=np.int64(best_params['max_depth']),
                                        splitter='best'),
                                    natural_gradient=True,
                                        n_estimators=np.int64(best_params['n_estimators']),
                                    learning_rate=0.01,
                                    minibatch_frac=0.75,
                                     col_sample=0.75)
np.random.seed(858285)

ngb.fit(train_x_py, train_y_py, init_score = np.column_stack((np.log(pd.DataFrame(train_exposure_py)),
np.zeros(len(pd.DataFrame(train_exposure_py))))))

y_pred = ngb.predict(test_x_py, init_score = np.column_stack((np.log(pd.DataFrame(test_exposure_py)),
np.zeros(len(pd.DataFrame(test_exposure_py))))))
y_pred_traindata = ngb.predict(train_x_py, init_score =np.column_stack((np.log(pd.DataFrame(train_exposure_py)),
np.zeros(len(pd.DataFrame(train_exposure_py))))))

Y_params = ngb.pred_dist(test_x_py, init_score =  np.column_stack((np.log(pd.DataFrame(test_exposure_py)),
np.zeros(len(pd.DataFrame(test_exposure_py))))))
Y_params_train = ngb.pred_dist(train_x_py, init_score =  np.column_stack((np.log(pd.DataFrame(train_exposure_py)),
np.zeros(len(pd.DataFrame(train_exposure_py))))))
")

preds_train_nb2 <- data.frame("NGBoost" = py$y_pred_traindata)
preds_test_nb2 <- data.frame("NGBoost" = py$y_pred)

params_train_nb2 <- data.frame(
    "NGBoost-mu" = py$Y_params_train$mu,
    "NGBoost-theta" = py$Y_params_train$theta
)
params_test_nb2 <- data.frame(
    "NGBoost-mu" = py$Y_params$mu,
    "NGBoost-theta" = py$Y_params$theta
)


# XGBoostLSS - Poisson
print("XGBoostLSS Poisson")


# XGBoostLSS: computational efficiency
print("Computational efficiency")

py_run_string("from xgboostlss.model import *
from xgboostlss.distributions.Gaussian import *
from xgboostlss.distributions.Gamma import *
from xgboostlss.distributions.Poisson import *
from xgboostlss.distributions.NegativeBinomial import *
import xgboostlss

dtrain = xgb.DMatrix(train_x_py, label= train_y_py)
dtest = xgb.DMatrix(test_x_py)

start_time = time.time()
xgblss = XGBoostLSS(
    Poisson(stabilization='None',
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
                init_score = np.array(np.log(pd.DataFrame(train_exposure_py))))
end_time = time.time()

time_pois_XGBoostLSS = end_time - start_time
")

times <- c(times, "XGBoostLSS-pois" = py$time_pois_XGBoostLSS)

# XGBoostLSS: predictions
print("Tuning and predictions")

py_run_string("param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
    'booster' : ['gbtree']}

dentr = xgb.DMatrix(X_train_oh, label= y_train)
dvalid = xgb.DMatrix(X_val_oh, label = y_val)

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    xgblss = XGBoostLSS(
    Poisson(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
    )

    xgblss.train(current_params, dentr, num_boost_round = current_params['n_estimators'],
    init_score = np.array(np.log(expo_train)).T)

    y_pred = np.array(xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.array(np.log(expo_val)).T))
    dev = dev_pois(y_pred.T / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')

best_xgblss_pois = best_params

xgblss = XGBoostLSS(
    Poisson(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = best_params

np.random.seed(59295)

xgblss.train(parameters, dtrain, num_boost_round = best_params['n_estimators'],
init_score = np.array(np.log(train_exposure_py)).T)
file = os.path.join('models', 'frequency', dataset, 'xgblss_pois.joblib')
dump(xgblss, file)

preds_XGBoostLSS_params_pois = xgblss.predict(dtest, pred_type = 'parameters',
init_score = np.array(np.log(test_exposure_py)).T)

preds_XGBoostLSS_params_pois_traindata = xgblss.predict(dtrain, pred_type = 'parameters',
init_score = np.array(np.log(train_exposure_py)).T)
")

preds_train_pois <- cbind(preds_train_pois,
    "XGBoostLSS" = py$preds_XGBoostLSS_params_pois_traindata
)
preds_test_pois <- cbind(preds_test_pois,
    "XGBoostLSS" = py$preds_XGBoostLSS_params_pois
)

# XGBoostLSS - NB2
print("XGBoostLSS NB2")


# XGBoostLSS: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

xgblss = XGBoostLSS(
    NegativeBinomial(stabilization='None',
             response_fn_mu='exp',
             response_fn_theta = 'exp',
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
                init_score = np.array([np.log(train_exposure_py),
                np.log(np.ones(shape = len(train_exposure_py)))]).T)

end_time = time.time()
time_nb2_XGBoostLSS = end_time - start_time
")

times <- c(times, "XGBoostLSS-NB2" = py$time_nb2_XGBoostLSS)

# XGBoostLSS: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
    'booster' : ['gbtree']}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):

    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    xgblss.train(current_params, dentr, num_boost_round = current_params['n_estimators'],
    init_score = np.array([np.log(expo_train),
                np.log(np.ones(shape = len(expo_train)))]).T)

    y_pred = xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.array([np.log(expo_val),
                np.log(np.ones(shape = len(expo_val)))]).T)
    dev = dev_pois(y_pred.T / expo_val, y_val, expo_val)


    print(f'Params: {current_params}, Déviance: {dev}')


    if dev < best_dev:
        best_dev = dev
        best_params = current_params




print(f'Best Params: {best_params}, Best DEV: {best_dev}')

parameters = best_params

np.random.seed(59295)

xgblss.train(parameters, dtrain, num_boost_round = best_params['n_estimators'],
    init_score = np.array([np.log(train_exposure_py),
                np.log(np.ones(shape = len(train_exposure_py)))]).T)

preds_XGBoostLSS_params_BN = xgblss.predict(dtest, pred_type = 'parameters',
init_score = np.array([np.log(test_exposure_py), np.log(np.ones(shape = len(test_exposure_py)))]).T)
preds_XGBoostLSS_params_BN_traindata = xgblss.predict(dtrain, pred_type = 'parameters',
init_score = np.array([np.log(train_exposure_py), np.log(np.ones(shape = len(train_exposure_py)))]).T)

")

preds_train_nb2 <- cbind(preds_train_nb2,
    "XGBoostLSS" = py$preds_XGBoostLSS_params_BN_traindata$mu
)
preds_test_nb2 <- cbind(preds_test_nb2,
    "XGBoostLSS" = py$preds_XGBoostLSS_params_BN$mu
)

params_train_nb2 <- cbind(params_train_nb2,
    "XGBoostLSS-mu" = py$preds_XGBoostLSS_params_BN_traindata$mu,
    "XGBoostLSS-theta" = py$preds_XGBoostLSS_params_BN_traindata$theta
)
params_test_nb2 <- cbind(params_test_nb2, data.frame(
    "XGBoostLSS-mu" = py$preds_XGBoostLSS_params_BN$mu,
    "XGBoostLSS-theta" = py$preds_XGBoostLSS_params_BN$theta
))


# XGBoostLSSd - Poisson
print("XGBoostLSSd Poisson")


# XGBoostLSSd: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

xgblss = XGBoostLSS(
    Poisson(stabilization='None',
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
                init_score = np.array(np.log(pd.DataFrame(train_exposure_py))))
end_time = time.time()

time_pois_XGBoostLSSd = end_time - start_time
")

times <- c(times, "XGBoostLSSd-pois" = py$time_pois_XGBoostLSSd)

# XGBoostLSSd: predictions
print("Tuning and predictions")

py_run_string("param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
    'n_estimators':  [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
    'booster' : ['dart'],
    'rate_drop': [0.025, 0.05]}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):
    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    xgblss = XGBoostLSS(
    Poisson(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
    )

    xgblss.train(current_params, dentr, num_boost_round = current_params['n_estimators'],
    init_score = np.array(np.log(expo_train)).T)

    y_pred = np.array(xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.array(np.log(expo_val)).T))
    dev = dev_pois(y_pred.T / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')

best_xgblss_pois = best_params

xgblss = XGBoostLSS(
    Poisson(stabilization='None',
             response_fn='exp',
             loss_fn='nll'
            )
)

parameters = best_params

np.random.seed(59295)

xgblss.train(parameters, dtrain, num_boost_round = best_params['n_estimators'],
init_score = np.array(np.log(train_exposure_py)).T)
file = os.path.join('models', 'frequency', dataset, 'xgblssd_pois.joblib')
dump(xgblss, file)

preds_XGBoostLSSd_params_pois = xgblss.predict(dtest, pred_type = 'parameters',
init_score = np.array(np.log(test_exposure_py)).T)

preds_XGBoostLSSd_params_pois_traindata = xgblss.predict(dtrain, pred_type = 'parameters',
init_score = np.array(np.log(train_exposure_py)).T)
")

preds_train_pois <- cbind(preds_train_pois,
    "XGBoostLSSd" = py$preds_XGBoostLSSd_params_pois_traindata
)
preds_test_pois <- cbind(preds_test_pois,
    "XGBoostLSSd" = py$preds_XGBoostLSSd_params_pois
)

# XGBoostLSSd - NB2
print("XGBoostLSSd NB2")


# XGBoostLSSd: computational efficiency
print("Computational efficiency")

py_run_string("
start_time = time.time()

xgblss = XGBoostLSS(
    NegativeBinomial(stabilization='None',
             response_fn_mu='exp',
             response_fn_theta = 'exp',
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
                init_score = np.array([np.log(train_exposure_py),
                np.log(np.ones(shape = len(train_exposure_py)))]).T)

end_time = time.time()
time_nb2_XGBoostLSSd = end_time - start_time

")

times <- c(times, "XGBoostLSSd-NB2" = py$time_nb2_XGBoostLSSd)

# XGBoostLSSd: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'gamma': [0.01, 0.5, 1, 1.5],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
    'n_estimators': [100,  300,  500, 700,  900,
                    1100,  1300, 1500, 1700, 1900],
              'booster' : ['dart'],
              'rate_drop': [0.025, 0.05]}

param_combinations = list(itertools.product(*param_grid.values()))

best_params = None
best_dev = float('inf')

for i in range(len(param_combinations)):

    current_params = dict(zip(param_grid.keys(), param_combinations[i]))

    xgblss.train(current_params, dentr, num_boost_round = current_params['n_estimators'],
    init_score = np.array([np.log(expo_train),
                np.log(np.ones(shape = len(expo_train)))]).T)

    y_pred = xgblss.predict(dvalid, pred_type = 'parameters',
    init_score = np.array([np.log(expo_val),
                np.log(np.ones(shape = len(expo_val)))]).T)
    dev = dev_pois(y_pred.T / expo_val, y_val, expo_val)


    print(f'Params: {current_params}, Déviance: {dev}')


    if dev < best_dev:
        best_dev = dev
        best_params = current_params




print(f'Best Params: {best_params}, Best DEV: {best_dev}')

parameters = best_params

np.random.seed(59295)

xgblss.train(parameters, dtrain, num_boost_round = best_params['n_estimators'],
    init_score = np.array([np.log(train_exposure_py),
                np.log(np.ones(shape = len(train_exposure_py)))]).T)

preds_XGBoostLSSd_params_BN = xgblss.predict(dtest, pred_type = 'parameters',
init_score = np.array([np.log(test_exposure_py), np.log(np.ones(shape = len(test_exposure_py)))]).T)
preds_XGBoostLSSd_params_BN_traindata = xgblss.predict(dtrain, pred_type = 'parameters',
init_score = np.array([np.log(train_exposure_py), np.log(np.ones(shape = len(train_exposure_py)))]).T)

")

preds_train_nb2 <- cbind(preds_train_nb2,
    "XGBoostLSSd" = py$preds_XGBoostLSSd_params_BN_traindata$mu
)
preds_test_nb2 <- cbind(preds_test_nb2,
    "XGBoostLSSd" = py$preds_XGBoostLSSd_params_BN$mu
)

params_train_nb2 <- cbind(params_train_nb2,
    "XGBoostLSSd-mu" = py$preds_XGBoostLSSd_params_BN_traindata$mu,
    "XGBoostLSSd-theta" = py$preds_XGBoostLSSd_params_BN_traindata$theta
)
params_test_nb2 <- cbind(params_test_nb2, data.frame(
    "XGBoostLSSd-mu" = py$preds_XGBoostLSSd_params_BN$mu,
    "XGBoostLSSd-theta" = py$preds_XGBoostLSSd_params_BN$theta
))
# cyc-GBM - Poisson
print("cyc-GBM Poisson")


# cyc-GBM: computational efficiency
print("Computational efficiency")

py_run_string("from cyc_gbm import CyclicalGradientBooster
start_time = time.time()
model = CyclicalGradientBooster(
                       distribution='neg_bin',
                       learning_rate=0.01,
                       n_estimators=[1000, 1],
                       min_samples_leaf=
                       np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth=5,
                       init_score = [np.log(train_exposure_py) +
                       np.log(np.mean(train_y_py)), np.log(np.ones(len(train_exposure_py)))])

model.fit(train_x_py, np.array(train_y_py))
end_time = time.time()

time_pois_cycgbm = end_time - start_time
")

times <- c(times, "cyc-GBM-pois" = py$time_pois_cycgbm)

# cyc-GBM: predictions
print("Tuning and predictions")

py_run_string("
param_grid = {'eta' : [0.01],
    'max_depth': [3, 5, 7],
    'colsample_bytree': [0.75],
    'min_child_weight' : [np.floor(0.01 * X_train_oh.shape[0])],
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
                       distribution='neg_bin',
                       learning_rate=0.01,
                       n_estimators= [current_params['n_estimators'], 1],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= current_params['max_depth'],
                       init_score = [np.log(expo_train) + np.log(np.mean(y_train)),
                       np.log(np.ones(len(y_train)))])

    model.fit(X_train_oh, np.array(y_train))
    y_pred = np.exp(model.predict(X_val_oh, init_score = np.transpose(np.column_stack((np.log(expo_val) +
    np.log(np.mean(y_train)), np.log(np.ones(len(expo_val)))))))[0])
    dev = dev_pois(y_pred / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')

model = CyclicalGradientBooster(
                       distribution='neg_bin',
                       learning_rate=0.01,
                       n_estimators= [best_params['n_estimators'], 1],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= best_params['max_depth'],
                       init_score = [np.log(train_exposure_py) + np.log(np.mean(train_y_py)),
                       np.log(np.ones(len(train_exposure_py)))])

np.random.seed(14814)

model.fit(train_x_py, np.array(train_y_py))
file = os.path.join('models', 'frequency', dataset, 'cycgbm_pois.joblib')
dump(model, file)

pred_pois_cycgbm = np.exp(model.predict(test_x_py,
init_score = np.transpose(np.column_stack((np.log(test_exposure_py) +
np.log(np.mean(train_y_py)), np.log(np.ones(len(test_exposure_py)))))))[0])

pred_pois_cycgbm_train = np.exp(model.predict(train_x_py,
init_score = np.transpose(np.column_stack((np.log(train_exposure_py) +
np.log(np.mean(train_y_py)), np.log(np.ones(len(train_exposure_py)))))))[0])

")

preds_train_pois <- cbind(preds_train_pois, "cyc-GBM" = py$pred_pois_cycgbm_train)
preds_test_pois <- cbind(preds_test_pois, "cyc-GBM" = py$pred_pois_cycgbm)

# cyc-GBM - NB2
print("cyc-GBM NB2")


# cyc-GBM: computational efficiency
print("Computational efficiency")

py_run_string("from cyc_gbm import CyclicalGradientBooster
start_time = time.time()
model = CyclicalGradientBooster(
                       distribution='neg_bin',
                       learning_rate=0.01,
                       n_estimators=1000,
                       min_samples_leaf=
                       np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth=5,
                       init_score = [np.log(train_exposure_py) +
                       np.log(np.mean(train_y_py)), np.log(np.ones(len(train_exposure_py)))])

model.fit(train_x_py, np.array(train_y_py))
end_time = time.time()

time_nb2_cycgbm = end_time - start_time
")

times <- c(times, "cyc-GBM-NB2" = py$time_nb2_cycgbm)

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
                       distribution='neg_bin',
                       learning_rate=0.01,
                       n_estimators= current_params['n_estimators'],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= current_params['max_depth'],
                       init_score = [np.log(expo_train) + np.log(np.mean(y_train)),
                       np.log(np.ones(len(y_train)))])

    model.fit(X_train_oh, np.array(y_train))
    y_pred = np.exp(model.predict(X_val_oh, init_score = np.transpose(np.column_stack((np.log(expo_val) +
    np.log(np.mean(y_train)), np.log(np.ones(len(expo_val)))))))[0])
    dev = dev_pois(y_pred / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    if dev < best_dev:
        best_dev = dev
        best_params = current_params

print(f'Best Params: {best_params}, Best DEV: {best_dev}')

model = CyclicalGradientBooster(
                       distribution='neg_bin',
                       learning_rate=0.01,
                       n_estimators= best_params['n_estimators'],
                       min_samples_leaf= np.floor(0.01 * train_x_py.shape[0]).astype(int),
                       max_depth= best_params['max_depth'],
                       init_score = [np.log(train_exposure_py) + np.log(np.mean(train_y_py)),
                       np.log(np.ones(len(train_exposure_py)))])

np.random.seed(14814)

model.fit(train_x_py, np.array(train_y_py))

pred_nb2_cycgbm = np.exp(model.predict(test_x_py,
init_score = np.transpose(np.column_stack((np.log(test_exposure_py) +
np.log(np.mean(train_y_py)), np.log(np.ones(len(test_exposure_py)))))))[0])

pred_nb2_cycgbm_train = np.exp(model.predict(train_x_py,
init_score = np.transpose(np.column_stack((np.log(train_exposure_py) +
np.log(np.mean(train_y_py)), np.log(np.ones(len(train_exposure_py)))))))[0])

pred_nb2_cycgbm_theta = np.exp(model.predict(test_x_py,
init_score = np.transpose(np.column_stack((np.log(test_exposure_py) +
np.log(np.mean(train_y_py)), np.log(np.ones(len(test_exposure_py)))))))[1])

pred_nb2_cycgbm_train_theta = np.exp(model.predict(train_x_py,
init_score = np.transpose(np.column_stack((np.log(train_exposure_py) +
np.log(np.mean(train_y_py)), np.log(np.ones(len(train_exposure_py)))))))[1])
")

preds_train_nb2 <- cbind(preds_train_nb2, "cyc-GBM" = py$pred_nb2_cycgbm_train)
preds_test_nb2 <- cbind(preds_test_nb2, "cyc-GBM" = py$pred_nb2_cycgbm)


params_train_nb2 <- cbind(params_train_nb2,
    "cyc-GBM-mu" = py$pred_nb2_cycgbm_train,
    "cyc-GBM-theta" = py$pred_nb2_cycgbm_train_theta
)
params_test_nb2 <- cbind(params_test_nb2, data.frame(
    "cyc-GBM-mu" = py$pred_nb2_cycgbm,
    "cyc-GBM-theta" = py$pred_nb2_cycgbm_theta
))

# EGBM - Poisson
print("EGBM Poisson")

py$test <- r_to_py(test[, c(-resp, -exposure)])
py$train <- r_to_py(train[, c(-resp, -exposure)])
py$names <- r_to_py(names(train[, c(-resp, -exposure)]))
types <- rep("continuous", length(names(train[, c(-resp, -exposure)])))
types[categ_id] <- "nominal"
py$types <- r_to_py(types)

# EGBM: computational efficiency
print("Computational efficiency")

py_run_string("from interpret.glassbox import ExplainableBoostingRegressor
start_time = time.time()

ebm = ExplainableBoostingRegressor(names, types,
interactions= 0.75, smoothing_rounds=1000, cyclic_progress=0.0,
objective = 'poisson_deviance')
ebm.fit(train, train_y_py, init_score = np.log(train_exposure_py))

end_time = time.time()

time_pois_egbm = end_time - start_time
")

times <- c(times, "EGBM-pois" = py$time_pois_egbm)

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
                    smoothing_rounds= current_params['max_rounds'], cyclic_progress=0.0,
    objective = 'poisson_deviance')
    ebm.fit(X_train, y_train, init_score = np.log(expo_train))


    y_pred = ebm.predict(X_val, init_score = np.log(expo_val))
    dev = dev_pois(y_pred / expo_val, y_val, expo_val)

    print(f'Params: {current_params}, DEV: {dev}')

    # Update the best hyperparameters if the current one is better
    if dev < best_dev:
        best_dev = dev
        best_params = current_params


print(f'Best Params: {best_params}, Best DEV: {best_dev}')

best_egbm_poisson = best_params

np.random.seed(258385)

ebm = ExplainableBoostingRegressor(names, types,
interactions= best_egbm_poisson['interactions'],
smoothing_rounds= best_egbm_poisson['max_rounds'], cyclic_progress=0.0,
objective = 'poisson_deviance')
ebm.fit(train, train_y_py, init_score = np.log(train_exposure_py))
file = os.path.join('models', 'frequency', dataset, 'egbm_pois.joblib')
dump(ebm, file)

pred_pois_egbm = ebm.predict(test, init_score = np.log(test_exposure_py))
fitted_pois_egbm = ebm.predict(train, init_score = np.log(train_exposure_py))
")

preds_train_pois <- cbind(preds_train_pois, "EGBM" = py$fitted_pois_egbm)
preds_test_pois <- cbind(preds_test_pois, "EGBM" = py$pred_pois_egbm)

theta.egbm <- theta.ml(train$ClaimNb / train$Exposure,
    py$fitted_pois_egbm / train$Exposure,
    limit = 20
)
theta_global <- c(theta_global, "EGBM" = theta.egbm)

## GAM Poisson
cat_feat <- names(train[c(-resp, -exposure)])[categ_id]
cont_feat <- names(train[c(-resp, -exposure)])[c(-categ_id)]
response_var <- names(train)[resp]
offset_var <- names(train)[exposure]

formula_pois <- as.formula(paste(
    paste(response_var, "~"),
    if (!is.null(offset_var)) {
        paste("offset(log(", offset_var, "))")
    },
    if (length(cat_feat) != 0) {
        "+"
    },
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        "+"
    },
    paste(sapply(cont_feat, function(x) {
        paste0("s(", x, ")")
    }), collapse = " + "),
    if (is.null(offset_var) & length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))


gam_poisson <- mgcv::gam(formula_pois,
    data = train, family = poisson(), method = "REML",
    select = TRUE
)

save(gam_poisson, file = paste0(
    "models/frequency/",
    dataset, "/gam_pois.RData"
))
# load(paste0("models/frequency/",
#            dataset, "/gam_pois.RData"))

preds_train_pois <- cbind(preds_train_pois, "GAM" = predict(gam_poisson, train,
    type = "response"
) / train$Exposure)
preds_test_pois <- cbind(preds_test_pois, "GAM" = predict(gam_poisson, test,
    type = "response"
) / test$Exposure)

## GAMLSS Negative Binomial

formula_mu <- as.formula(paste(
    paste(response_var, "~"),
    if (!is.null(offset_var)) {
        paste("offset(", offset_var, ")")
    },
    if (length(cat_feat) != 0) {
        "+"
    },
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        "+"
    },
    paste(sapply(cont_feat, function(x) {
        paste0("cs(", x, ")")
    }), collapse = " + "),
    if (is.null(offset_var) & length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))

formula_sigma <- as.formula(paste(
    "~",
    paste(cat_feat, collapse = " + "),
    if (length(cont_feat) != 0) {
        ""
    },
    paste(sapply(cont_feat, function(x) {
        paste0("cs(", x, ")")
    }), collapse = " + "),
    if (is.null(offset_var) & length(cat_feat) == 0 & length(cont_feat) == 0) {
        1
    }
))


gamlss_nb <- gamlss(formula_mu,
    sigma.formula = formula_sigma, family = NBI(), method = CG(),
    data = train, mu.start = 0.01
)

save(gamlss_nb, file = paste0("models/frequency/", dataset, "/gamlss_nb.RData"))
# load(paste0("models/frequency/", dataset, "/gamlss_nb.RData"))

summary(gamlss_nb)

preds_train_nb2 <- cbind(preds_train_nb2,
    "GAMLSS" = predict(gamlss_nb,
        newdata = train,
        what = "mu", type = "response"
    )
)

preds_test_nb2 <- cbind(preds_test_nb2,
    "GAMLSS" = predict(gamlss_nb,
        newdata = test,
        what = "mu", type = "response"
    )
)


params_train_nb2 <- cbind(params_train_nb2,
    "GAMLSS-mu" = predict(gamlss_nb,
        newdata = train,
        what = "mu", type = "response"
    ),
    "GAMLSS-theta" = predict(gamlss_nb,
        newdata = train,
        what = "sigma", type = "response"
    )
)

params_test_nb2 <- cbind(
    params_test_nb2,
    data.frame(
        "GAMLSS-mu" = predict(gamlss_nb,
            newdata = test,
            what = "mu", type = "response"
        ),
        "GAMLSS-theta" = predict(gamlss_nb,
            newdata = test,
            what = "sigma", type = "response"
        )
    )
)

### Results

## Computational efficiency
times

## Test dev
(dev_test <- apply(
    preds_test_pois, 2, dev.pois,
    test$ClaimNb, test$Exposure
))

## Train dev
(dev_train <- apply(
    preds_train_pois / train$Exposure, 2, dev.pois,
    train$ClaimNb, train$Exposure
))


## McFadden's R2 - Poisson
prev_null <- mean(train$ClaimNb / train$Exposure)
dev_null <- dev.pois(
    rep(prev_null, length(test$ClaimNb)),
    test$ClaimNb, test$Exposure
)
(r2_ln <- 1 - dev_test / dev_null) * 100

## Test deviance
(dev_test <- apply(preds_test_gamma, 2, deviance_gamma,
    actual = test$Total.Claim.Amount
))
### DPIT Residuals

empcdf_i <- function(i, res_i, lambda1f) {
    qres <- qpois(res_i, lambda = lambda1f) - 1
    pres <- ppois(qres, lambda = lambda1f)
    pres[i] <- 0
    sum(pres) / (n - 1)
}

resid.pois <- function(y, lambda1f) {
    # browser()
    n <- length(y)
    res <- ppois(y, lambda = lambda1f)
    empcdf <- rep(NA, n)
    for (i in 1:n) {
        qres <- qpois(res[i], lambda = lambda1f) - 1
        pres <- ppois(qres, lambda = lambda1f)
        pres[i] <- 0
        empcdf[i] <- sum(pres) / (n - 1)
        print(paste("Resid", i, "computed"))
    }

    return(empcdf)
}

resid.BN <- function(y, mu, theta) {
    # browser()
    n <- length(y)
    res <- pnbinom(y, size = theta, mu = mu)
    empcdf <- rep(NA, n)
    for (i in 1:n) {
        qres <- qnbinom(res[i], size = theta, mu = mu) - 1
        pres <- pnbinom(qres, size = theta, mu = mu)
        pres[i] <- 0
        empcdf[i] <- sum(pres) / (n - 1)
        print(paste("Resid", i, "computed"))
    }

    return(empcdf)
}

## CRPS - NB2 (lower is better)
set.seed(4131)
residuals <- apply(preds_test_pois, 2, resid.pois, y = test$ClaimNb)
crps_unif_pois <- apply(residuals, 2, function(a) mean(crps_unif(a)))
names(crps_unif_pois) <- names(preds_test_pois)
crps_unif_pois

## CRPS - NB2 (lower is better)

n_test <- length(test$ClaimNb)
theta_test <- cbind(
    "GBM" = rep(theta_global$GBM, n_test),
    "XGBoost" = rep(theta_global$XGBoost, n_test),
    "LightGBM" = rep(theta_global$LightGBM, n_test),
    "CatBoost" = rep(theta_global$CatBoost, n_test),
    "NGBoost" = params_test_nb2$NGBoost.theta,
    "XGBoostLSS" = params_test_nb2$XGBoostLSS.theta,
    "XGBoostLSSd" = params_test_nb2$XGBoostLSSd.theta,
    "cyc-GBM" = params_test_nb2$cyc.GBM.theta,
    "EGBM" = rep(theta_global$EGBM, n_test)
)

preds_test <- cbind(
    "GBM" = preds_test_pois$GBM,
    "XGBoost" = preds_test_pois$XGBoost,
    "LightGBM" = preds_test_pois$LightGBM,
    "CatBoost" = preds_test_pois$CatBoost,
    "NGBoost" = preds_test_nb2$NGBoost,
    "XGBoostLSS" = preds_test_nb2$XGBoostLSS,
    "XGBoostLSSd" = preds_test_nb2$XGBoostLSSd,
    "cyc-GBM" = preds_test_nb2$`cyc-GBM`,
    "EGBM" = preds_test_pois$EGBM
)

set.seed(4131)
residuals <- sapply(1:dim(preds_test)[2], function(a) {
    resid.BN(
        y = test$ClaimNb,
        mu = preds_test[, a],
        theta = theta_test[, a]
    )
})
crps_unif_nb2 <- apply(residuals, 2, function(a) mean(crps_unif(a)))
names(crps_unif_nb2) <- names(preds_test)
crps_unif_nb2
