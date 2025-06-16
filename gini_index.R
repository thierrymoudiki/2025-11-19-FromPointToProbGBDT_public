#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.
library(viridis)
library(RColorBrewer)
library(ggplot2)
library(ggpubr)
library(tidyr)
library(reticulate)
library(xgboost)
library(lightgbm)
library(gbm3)
library(catboost)
library(gamlss)
### Comparison of the resulting tariff structures - BelgianMTPL
source("preprocessing/frequency/BelgianMTPL.R")
test_belgianmtpl <- test

### Frequency
load("predictions/preds_test_pois_REBALgamlss.RData")
preds_test_pois_belgian <- preds_test_pois_belgian_rebalok
P_freq <- sapply(1:ncol(preds_test_pois_belgian), function(a)
                    preds_test_pois_belgian[, a] * test$Exposure)


### Severity
source("preprocessing/frequency/BelgianMTPL_P.R")
test_belgianmtpl_P <- test
dataset <- "BelgianMTPL"

load("models/severity/BelgianMTPL/glm_belgian.RData")
P_sev <- data.frame("GLM" = predict(glm_gamma, test_belgianmtpl_P,
                                    type = "response"))

load("models/severity/BelgianMTPL/gbm_gamma.RData")
P_sev <- cbind(P_sev, "GBM" = predict(mod.gbm.gamma, test_belgianmtpl_P,
                                    type = "response",
                                    n.trees = mod.gbm.gamma$params$num_trees))

load("models/severity/BelgianMTPL/xgb_gamma.RData")
test_matrix <- model.matrix(Total.Claim.Amount ~. - Exposure, test_belgianmtpl_P)
P_sev <- cbind(P_sev, "XGBoost" = predict(mod.xgb_GAMMA_final, test_matrix))

mod_lgb <- lgb.load(paste0("models/severity/", dataset, "/lgb_gamma.txt"))
conversion <- lgb.convert_with_rules(data = train[, c(-1, -2)], rules = NULL)
test_conv <- lgb.convert_with_rules(data = test_belgianmtpl_P[, c(-1, -2)],
                                    rules = conversion$rules)$data

P_sev <- cbind(P_sev, "LightGBM" = predict(mod_lgb, test_conv %>% as.matrix))

py$test <- test_belgianmtpl_P[, c(-1, -2)]
py$dataset <- dataset
py_run_string("from joblib import load
import os
file = os.path.join('models', 'severity', dataset, 'catb_gamma.joblib')
print(file)
model = load(file)
preds_catb = model.predict(test)")

P_sev <- cbind(P_sev, "CatBoost" = py$preds_catb)

py$test_x_oh <- r_to_py(test_x[, -1])
py_run_string("import numpy as np
file = os.path.join('models', 'severity', dataset, 'ngb_gamma.joblib')
print(file)
model = load(file)
y_ngb = model.predict(test_x_oh, init_score =  np.zeros((len(test_x_oh), 2)))")

P_sev <- cbind(P_sev, "NGBoost" = py$y_ngb)


py$test_y_py <- r_to_py(test_belgianmtpl_P$Total.Claim.Amount)

py_run_string("import cyc_gbm
import xgboost as xgb
file = os.path.join('models', 'severity', dataset, 'xgblss_gamma.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_oh), 2)))
y_xgblss = pred_xgblss['concentration'] / pred_xgblss['rate']")

P_sev <- cbind(P_sev, "XGBoostLSS" = unname(py$y_xgblss))


py_run_string("
file = os.path.join('models', 'severity', dataset, 'xgblssd_gamma.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_oh), 2)))
y_xgblssd = pred_xgblss['concentration'] / pred_xgblss['rate']")

P_sev <- cbind(P_sev, "XGBoostLSSd" = unname(py$y_xgblssd))

py_run_string("
file = os.path.join('models', 'severity', dataset, 'cycgbm_gamma.joblib')
print(file)
model = load(file)
parm_testcyc = model.predict(test_x_oh, init_score = model.z0[:, None])
pred_gamma_cycgbm = np.exp(parm_testcyc[0])")

P_sev <- cbind(P_sev, "cyc.GBM" = unname(py$pred_gamma_cycgbm))

py_run_string("
file = os.path.join('models', 'severity', dataset, 'egbm_gamma.joblib')
print(file)
model = load(file)
y_egbm = model.predict(test)")

P_sev <- cbind(P_sev, "EGBM" = unname(py$y_egbm))

load("models/severity/BelgianMTPL/gamlss_gamma.RData")
P_sev <- cbind(P_sev, "GAMLSS" = unname(exp(predict(gam_gam,
                                                newdata = test_belgianmtpl_P[, -1],
                                                what = "mu"))))

load("predictions/rebal_ratio_belgian_gamma.RData")

P_sevrebal <- data.frame(sapply(1:ncol(preds_test_pois_belgian), function(a)
                    P_sev[, a] * rebal_ratio_belgianmtpl_gamma[a]))
colnames(P_sevrebal) <- colnames(preds_test_pois_belgian)
dim(P_freq)
dim(P_sev)

primes <- P_freq * P_sevrebal
colnames(primes)[9] <- "cyc.GBM"
test_gini <- cbind("amount" = test_belgianmtpl_P$Total.Claim.Amount, primes)


cplm::gini(loss = 'amount',
           score = colnames(preds_test_pois_belgian),
           data = test_gini)


### Comparison of the resulting tariff structures - freMTPL
### Frequency
source("preprocessing/frequency/freMTPL_P.R")
test_fremtpl_P <- test

dataset <- "freMTPL"

load("models/frequency/freMTPL/glm_poisson_freMTPL.RData")
P_freq <- data.frame("GLM" = unname(predict(glm_poisson_final, test_fremtpl_P,
                                    type = "response")))

load("models/frequency/freMTPL/gbm_pois.RData")
P_freq <- cbind(P_freq, "GBM" = predict(mod.gbm_pois_final, test_fremtpl_P,
                                      type = "response",
                                      n.trees = mod.gbm_pois_final$params$num_trees) *
                    test$Exposure)

load("models/frequency/freMTPL/xgb_pois.RData")
test_matrix <- model.matrix(Total.Claim.Amount ~. - Exposure, test_fremtpl_P)
xgbMatrix_freq_test <- xgb.DMatrix(test_matrix)
setinfo(xgbMatrix_freq_test,"base_margin",log(test$Exposure))
P_freq <- cbind(P_freq, "XGBoost" = predict(mod.xgb_pois_final, test_matrix))

mod_lgb <- lgb.load(paste0("models/frequency/", dataset, "/lgb_pois.txt"))
conversion <- lgb.convert_with_rules(data = train[, c(-10, -11)],
                                     rules = NULL)
test_conv <- lgb.convert_with_rules(data = test_fremtpl_P[, c(-10, -11)],
                                    rules = conversion$rules)$data

P_freq <- cbind(P_freq, "LightGBM" = predict(mod_lgb, test_conv %>% as.matrix) *
                    test_fremtpl_P$Exposure)


load("models/frequency/freMTPL/catb_pois.RData")
test_pool <- catboost.load_pool(data=test_fremtpl_P[, -c(10, 11)],
                                label = test_fremtpl_P[,10],
                                baseline = as.matrix(log(test_fremtpl_P[, 11])))
preds.catboost.pois <- catboost.predict(mod.catboost_pois_final, test_pool,
                                        prediction_type = "Exponent")

P_freq <- cbind(P_freq, "CatBoost" = preds.catboost.pois)


py$test <- test_fremtpl_P[, c(-10, -11)]
py$dataset <- dataset
py$test_x_oh <- r_to_py(test_x[, -6])
py$exposure <- r_to_py(test_fremtpl_P$Exposure)
py_run_string("from joblib import load
import numpy as np
import os
file = os.path.join('models', 'frequency', dataset, 'ngb_pois.joblib')
print(file)
model = load(file)
y_ngb = model.predict(test_x_oh, init_score = np.log(exposure).reshape(-1, 1))")

P_freq <- cbind(P_freq, "NGBoost" = py$y_ngb)


py_run_string("import xgboost as xgb
file = os.path.join('models', 'frequency', dataset, 'xgblss_pois.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.log(exposure).reshape(-1, 1))
y_xgblss = pred_xgblss")

P_freq <- cbind(P_freq, "XGBoostLSS" = unname(py$y_xgblss))


py_run_string("
file = os.path.join('models', 'frequency', dataset, 'xgblssd_pois.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score =  np.log(exposure).reshape(-1, 1))
y_xgblssd = pred_xgblss")

P_freq <- cbind(P_freq, "XGBoostLSSd" = unname(py$y_xgblssd))

py_run_string("
file = os.path.join('models', 'frequency', dataset, 'cycgbm_pois.joblib')
print(file)
model = load(file)
parm_testcyc = model.predict(test_x_oh, init_score = np.log(exposure))
pred_pois_cycgbm = np.exp(parm_testcyc[0])")

P_freq <- cbind(P_freq, "cyc.GBM" = unname(py$pred_pois_cycgbm))

py_run_string("
file = os.path.join('models', 'frequency', dataset, 'egbm_pois.joblib')
print(file)
model = load(file)
y_egbm = model.predict(test, init_score = np.log(exposure))")

P_freq <- cbind(P_freq, "EGBM" = unname(py$y_egbm))

load("models/frequency/freMTPL/gam_pois.RData")
P_freq <- cbind(P_freq,
                "GAMLSS" = mgcv::predict.gam(gam_poisson,
                                   newdata = test_fremtpl_P, type = "response"))


load("predictions/rebal_ratio_freMTPL_pois.RData")

P_freqrebal <- data.frame(sapply(1:ncol(P_freq), function(a)
    P_freq[, a] * rebal_ratio_freMTPL[a]))
colnames(P_freqrebal) <- colnames(P_freq)


### Severity
load("models/severity/freMTPL/glm_fremtpl.RData")
P_sev <- data.frame("GLM" = predict(glm_gamma_final, test_fremtpl_P,
                                    type = "response"))

load("models/severity/freMTPL/gbm_gamma.RData")
P_sev <- cbind(P_sev, "GBM" = predict(mod.gbm.gamma, test_fremtpl_P,
                                      type = "response",
                                      n.trees = mod.gbm.gamma$params$num_trees))

load("models/severity/freMTPL/xgb_gamma.RData")
test_matrix <- model.matrix(Total.Claim.Amount ~. - Exposure, test_fremtpl_P)
P_sev <- cbind(P_sev, "XGBoost" = predict(mod.xgb_GAMMA_final, test_matrix))

mod_lgb <- lgb.load(paste0("models/severity/", dataset, "/lgb_gamma.txt"))
test_conv <- lgb.convert_with_rules(data = test_fremtpl_P[, c(-10, -11)],
                                    rules = conversion$rules)$data

P_sev <- cbind(P_sev, "LightGBM" = predict(mod_lgb, test_conv %>% as.matrix))

py_run_string("from joblib import load
import os
file = os.path.join('models', 'severity', dataset, 'catb_gamma.joblib')
print(file)
model = load(file)
preds_catb = model.predict(test)")

P_sev <- cbind(P_sev, "CatBoost" = py$preds_catb)

py_run_string("
file = os.path.join('models', 'severity', dataset, 'ngb_gamma.joblib')
print(file)
model = load(file)
y_ngb = model.predict(test_x_oh, init_score =  np.zeros((len(test_x_oh), 2)))")

P_sev <- cbind(P_sev, "NGBoost" = py$y_ngb)


py_run_string("
file = os.path.join('models', 'severity', dataset, 'xgblss_gamma.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_oh), 2)))
y_xgblss = pred_xgblss['concentration'] / pred_xgblss['rate']")

P_sev <- cbind(P_sev, "XGBoostLSS" = unname(py$y_xgblss))


py_run_string("
file = os.path.join('models', 'severity', dataset, 'xgblssd_gamma.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.zeros((len(test_x_oh), 2)))
y_xgblssd = pred_xgblss['concentration'] / pred_xgblss['rate']")

P_sev <- cbind(P_sev, "XGBoostLSSd" = unname(py$y_xgblssd))

py_run_string("
file = os.path.join('models', 'severity', dataset, 'cycgbm_gamma.joblib')
print(file)
model = load(file)
parm_testcyc = model.predict(test_x_oh, init_score = model.z0[:, None])
pred_gamma_cycgbm = np.exp(parm_testcyc[0])")

P_sev <- cbind(P_sev, "cyc.GBM" = unname(py$pred_gamma_cycgbm))

py_run_string("
file = os.path.join('models', 'severity', dataset, 'egbm_gamma.joblib')
print(file)
model = load(file)
y_egbm = model.predict(test)")

P_sev <- cbind(P_sev, "EGBM" = unname(py$y_egbm))

load("models/severity/freMTPL/gamlss_gamma.RData")

P_sev <- cbind(P_sev, "GAMLSS" = unname(predict(gam_gam,
                                                newdata = test_fremtpl_P[, c(-10, -11)],
                                                what = "mu",
                                                type = "response")))

load("predictions/rebal_ratio_fremtpl_gamma.RData")

P_sevrebal <- data.frame(sapply(1:ncol(P_sev), function(a)
    P_sev[, a] * rebal_ratio_freMTPL_gamma[a]))
colnames(P_sevrebal) <- colnames(P_sev)
dim(P_freqrebal)
dim(P_sevrebal)

primes <- P_freqrebal * P_sevrebal
test_gini <- cbind("amount" = test_fremtpl_P$Total.Claim.Amount, primes)


cplm::gini(loss = 'amount',
           score = colnames(P_sev),
           data = test_gini)

