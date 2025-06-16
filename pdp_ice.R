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
library(catboost)
library(gbm3)
library(dplyr)
### Comparison of the resulting tariff structures - freMTPL
### Frequency
source("preprocessing/frequency/BelgianMTPL.R")

variable <- "ageph"

### GBM
load("models/frequency/BelgianMTPL/gbm_pois.RData")

explain_gbm <- function(xl, var, mod, data) {
    test_x <- data[, c(-1, -2)]
    test_x[, var] <- xl
    print(xl)
    predict(mod, test_x,
        type = "response",
        n.trees = mod$params$num_trees
    ) * data$Exposure
}


ageph <- seq(18, 95, by = 0.5)
df_gbm <- data.frame(sapply(ageph, explain_gbm,
    var = variable,
    mod.gbm_pois_final, test
))
colnames(df_gbm) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_gbm, file = "models/frequency/BelgianMTPL/ageph/ice_test_gbm.RData")

## ice
df_gbm_long <- df_gbm %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

set.seed(904)
sample_id <- sample(1:24500, size = 250)
ggplot(
    df_gbm_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_gbm <- colMeans(df_gbm)
df_pdp <- data.frame("ageph" = ageph, "pdp" = unname(pdp_gbm), "algo" = "GBM")
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp_gbm)) +
    geom_line()

### XGBoost
load("models/frequency/BelgianMTPL/xgb_pois.RData")

explain_xgb <- function(xl, var, mod, data) {
    data[, var] <- xl
    test_matrix <- model.matrix(ClaimNb ~ . - Exposure, data)
    xgbMatrix_freq_test <- xgb.DMatrix(test_matrix)
    setinfo(xgbMatrix_freq_test, "base_margin", log(data$Exposure))

    print(xl)

    predict(mod, xgbMatrix_freq_test)
}

df_xgb <- data.frame(sapply(ageph, explain_xgb,
    var = variable,
    mod.xgb_pois_final, test
))

colnames(df_xgb) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_xgb, file = "models/frequency/BelgianMTPL/ageph/ice_test_xgb.RData")

## ice
df_xgb_long <- df_xgb %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_xgb_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_xgb <- colMeans(df_xgb)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_xgb),
        "algo" = "XGBoost"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()

### LightGBM
mod.lgb_pois <- lgb.load("models/frequency/BelgianMTPL/lgb_pois.txt")

explain_lgb <- function(xl, var, mod, data) {
    data[, var] <- xl
    conversion <- lgb.convert_with_rules(
        data = data[, c(-1, -2)],
        rules = NULL
    )

    test_conv <- lgb.convert_with_rules(
        data = data[, c(-1, -2)],
        rules = conversion$rules
    )$data

    print(xl)

    predict(mod, test_conv %>% as.matrix()) *
        data$Exposure
}

df_lgb <- data.frame(sapply(ageph, explain_lgb,
    var = variable,
    mod.lgb_pois, test
))

colnames(df_lgb) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_lgb, file = "models/frequency/BelgianMTPL/ageph/ice_test_lgb.RData")

## ice
df_lgb_long <- df_lgb %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_lgb_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_lgb <- colMeans(df_lgb)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_lgb),
        "algo" = "LightGBM"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()

### CatBoost
load("models/frequency/BelgianMTPL/catb_pois.RData")

explain_catb <- function(xl, var, mod, data) {
    data[, var] <- xl

    test_pool <- catboost.load_pool(
        data = data[, -c(1, 2)],
        label = data[, 2],
        baseline = as.matrix(log(data[, 1]))
    )

    print(xl)

    catboost.predict(mod, test_pool, prediction_type = "Exponent")
}


df_catb <- data.frame(sapply(ageph, explain_catb,
    var = variable,
    mod.catboost_pois_final, test
))

colnames(df_catb) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_catb, file = "models/frequency/BelgianMTPL/ageph/ice_test_catb.RData")

## ice
df_catb_long <- df_catb %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_catb_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_catb <- colMeans(df_catb)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_catb),
        "algo" = "CatBoost"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()

### NGBoost

explain_ngboost <- function(xl, var, data) {
    test_x[, var] <- xl

    py$test_x_oh <- r_to_py(test_x[, -1])
    py$exposure <- r_to_py(test_x[, 1])
    py_run_string("from joblib import load
import numpy as np
import os
file = os.path.join('models', 'frequency', 'BelgianMTPL', 'ngb_pois.joblib')
print(file)
model = load(file)
y_ngb = model.predict(test_x_oh, init_score = np.log(exposure).reshape(-1, 1))")

    print(xl)

    py$y_ngb
}


df_ngboost <- data.frame(sapply(ageph, explain_ngboost, var = variable, test_x))

colnames(df_ngboost) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_ngboost, file = "models/frequency/BelgianMTPL/ageph/ice_test_ngboost.RData")

## ice
df_ngboost_long <- df_ngboost %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_ngboost_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_ngboost <- colMeans(df_ngboost)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_ngboost),
        "algo" = "NGBoost"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()


### XGBoostLSS

explain_xgblss <- function(xl, var, data) {
    test_x[, var] <- xl

    py$test_x_oh <- r_to_py(test_x[, -1])
    py$exposure <- r_to_py(test_x[, 1])

    py_run_string("import xgboost as xgb
file = os.path.join('models', 'frequency', 'BelgianMTPL', 'xgblss_pois.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.log(exposure).reshape(-1, 1))
y_xgblss = pred_xgblss")
    print(xl)

    py$y_xgblss
}


df_xgblss <- data.frame(sapply(ageph, explain_xgblss, var = variable, test_x))

colnames(df_xgblss) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_xgblss, file = "models/frequency/BelgianMTPL/ageph/ice_test_xgblss.RData")

## ice
df_xgblss_long <- df_xgblss %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_xgblss_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_xgblss <- colMeans(df_xgblss)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_xgblss),
        "algo" = "XGBoostLSS"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()

### XGBoostLSSd

explain_xgblssd <- function(xl, var, data) {
    test_x[, var] <- xl

    py$test_x_oh <- r_to_py(test_x[, -1])
    py$exposure <- r_to_py(test_x[, 1])

    py_run_string("import xgboost as xgb
file = os.path.join('models', 'frequency', 'BelgianMTPL', 'xgblssd_pois.joblib')
print(file)
dtest = xgb.DMatrix(test_x_oh)
model = load(file)
pred_xgblss = model.predict(dtest, pred_type = 'parameters',
    init_score = np.log(exposure).reshape(-1, 1))
y_xgblss = pred_xgblss")
    print(xl)

    py$y_xgblss
}


df_xgblssd <- data.frame(sapply(ageph, explain_xgblssd, var = variable, test_x))

colnames(df_xgblssd) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_xgblssd, file = "models/frequency/BelgianMTPL/ageph/ice_test_xgblssd.RData")

## ice
df_xgblssd_long <- df_xgblssd %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_xgblssd_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_xgblssd <- colMeans(df_xgblssd)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_xgblssd),
        "algo" = "XGBoostLSSd"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()


### cyc-GBM

explain_cycgbm <- function(xl, var, data) {
    test_x[, var] <- xl

    py$test_x_oh <- r_to_py(test_x[, -1])
    py$exposure <- r_to_py(test_x[, 1])

    py_run_string("import cyc_gbm
file = os.path.join('models', 'frequency', 'BelgianMTPL', 'cycgbm_pois.joblib')
print(file)
model = load(file)
parm_testcyc = model.predict(test_x_oh, init_score = np.log(exposure))
pred_pois_cycgbm = np.exp(parm_testcyc[0])")
    print(xl)

    py$pred_pois_cycgbm
}


df_cycgbm <- data.frame(sapply(ageph, explain_cycgbm, var = variable, test_x))

colnames(df_cycgbm) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_cycgbm, file = "models/frequency/BelgianMTPL/ageph/ice_test_cycgbm.RData")

## ice
df_cycgbm_long <- df_cycgbm %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_cycgbm_long %>% filter(id %in% sample_id),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_cycgbm <- colMeans(df_cycgbm)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_cycgbm),
        "algo" = "Cyc-GBM"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp, aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()


### EGBM

explain_egbm <- function(xl, var, data) {
    data[, var] <- xl
    py$test <- data[, c(-1, -2)]
    py$exposure <- data$Exposure
    py_run_string("
file = os.path.join('models', 'frequency', 'BelgianMTPL', 'egbm_pois.joblib')
print(file)
model = load(file)
y_egbm = modelbis.predict(test, init_score = np.log(exposure))")
    print(xl)

    py$y_egbm
}


df_egbm <- data.frame(sapply(ageph, explain_egbm, var = variable, test))

colnames(df_egbm) <- sapply(ageph, function(a) paste0("ageph", a))
save(df_egbm, file = "models/frequency/BelgianMTPL/ageph/ice_test_egbm.RData")

## ice
df_egbm_long <- df_egbm %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

ggplot(
    df_egbm_long %>% filter(id %in% sample_id, x > 19),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal()

## pdp
pdp_egbm <- colMeans(df_egbm)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_egbm),
        "algo" = "EGBM"
    )
)
rownames(df_pdp) <- NULL

ggplot(df_pdp %>% filter(ageph > 19), aes(x = ageph, y = pdp, col = algo)) +
    geom_line() +
    theme_minimal()

#### Final figure
load("models/frequency/BelgianMTPL/ageph/ice_test_gbm.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_xgb.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_lgb.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_catb.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_ngboost.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_xgblss.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_xgblssd.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_cycgbm.RData")
load("models/frequency/BelgianMTPL/ageph/ice_test_egbm.RData")
ageph <- seq(18, 95, by = 0.5)

pdp_gbm <- colMeans(df_gbm)
df_pdp <- data.frame("ageph" = ageph, "pdp" = unname(pdp_gbm), "algo" = "GBM")
rownames(df_pdp) <- NULL

pdp_xgb <- colMeans(df_xgb)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_xgb),
        "algo" = "XGBoost"
    )
)
rownames(df_pdp) <- NULL
pdp_lgb <- colMeans(df_lgb)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_lgb),
        "algo" = "LightGBM"
    )
)
rownames(df_pdp) <- NULL
pdp_catb <- colMeans(df_catb)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_catb),
        "algo" = "CatBoost"
    )
)
rownames(df_pdp) <- NULL
pdp_ngboost <- colMeans(df_ngboost)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_ngboost),
        "algo" = "NGBoost"
    )
)
rownames(df_pdp) <- NULL
pdp_xgblss <- colMeans(df_xgblss)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_xgblss),
        "algo" = "XGBoostLSS"
    )
)
rownames(df_pdp) <- NULL
pdp_xgblssd <- colMeans(df_xgblssd)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_xgblssd),
        "algo" = "XGBoostLSSd"
    )
)
rownames(df_pdp) <- NULL
pdp_cycgbm <- colMeans(df_cycgbm)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_cycgbm),
        "algo" = "cyc.GBM"
    )
)
rownames(df_pdp) <- NULL
pdp_egbm <- colMeans(df_egbm)
df_pdp <- rbind(
    df_pdp,
    data.frame(
        "ageph" = ageph, "pdp" = unname(pdp_egbm),
        "algo" = "EGBM"
    )
)
rownames(df_pdp) <- NULL

mods_pois <- c(
    "GLM", "GBM", "XGBoost", "LightGBM", "CatBoost", "NGBoost", "XGBoostLSS",
    "XGBoostLSSd", "cyc.GBM", "EGBM"
)

n_models <- length(mods_pois)

dark2_colors <- c(brewer.pal(8, "Dark2"), "blue", "red")
extended_colors <- rep(dark2_colors, length.out = n_models)


color_linetype_map <- data.frame(
    model = mods_pois,
    color = extended_colors,
    linetype = c(
        "solid", "dashed", "solid", "dashed", "dashed", "solid",
        "dashed", "dotted", "solid", "solid"
    )
)


(pdp_ageph <- ggplot(df_pdp %>% filter(ageph > 19), aes(
    x = ageph, y = pdp, col = algo,
    linetype = algo
)) +
    geom_line(alpha = 0.5, linewidth = 0.8) +
    theme_minimal() +
    scale_color_manual(values = setNames(
        color_linetype_map$color,
        color_linetype_map$model
    )) +
    scale_linetype_manual(values = setNames(
        color_linetype_map$linetype,
        color_linetype_map$model
    )) +
    labs(
        title = , col = "Model",
        x = "ageph", y = "Partial dependence", linetype = "Model"
    ) +
    theme(
        legend.position = "top", legend.text = element_text(size = 14),
        axis.title.x = element_text(size = 14),
        axis.title.y = element_text(size = 14)
    ))

ggsave("pdp_belgianmtpl_ageph_presentation-linetypes.pdf", pdp_ageph,
    height = 6, width = 8
)

## ice EGBM
set.seed(901)
sample_id <- sample(1:24500, size = 300)
df_egbm_long <- df_egbm %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

(ice_egbm <- ggplot(
    df_egbm_long %>% filter(id %in% sample_id, x > 19),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal() +
    labs(title = "EGBM", x = "", y = "Individual conditional expectation")
)

## ice CatBoost
df_catb_long <- df_catb %>%
    mutate(id = row_number()) %>%
    pivot_longer(cols = -id, names_to = "x", values_to = "y") %>%
    mutate(x = readr::parse_number(x))

(ice_catb <- ggplot(
    df_catb_long %>% filter(id %in% sample_id, x > 19),
    aes(x = x, y = y, group = id)
) +
    geom_line(alpha = 0.1) +
    theme_minimal() +
    labs(title = "CatBoost", x = "", y = ""))


global <- ggarrange(ice_egbm, ice_catb, ncol = 2)
(final <- annotate_figure(global,
    bottom = text_grob("ageph", size = 12)
))
ggsave("ice_egbm_catboost_belgian.pdf", final,
    height = 6, width = 8
)
