#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for swauto - frequency

library(fastDummies)
library(dplyr)
library(CASdatasets)

data(swmotorcycle)

data_moto <- swmotorcycle

supprimer <- c("ClaimAmount")
dat_moto_col <- data_moto[, !(colnames(data_moto) %in% supprimer)]

dat_moto_col$Gender <- factor(dat_moto_col$Gender)
dat_moto_col$Area <- factor(dat_moto_col$Area)
dat_moto_col$RiskClass <- factor(dat_moto_col$RiskClass)
dat_moto_col$BonusClass <- factor(dat_moto_col$BonusClass)

dat_moto_col_expononull <- dat_moto_col[dat_moto_col$Exposure > 0, ]

dat_moto_col_expononull_16plus <- dat_moto_col_expononull[dat_moto_col_expononull$OwnerAge >= 16, ]

dataset_final <- dat_moto_col_expononull_16plus

seed <- 20240515
set.seed(seed)

# train-test: 85 %-15 %
nrow(dataset_final) * 0.15

test_id <- sample(1:nrow(dataset_final), size = 9365, replace = FALSE)
train <- dataset_final[-test_id, ]
test <- dataset_final[test_id, ]

# Remove line index
row.names(train) <- NULL
row.names(test) <- NULL

# Training data
train$Gender <- factor(train$Gender)
train$Area <- factor(train$Area)
train$RiskClass <- factor(train$RiskClass)
train$BonusClass <- factor(train$BonusClass)

# Test data
test$Gender <- factor(test$Gender)
test$Area <- factor(test$Area)
test$RiskClass <- factor(test$RiskClass)
test$BonusClass <- factor(test$BonusClass)

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(2:4, 6)
variablereponse <- 4
exposure <- 3

tmp <- full_data[, categorielles]
tmp1 <- dummy_cols(tmp, remove_first_dummy = TRUE)
tmp1 <- tmp1[, -(1:length(categorielles))]
d <- data.frame(full_data[, -categorielles], tmp1)
m <- as.matrix(d)

train_y <- m[id_train, variablereponse]
train_x <- m[id_train, -variablereponse]

test_y <- m[-id_train, variablereponse]
test_x <- m[-id_train, -variablereponse]

noms_variables <- colnames(train_x)