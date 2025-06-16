#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for freMTPL - frequency

library(fastDummies)
library(dplyr)
library(CASdatasets)
#
# data(freMTPL2freq)
# data(freMTPL2sev)
#
# freMTPL2freq$ClaimNb <- as.numeric(freMTPL2freq$ClaimNb)
#
# freMTPL2freq$Total.Claim.Amount[freMTPL2freq$ClaimNb == 0] <- 0
#
# total.amounts <- aggregate(ClaimAmount ~ IDpol, data = freMTPL2sev, FUN = sum)
# matches <- match(freMTPL2freq$IDpol, total.amounts$IDpol)
# freMTPL2freq$Total.Claim.Amount[match(total.amounts$IDpol,
#                                       freMTPL2freq$IDpol)] <- total.amounts$ClaimAmount
#
#
# dataset_final <- freMTPL2freq[, c("VehPower",
#                                   "VehAge",
#                                   "DrivAge",
#                                   "BonusMalus",
#                                   "VehBrand",
#                                   "VehGas",
#                                   "Area",
#                                   "Density",
#                                   "Region",
#                                   "Total.Claim.Amount", "Exposure")] # Keep total loss bc. we will look
#                                              # at pure premium data.

### Note from the authors :
## The freMTPL2freq dataset was changed in a new release of CASDatasets
## in September 2024. We provide a csv with the version that was used.

dataset_final <- read.csv("Claims_premium_freMTPL.csv")
seed <- 20231103
set.seed(seed)

# train-test: 85 %-15 %
nrow(dataset_final) * 0.15

test_id <- sample(1:nrow(dataset_final), size = 101702, replace = FALSE)
train <- dataset_final[-test_id, ]
test <- dataset_final[test_id, ]

# Remove line index
row.names(train) <- NULL
row.names(test) <- NULL

# Training data
train$VehBrand <- factor(train$VehBrand)
train$VehGas <- factor(train$VehGas)
train$Area <- factor(train$Area)
train$Region <- factor(train$Region)

# Test data
test$VehBrand <- factor(test$VehBrand)
test$VehGas <- factor(test$VehGas)
test$Area <- factor(test$Area)
test$Region <- factor(test$Region)

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(5:7, 9)

tmp <- full_data[, categorielles]
tmp1 <- dummy_cols(tmp, remove_first_dummy = TRUE)
tmp1 <- tmp1[, -(1:length(categorielles))]
d <- data.frame(full_data[, -categorielles], tmp1)
m <- as.matrix(d)
variablereponse <- 6
train_y <- m[id_train, variablereponse]
train_x <- m[id_train, -variablereponse]

test_y <- m[-id_train, variablereponse]
test_x <- m[-id_train, -variablereponse]

noms_variables <- colnames(train_x)
