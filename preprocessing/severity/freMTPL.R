#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for freMTPL - severity

library(fastDummies)
library(dplyr)
library(CASdatasets)

# data(freMTPL2freq)
# data(freMTPL2sev)
# matches <- match(freMTPL2sev$IDpol, freMTPL2freq$IDpol)
# inseverity <- freMTPL2freq$IDpol %in% freMTPL2sev$IDpol
# joined_freMTPL2 <- cbind(freMTPL2freq[matches, ],
#                          freMTPL2sev[as.character(freMTPL2freq[matches, ]$IDpol) ==
#                                          as.character(freMTPL2sev$IDpol), ])
# freMTPL2 <- joined_freMTPL2[!is.na(joined_freMTPL2$IDpol), ]
#
# inseverity <- freMTPL2freq$IDpol %in% freMTPL2$IDpol
#
# freMTPL2 %>% subset(ClaimAmount != 1204 & ClaimAmount > 0) -> claimspos
#
# dataset_final <- claimspos[, c("IDpol",
#                                "VehPower",
#                                "VehAge",
#                                "DrivAge",
#                                "BonusMalus",
#                                "VehBrand",
#                                "VehGas",
#                                "Area",
#                                "Density",
#                                "Region",
#                                "ClaimAmount")]
#
# dataset_final <- dataset_final[dataset_final$ClaimAmount < 100000, ]
#
# seed <- 20231103
# set.seed(seed)
#
# # train-test: 85 %-15 %
#
# test_id <- sample(1:nrow(dataset_final), size = 4330, replace = FALSE)
# dat_train <- dataset_final[-test_id, ]
# dat_test <- dataset_final[test_id, ]

### Note from the authors :
## The freMTPL2freq dataset was changed in a new release of CASDatasets
## in September 2024. We provide a csv with the version that was used.

# Remove line index
# row.names(dat_train) <- NULL
# row.names(dat_test) <- NULL

# Training data
train <- read.csv("Claims_train_freMTPL_sev.csv")[, -1] # remove IDpol
colnames(train)[10] <- "Total.Claim.Amount"
train$VehBrand <- as.factor(train$VehBrand)
train$VehGas <- as.factor(train$VehGas)
train$Area <- as.factor(train$Area)
train$Region <- as.factor(train$Region)

# Test data
test <- read.csv("Claims_test_freMTPL_sev.csv")[, -1] # remove IDpol
colnames(test)[10] <- "Total.Claim.Amount"
test$VehBrand <- as.factor(test$VehBrand)
test$VehGas <- as.factor(test$VehGas)
test$Area <- as.factor(test$Area)
test$Region <- as.factor(test$Region)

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
