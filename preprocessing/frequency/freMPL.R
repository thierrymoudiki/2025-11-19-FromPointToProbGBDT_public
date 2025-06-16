#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for freMPL - frequency

library(fastDummies)
library(dplyr)
library(CASdatasets)

data("freMPL5")
data("freMPL6")
data("freMPL7")
data("freMPL8")
data("freMPL9")
data("freMPL10")

claims <- rbind(freMPL5, freMPL6, freMPL7, freMPL8, freMPL9)

claims_pos <- claims %>% dplyr::select(-RecordEnd, -RecordBeg)

dataset_final <- claims_pos[, c("Exposure",
                                "LicAge",
                                "Gender",
                                "MariStat",
                                "SocioCateg",
                                "VehUsage",
                                "DrivAge",
                                "HasKmLimit",
                                "BonusMalus",
                                "RiskArea",
                                "ClaimNbResp")]

names(dataset_final)[11] <- "ClaimNb"

seed <- 20241103
set.seed(seed)

# train-test: 85 %-15 %
nrow(dataset_final) * 0.15

test_id <- sample(1:nrow(dataset_final), size = 24780, replace = FALSE)
train <- dataset_final[-test_id, ]
test <- dataset_final[test_id, ]

# Remove line index
row.names(train) <- NULL
row.names(test) <- NULL

# Training data
train$Gender <- factor(train$Gender)
train$MariStat <- factor(train$MariStat)
train$SocioCateg <- factor(train$SocioCateg)
train$VehUsage <- factor(train$VehUsage)
train$HasKmLimit <- factor(train$HasKmLimit)
train$RiskArea <- factor(train$RiskArea)

# Test data
test$Gender <- factor(test$Gender)
test$MariStat <- factor(test$MariStat)
test$SocioCateg <- factor(test$SocioCateg)
test$VehUsage <- factor(test$VehUsage)
test$HasKmLimit <- factor(test$HasKmLimit)
test$RiskArea <- factor(test$RiskArea)

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(3, 4, 5, 6, 8, 10)


tmp <- full_data[, categorielles]
tmp1 <- dummy_cols(tmp, remove_first_dummy = TRUE)
tmp1 <- tmp1[, -(1:length(categorielles))]
d <- data.frame(full_data[, -categorielles], tmp1)
m <- as.matrix(d)
variablereponse <- 5
train_y <- m[id_train, variablereponse]
train_x <- m[id_train, -variablereponse]

test_y <- m[-id_train, variablereponse]
test_x <- m[-id_train, -variablereponse]

noms_variables <- colnames(train_x)