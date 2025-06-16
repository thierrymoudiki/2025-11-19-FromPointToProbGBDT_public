#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for pg15training - severity

library(fastDummies)
library(dplyr)
library(CASdatasets)

data(pg15training)

pg15training_nozero <- pg15training %>% filter(Numtppd != 0, Indtppd > 0)

pg15training_nozero$Total.Claim.Amount <- pg15training_nozero$Indtppd / pg15training_nozero$Numtppd

dataset_final <- pg15training_nozero %>% select(!c(PolNum, Exppdays, Numtppd, Numtpbi, Indtppd, Indtpbi))

seed <- 20231103
set.seed(seed)

# train-test: 85 %-15 %

test_id <- sample(1:nrow(dataset_final), size = 1838, replace = FALSE)
train <- dataset_final[-test_id, ]
test <- dataset_final[test_id, ]

# Remove line index
row.names(train) <- NULL
row.names(test) <- NULL

# Training data
train$Gender <- as.factor(train$Gender)
train$Type <- as.factor(train$Type)
train$Category <- as.factor(train$Category)
train$Occupation <- as.factor(train$Occupation)
train$SubGroup2 <- as.factor(train$SubGroup2)
train$Group2 <- as.factor(train$Group2)
train$CalYear <- as.factor(train$CalYear)
train$Adind <- as.factor(train$Adind)

# Test data
test$Gender <- as.factor(test$Gender)
test$Type <- as.factor(test$Type)
test$Category <- as.factor(test$Category)
test$Occupation <- as.factor(test$Occupation)
test$SubGroup2 <- as.factor(test$SubGroup2)
test$Group2 <- as.factor(test$Group2)
test$CalYear <- as.factor(test$CalYear)
test$Adind <- as.factor(test$Adind)

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(2:5, 12, 13)
variablereponse <- 9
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