#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for emcien - severity

library(fastDummies)
library(dplyr)

data_auto <- read.csv("Auto_Insurance_Claims_Sample.csv")

dat_auto_col <- data_auto[,  c(-1, -2, -3, -5,  -6, -9, -15, -20)]

dat_auto_col$State <- as.factor(dat_auto_col$State)
dat_auto_col$Coverage <- as.factor(dat_auto_col$Coverage)
dat_auto_col$Education <- as.factor(dat_auto_col$Education)
dat_auto_col$EmploymentStatus <- as.factor(dat_auto_col$EmploymentStatus)
dat_auto_col$Gender <- as.factor(dat_auto_col$Gender)
dat_auto_col$Location.Code <- as.factor(dat_auto_col$Location.Code)
dat_auto_col$Marital.Status <- as.factor(dat_auto_col$Marital.Status)
dat_auto_col$Policy <- as.factor(dat_auto_col$Policy)
dat_auto_col$Claim.Reason <- as.factor(dat_auto_col$Claim.Reason)
dat_auto_col$Sales.Channel <- as.factor(dat_auto_col$Sales.Channel)
dat_auto_col$Vehicle.Class <- as.factor(dat_auto_col$Vehicle.Class)
dat_auto_col$Vehicle.Size <- as.factor(dat_auto_col$Vehicle.Size)

dataset_final <- dat_auto_col

seed <- 20231103
set.seed(seed)

# train-test: 85 %-15 %

test_id <- sample(1:nrow(dataset_final), size = 1500, replace = FALSE)
train <- dataset_final[-test_id, ]
test <- dataset_final[test_id, ]

# Remove line index
row.names(train) <- NULL
row.names(test) <- NULL

# Training data
train$State <- as.factor(train$State)
train$Coverage <- as.factor(train$Coverage)
train$Education <- as.factor(train$Education)
train$EmploymentStatus <- as.factor(train$EmploymentStatus)
train$Gender <- as.factor(train$Gender)
train$Location.Code <- as.factor(train$Location.Code)
train$Marital.Status <- as.factor(train$Marital.Status)
train$Policy <- as.factor(train$Policy)
train$Claim.Reason <- as.factor(train$Claim.Reason)
train$Sales.Channel <- as.factor(train$Sales.Channel)
train$Vehicle.Class <- as.factor(train$Vehicle.Class)
train$Vehicle.Size <- as.factor(train$Vehicle.Size)

# Test data
test$State <- as.factor(test$State)
test$Coverage <- as.factor(test$Coverage)
test$Education <- as.factor(test$Education)
test$EmploymentStatus <- as.factor(test$EmploymentStatus)
test$Gender <- as.factor(test$Gender)
test$Location.Code <- as.factor(test$Location.Code)
test$Marital.Status <- as.factor(test$Marital.Status)
test$Policy <- as.factor(test$Policy)
test$Claim.Reason <- as.factor(test$Claim.Reason)
test$Sales.Channel <- as.factor(test$Sales.Channel)
test$Vehicle.Class <- as.factor(test$Vehicle.Class)
test$Vehicle.Size <- as.factor(test$Vehicle.Size)

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(1:5, 7:8, 13:15, 17:18)
variablereponse <- 6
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