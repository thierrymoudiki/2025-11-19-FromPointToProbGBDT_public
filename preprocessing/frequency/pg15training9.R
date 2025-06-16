#### From point to probabilistic gradient boosting for claim
#### frequency and severity prediction.

## Preprocessing for pg15training9 - frequency

library(fastDummies)
library(dplyr)
library(CASdatasets)

data(pg15training)

data_pg <- pg15training

data_pg_2009 <- data_pg[data_pg$CalYear == 2009, ]

supprimer <- c("PolNum", "CalYear", "Numtpbi", "Indtppd", "Indtpbi")
dat_ppd <- data_pg_2009[, !(colnames(data_pg_2009) %in% supprimer)]
dat_ppd$Group1 <- factor(dat_ppd$Group1)
dat_ppd$Group2 <- factor(dat_ppd$Group2)
dat_ppd$Adind <- factor(dat_ppd$Adind)
dat_ppd$Exppdays <- dat_ppd$Exppdays / 365

names(dat_ppd)[15] <- "ClaimNb"
names(dat_ppd)[14] <- "Exposure"

dataset_final <- dat_ppd

seed <- 20231103
set.seed(seed)

# train-test: 85 %-15 %
nrow(dataset_final) * 0.15

test_id <- sample(1:nrow(dataset_final), size = 7500, replace = FALSE)
train <- dataset_final[-test_id, ]
test <- dataset_final[test_id, ]

# Remove line index
row.names(train) <- NULL
row.names(test) <- NULL

# Training data
train$Gender <- factor(train$Gender)
train$Type <- factor(train$Type)
train$Category <- factor(train$Category)
train$Occupation <- factor(train$Occupation)
train$Group1 <- factor(train$Group1)
train$Adind <- factor(train$Adind)
train$SubGroup2 <- factor(train$SubGroup2)
train$Group2 <- factor(train$Group2)

# Test data
test$Gender <- factor(test$Gender)
test$Type <- factor(test$Type)
test$Category <- factor(test$Category)
test$Occupation <- factor(test$Occupation)
test$Group1 <- factor(test$Group1)
test$Adind <- factor(test$Adind)
test$SubGroup2 <- factor(test$SubGroup2)
test$Group2 <- factor(test$Group2)

# transformation for implementations requiring one-hot encoding
full_data <- rbind(train, test)
id_train <- 1:nrow(train)

categorielles <- c(1, 2, 3, 4, 6, 10, 11, 12)


tmp <- full_data[, categorielles]
tmp1 <- dummy_cols(tmp, remove_first_dummy = TRUE)
tmp1 <- tmp1[, -(1:length(categorielles))]
d <- data.frame(full_data[, -categorielles], tmp1)
m <- as.matrix(d)
variablereponse <- 7
train_y <- m[id_train, variablereponse]
train_x <- m[id_train, -variablereponse]

test_y <- m[-id_train, variablereponse]
test_x <- m[-id_train, -variablereponse]

noms_variables <- colnames(train_x)