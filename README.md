# FromPointToProbGBDT_public
Joint work with Marie-Pier Côté, my research supervisor at Université Laval.

 This repo contains the code for the article "From point to probabilistic GBDT 
 for claim frequency and severity prediction" in R published in the European Actuarial Journal.
 
## Outline

preprocessing/ : steps for preprocessing the datasets before training.

severity_models.R : Code for tuning, predictions and results. 
                    Change the dataset name at the beginning of the code to switch dataset.

frequency_models.R : Code for tuning, predictions and results. 
                     Change the dataset name at the beginning of the code to switch dataset.
 
frequency_calibration.R : Rebalancing claim frequency predictions and output calibration curves per dataset. 
                          Models must be trained and stored in models/ and predictions must be 
                          stored in predictions/ beforehand.
                          
                          
severity_calibration.R : Rebalancing claim severity predictions and output calibration curves per dataset. 
                          Models must be trained and stored in models/ and predictions must be 
                          stored in predictions/ beforehand.
                          
                          
frequency_predictivedominance.R : Analysis inspired by Holvoet et al. (2025) of claim frequency predictive dominance.
                                  Models must be trained and stored in models/ and predictions must be 
                                  stored in predictions/ beforehand.


severity_predictivedominance.R : Analysis inspired by Holvoet et al. (2025) of claim severity predictive dominance.
                                  Models must be trained and stored in models/ and predictions must be 
                                  stored in predictions/ beforehand.

frequency_testing_autocalibration.R :  Applying the procedure in Section 4 of Denuit et al. (2024) to formally
                                       test for the autocalibration of the predictions.
                                       Models must be trained and stored in models/ and predictions must be 
                                        stored in predictions/ beforehand.
                                        
                                        
severity_testing_autocalibration.R :  Applying the procedure in Section 4 of Denuit et al. (2024) to formally
                                       test for the autocalibration of the predictions.
                                       Models must be trained and stored in models/ and predictions must be 
                                        stored in predictions/ beforehand.



gini_index.R : Comparison of the resulting tariff structures through the Gini index. 
             Models must be trained and stored in models/ and predictions must be 
                                  stored in predictions/ beforehand.
                                  
                                  
pdp_ice.R : Computation of the PDP and ICE to interpret the resulting models and compare the insights
            with EGBM.
            Models must be trained and stored in models/ and predictions must be 
                                  stored in predictions/ beforehand.
                                  
                                  
## Data

See the preporcessing/ for more details on the handling of each dataset. 

Auto_Insurance_Claims_Sample.csv: Emcien dataset

Claims_premium_freMTPL.csv, 
Claims_test_freMTPL.csv,
Claims_test_freMTPL_sev.csv,
Claims_train_freMTPL.csv,
Claims_train_freMTPL_sev.csv : freMTPL dataset

data_workcomp.csv: WorkComp dataset

mtpl_data.rdf :  BelgianMTPL dataset

freMPL and pg15training are directly available in CASDatasets with data(...).