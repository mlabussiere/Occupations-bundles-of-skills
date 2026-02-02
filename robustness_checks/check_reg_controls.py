"""
SCRIPT CHECK REGRESSIONS WITH CONTROL VARIABLES
Extract wage information from BGT main data
Descriptive statistics related to control variables
Wage regressions comparing predictive power of occupations and skill profiles
"""

from SCR0_initialization import *

## SPECIFIC PACKAGES

import statsmodels.api as sm

## SPECIFIC PATHS

path_output_wage       = os.path.join(path_output, "Wage_analysis", "Robustnesscheck_controls")
path_output_csv        = os.path.join(path_output_wage, "CSV_tables")
path_output_regtables  = os.path.join(path_output_csv, "Regressions")
path_output_R2         = os.path.join(path_output_csv, "Rsquare")
path_output_LRtest     = os.path.join(path_output_csv, "LRtest")

list_outputfolders = [path_output_wage, path_output_csv, path_output_regtables,
                      path_output_R2, path_output_LRtest]

for path in list_outputfolders:
    if not os.path.exists(path):
            os.makedirs(path)
        

## DATA EXTRACTION 

# Extract wage from main BGT file
if not os.path.exists(os.path.join(path_df_pickle, 'mmd_df_wage_controls')): 

    # Extract wage from the population main BGT data 
    list_var = ['JobID', 'MinHourlySalary','MaxHourlySalary', 
                'MinAnnualSalary', 'MaxAnnualSalary',
                'CanonJobType', 'CanonJobHours', 
                'CanonCounty', 'SICSection']

    with open(os.path.join(path_df_pickle, 'population_main_2019'), 'rb') as f:
            df_pop_wage  = pickle.load(f).loc[:, list_var]
 
    print("Population sample")    
    print(df_pop_wage['MinHourlySalary'].isna().value_counts(normalize=True))
    print(df_pop_wage['MaxHourlySalary'].isna().value_counts(normalize=True))
    print(df_pop_wage['MinAnnualSalary'].isna().value_counts(normalize=True))
    print(df_pop_wage['MaxAnnualSalary'].isna().value_counts(normalize=True))
    # 38.3% of missing values for both in the population
    # exact same numbers for min and max, hourly and annual
    
    with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'rb') as f:
         sample  = pickle.load(f).loc[:,['JobID']]
         
    wage_sample = pd.merge(sample, df_pop_wage, how='left', on='JobID')
    
    sample_uniqueJobID = wage_sample.drop_duplicates(subset='JobID', ignore_index=True)
    
    print("Stratified sample")    
    print(sample_uniqueJobID['MinHourlySalary'].isna().value_counts(normalize=True))
    print(sample_uniqueJobID['MaxHourlySalary'].isna().value_counts(normalize=True))
    print(sample_uniqueJobID['MinAnnualSalary'].isna().value_counts(normalize=True))
    print(sample_uniqueJobID['MaxAnnualSalary'].isna().value_counts(normalize=True))
    # 37.7% of missing values for both in the stratified sample
    
    
    # Merge with mmd_df, containing the topic loads and SOC information
    with open(os.path.join(path_df_pickle, 'mmd_df'), 'rb') as f:
       mmd_df = pickle.load(f)

    mmd_df_wage = mmd_df.join(sample_uniqueJobID,
               on=None, how='left', sort=False)

    with open(os.path.join(path_df_pickle, 'mmd_df_wage_controls'), 'wb') as f:
        pickle.dump(mmd_df_wage, f)
      
else:
    with open(os.path.join(path_df_pickle, 'mmd_df_wage_controls'), 'rb') as f:
        mmd_df_wage  = pickle.load(f)


k = 19
mmd_df_wage.rename(columns=lambda x: f'T{k}_{x}' if x in [str(i) for i in range(k)] else x, inplace=True)
topics = ['T' + str(k) + '_' + str(x) for x in range(k)]
controls = ['CanonJobType', 'CanonJobHours', 'CanonCounty', 'SICSection']


## SHORT DESCRIPTIVE STATISTICS 
#############
# TABLE S14 #
#############

general_attrib = {}
for var in controls:
    general_attrib[var] = {}
    general_attrib[var]['Number of unique categories'] = mmd_df_wage[var].nunique()
    general_attrib[var]['Percentage of missing values'] = round(mmd_df_wage[var].isnull().value_counts(normalize=True)[True]*100,1)
    


## OLS REGRESSIONS WAGE - (adjusted) R^2 + LR tests 

def OLS_reg_outputs_controls(df, outcome, topics, controls, output_labels):
    """
    Generate all regression outputs for a given wage outcome with control variables

    Parameters
    ----------
    df : DataFrame 
        DataFrame containing outcome, topic loads, and SOC variables = mmd_df_wage.
    outcome : string 
        Outcome variable of the regression model, 'MinHourlySalary' or 'MaxHourlySalary'.
    topics : list of strings
        Column names for the topics
    controls : list of strings
        Column names for the control variables
        NB. control variables are all categorical and treated with get_dummy().
    output_labels : list of strings, of length 5
        Prefix for the saved output tables, in the following order: 
            regression tables for combined models with topic loads and Major groups
            regression tables for combined models with topic loads and Sub-Major groups
            tables with R2 results (leave blank "")
            tables with adjusted R2 results
            tables with LR tests results
            (ends preferably with "_" for readability)
    Returns
    -------
    Csv tables (TABLE S15)

    """
    print('REGRESSION', outcome)
    
    # R2
    dic_R2_sep = {}
    dic_R2_combined = {}
    
    # Adjusted R2
    dic_adjR2_sep = {}
    dic_adjR2_combined = {}
    
    # LR tests
    dic_models = {}
    dic_lr_tests = {}
    
    dic_R2_sep[outcome] = {}
    dic_R2_combined[outcome] = {}
    dic_adjR2_sep[outcome] = {}
    dic_adjR2_combined[outcome] = {}
    dic_models[outcome] = {}
    dic_lr_tests[outcome] = {}

    df['wage'] = np.log(df[outcome])
    
    df_nomiss = df.loc[~df['wage'].isna(),:]
    
    Y = df_nomiss['wage']
    
    for var in ['loads', 'SOC', 'Major_SOC', 'SubMajor_SOC', 'Minor_SOC']:
        if var == 'loads':
            reg_label = output_labels[0] + output_labels[1]
            X = df_nomiss.loc[:, topics[:-1]+controls]
            X = pd.get_dummies(X, columns=controls, drop_first=True, dtype='float', dummy_na=True)
            X = X.apply(pd.to_numeric, errors='raise')
            X = sm.add_constant(X)     
            res = sm.OLS(Y, X).fit()
            
            resultFile = open(os.path.join(path_output_regtables, reg_label + outcome + '_' + var + ".csv"), 'w')
            resultFile.write(res.summary().as_csv())
            resultFile.close()
            
            dic_R2_sep[outcome][var] = round(res.rsquared,4)
            dic_adjR2_sep[outcome][var] = round(res.rsquared_adj,4)
            
            dic_models[outcome][var] = res
            
        else:
            # Prefix for saved outputs
            if var == 'Major_SOC':
                reg_label = output_labels[0]
            elif var == 'SubMajor_SOC':
                reg_label = output_labels[1]
            else:
                reg_label = ""
                
            X = pd.get_dummies(df_nomiss[[var]+controls], drop_first=True, dtype='float', dummy_na=True)  
            X = sm.add_constant(X)     
            res = sm.OLS(Y, X).fit()
            
            print(var, reg_label)
            resultFile = open(os.path.join(path_output_regtables, reg_label + outcome + '_' + var + ".csv"), 'w')
            resultFile.write(res.summary().as_csv())
            resultFile.close()
            
            dic_R2_sep[outcome][var] = round(res.rsquared,4)
            dic_adjR2_sep[outcome][var] = round(res.rsquared_adj,4)
            
            dic_models[outcome][var] = res
    
    
    for var in ['SOC', 'Major_SOC', 'SubMajor_SOC', 'Minor_SOC']:
            # Prefix for saved outputs
            if var == 'Major_SOC':
                reg_label = output_labels[0]
            elif var == 'SubMajor_SOC':
                reg_label = output_labels[1]
            else:
                reg_label = ""
        
            X1 = pd.get_dummies(df_nomiss[[var]+controls], drop_first=True, dtype='float', dummy_na=True)  
            X2 = df_nomiss.loc[:,topics[:-1]]
            X = sm.add_constant(pd.concat([X1,X2], axis=1))     
            res = sm.OLS(Y, X).fit()
            
            resultFile = open(os.path.join(path_output_regtables, reg_label + outcome + '_' + var + "combined.csv"), 'w')
            resultFile.write(res.summary().as_csv())
            resultFile.close()
            
            dic_R2_combined[outcome][var] = round(res.rsquared,4)
            dic_adjR2_combined[outcome][var] = round(res.rsquared_adj,4)
            
            dic_models[outcome][var + '_combined'] = res
            dic_lr_tests[outcome][var + '_combined'] = dic_models[outcome][var + '_combined'].compare_lr_test(dic_models[outcome][var])
            
            return dic_adjR2_sep,dic_adjR2_combined

    df_R2_sep = pd.DataFrame.from_dict(dic_R2_sep[outcome], orient='index', columns=['sep'])
    df_R2_comb = pd.DataFrame.from_dict(dic_R2_combined[outcome], orient='index', columns=['combined'])
    df_R2_sep.join(df_R2_comb).to_csv(os.path.join(path_output_R2, output_labels[2] + outcome + '_R2_table.csv'), sep=';')

    df_adjR2_sep = pd.DataFrame.from_dict(dic_adjR2_sep[outcome], orient='index', columns=['sep'])
    df_adjR2_comb = pd.DataFrame.from_dict(dic_adjR2_combined[outcome], orient='index', columns=['combined'])
    df_adjR2_sep.join(df_adjR2_comb).to_csv(os.path.join(path_output_R2, output_labels[3] + outcome + '_AdjR2_table.csv'), sep=';')

    lr_results = pd.DataFrame(dic_lr_tests[outcome]).transpose()
    lr_results.to_csv(os.path.join(path_output_LRtest, output_labels[4] + outcome + "_LR_tests.csv"), sep=";")



#############
# TABLE S15 #
#############

OLS_reg_outputs_controls(mmd_df_wage, 'MinHourlySalary', topics, controls, ["","", "", "S15_", ""])


############################
# MODEL WITH CONTROLS ONLY #
############################

outcome = 'MinHourlySalary'
df = mmd_df_wage.copy()
df['wage'] = np.log(df[outcome])
df_nomiss = df.loc[~df['wage'].isna(),:]
Y = df_nomiss['wage']
X = df_nomiss.loc[:, controls]
X = pd.get_dummies(X, columns=controls, drop_first=True, dtype='float', dummy_na=True)
X = X.apply(pd.to_numeric, errors='raise')
X = sm.add_constant(X)     
res = sm.OLS(Y, X).fit()

print("R2 Control variables alone", round(res.rsquared_adj,3))








