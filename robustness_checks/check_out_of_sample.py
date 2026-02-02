"""
SCRIPT CHECK OUT OF SAMPLE R2
Extract wage information from BGT main data
Wage regressions comparing predictive power of occupations and skill profiles out-of-sample
"""

from SCR0_initialization import *

## /!\ THIS SCRIPT REQUIRES SCIKIT LEARN 

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold


## SPECIFIC PATHS

path_output_wage       = os.path.join(path_output, "Wage_analysis", "Robustnesscheck_outofsample")
path_output_csv        = os.path.join(path_output_wage, "CSV_tables")
path_output_R2         = os.path.join(path_output_csv, "Rsquare")


list_outputfolders = [path_output_wage, path_output_csv, path_output_R2]

for path in list_outputfolders:
    if not os.path.exists(path):
            os.makedirs(path)
        

## DATA EXTRACTION 

with open(os.path.join(path_df_pickle, 'mmd_df_wage'), 'rb') as f:
    mmd_df_wage  = pickle.load(f)

k = 19
mmd_df_wage.rename(columns=lambda x: f'T{k}_{x}' if x in [str(i) for i in range(k)] else x, inplace=True)
topics = ['T' + str(k) + '_' + str(x) for x in range(k)]



## OLS REGRESSIONS WAGE - (adjusted) R^2 + LR tests 

def OLS_reg_outputs_outofsample(df, outcome, topics, output_label, n_kfold=5):
    """
    Generate all regression outputs for a given wage outcome

    Parameters
    ----------
    df : DataFrame 
        DataFrame containing outcome, topic loads, and SOC variables = mmd_df_wage.
    outcome : string 
        Outcome variable of the regression model, 'MinHourlySalary' or 'MaxHourlySalary'.
    topics : list of strings
            Column names for the topics
    output_label : string
        Prefix for the saved output R2 table
            (ends preferably with "_" for readability)
    n_kfolds :  int, optional
        The number of folds to use for K-fold cross-validation. 
        Must be an integer ≥ 2. Default is 5.
        
    Returns
    -------
    Csv tables (TABLE S16)

    """
    print('REGRESSION', outcome)
    
    # Dictionaries to store the results

    dic_R2_sep = {}
    dic_R2_combined = {}
    dic_R2_sep[outcome] = {}
    dic_R2_combined[outcome] = {}
    
    
    # Model
    ## k-split for cross-validation    
    kf = KFold(n_splits=n_kfold, shuffle=True, random_state=42)
    model = LinearRegression()
    
    # Outcome

    df['wage'] = np.log(df[outcome]) # Log Y
    
    df_nomiss = df.loc[~df['wage'].isna(),:] # Drop missing wage
    
    Y = df_nomiss['wage']
    
    for var in ['loads', 'SOC', 'Major_SOC', 'SubMajor_SOC', 'Minor_SOC']:
        print(var)
        
        if var == 'loads':
                        
            # X variables 
            
            X = df_nomiss.loc[:, topics[:-1]] # Drop one topic column  
            
            dic_R2_sep[outcome][var] = cross_val_score(model, X, Y, cv=kf, scoring='r2')
            
            
        else:
                       
            # X variables
            
            X = pd.get_dummies(df_nomiss[var], drop_first=True)  
            X.columns = X.columns.astype(str)
                        
            dic_R2_sep[outcome][var] = cross_val_score(model, X, Y, cv=kf, scoring='r2')

    
    for var in ['SOC', 'Major_SOC', 'SubMajor_SOC', 'Minor_SOC']:
            
            # X variables
        
            X1 = pd.get_dummies(df_nomiss[var], drop_first=True)  
            X2 = df_nomiss.loc[:,topics]
            X = pd.concat([X1,X2], axis=1)
            X.columns = X.columns.astype(str)
                     
            dic_R2_combined[outcome][var] = cross_val_score(model, X, Y, cv=kf, scoring='r2')
    
    # Average of the n_kfold R2 scores
    dic_r2_sep_mean = {k:v.mean() for k,v in dic_R2_sep[outcome].items()}
    dic_r2_comb_mean = {k:v.mean() for k,v in dic_R2_combined[outcome].items()}
    
    df_R2_sep = pd.DataFrame.from_dict(dic_r2_sep_mean, orient='index', columns=['sep'])
    df_R2_comb = pd.DataFrame.from_dict(dic_r2_comb_mean, orient='index', columns=['combined'])
    df_R2_sep.join(df_R2_comb).to_csv(os.path.join(path_output_R2, output_label + outcome + '_R2_table.csv'), sep=';')
    
    return dic_R2_sep, dic_R2_combined



#############
# TABLE S16 #
#############

dic_R2_sep, dic_R2_combined = OLS_reg_outputs_outofsample(mmd_df_wage, 'MinHourlySalary', topics, "S16_")

dic_r2_sep_std = {k:v.std() for k,v in dic_R2_sep[outcome].items()}
dic_r2_comb_std = {k:v.std() for k,v in dic_R2_combined[outcome].items()}