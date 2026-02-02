# -*- coding: utf-8 -*-
"""
SCRIPT ROBUSTNESS CHECK NUMBER OF TOPICS 2/2
COMPARISON PREDICTIVE QUALITY OF VARIOUS TOPIC SOLUTIONS
"""

## /!\ THIS SCRIPT REQUIRES SCIKIT LEARN 


from SCR0_initialization import *

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import cross_val_score, KFold


## SPECIFIC PATHS

path_nbrt_output = os.path.join(path_output, 'LDA_Biterm', 'Robustnesscheck_differentK')

path_reg_output = os.path.join(path_output, 'Wage_analysis', 'Robustnesscheck_numberoftopics')

for folder in [path_reg_output]  :    
    if not os.path.exists(folder):
            os.makedirs(folder)  


with open(os.path.join(path_nbrt_output, 'lda_sample_checkK'), 'rb') as f:
     lda_sample= pickle.load(f) 
     

## MERGE WITH WAGE INFORMATION FROM MAIN POPULATION 2019 DATA

list_var = ['JobID', 'MinHourlySalary','MaxHourlySalary']

with open(os.path.join(path_df_pickle, 'population_main_2019'), 'rb') as f:
         df_pop_wage  = pickle.load(f).loc[:, list_var]
        

wage_sample = pd.merge(lda_sample, df_pop_wage, how='left', on='JobID')

# Delete ads with missing wage
wage_sample =  wage_sample.dropna(subset=['MinHourlySalary'])  


# Sets of topic solutions and occupations to consider
k_range = [5, 10, 20, 50, 100]
occ = ['jobad_major', 'jobad_submajor', 'jobad_minor', 'UKSOCCode']
nb_soc = [9, 25, 90, 370]
tuple_soc = list(zip(occ, nb_soc))


## TOPICS 

def OLS_topics_comparison_CV(df, k_range, n_kfold = 5, seed = 42):
    """
    Evaluate out-of-sample performance of OLS topic models using K-fold cross-validation

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame containing the topic variables and the target variable 
        `MinHourlySalary`. Topic columns must be named as 
        'T{k}_i' for i in 0, ..., k-1.

    k_range : iterable of int
        Iterable containing the different topic solutions (values of `k`)
        to be evaluated.

    n_kfold : int, optional (default = 5)
        Number of folds to use in K-fold cross-validation.

    seed : int, optional (default = 42)
        Random seed used for shuffling the data in cross-validation.

    Returns
    -------
    dict
        Dictionary with two elements:
        
        - **"mean_r2"** : dict  
          A dictionary mapping each k to the mean cross-validated R-squared.
        
        - **"r2_scores"** : dict  
          A dictionary mapping each k to the array of fold-level R-squared scores.


    """
    
    dic_scores_r2 = {}
    mean_scores_r2 = {}   
    
    for k in k_range:
        
        print("\n", "K=", k)
        
        
        ## DATA PREPATATION
              
        # Variable selection       
        topics = ['T' + str(k) + '_' + str(x) for x in range(k)]
        keep_var = topics + ['MinHourlySalary']
        
        sample = df[keep_var]
                
        y = np.log(sample['MinHourlySalary'])
        
        X = sample.drop(['MinHourlySalary', 'T' + str(k) + '_0'], axis =1)
        
        
        ## K-SPLIT FOR CROSS VALIDATION
        
        kf = KFold(n_splits=n_kfold, shuffle=True, random_state=42)
              
        
        ## MODEL
    
        model = LinearRegression()
        
        dic_scores_r2[k] = cross_val_score(model, X, y, cv=kf, scoring='r2')
        
        mean_scores_r2 = {k:v.mean() for k,v in dic_scores_r2.items()}
        
      
    return {
        "mean_r2": mean_scores_r2,
        "r2_scores": dic_scores_r2,
    }

topics_alone  = OLS_topics_comparison_CV(wage_sample, k_range)

r2_t = topics_alone['mean_r2']


##############
# FIGURE S19 #
##############

plt.plot(r2_t.keys(), r2_t.values(), linestyle='--', marker='o')
plt.xlabel('Number of LDA biterm topics')
plt.ylabel('Coefficient of determination R2')
plt.savefig(os.path.join(path_reg_output, "S19_Models_comparison_R2_topics.pdf"),
bbox_inches='tight')  
plt.show()

## OCCUPATIONS

def OLS_SOC_comparison_CV(df, tuple_soc, seed = 42, n_kfold = 5):
    
    dic_scores_r2 = {}
    mean_scores_r2 = {}
    
    ## DATA PREPATATION
    
    for soc, nb in tuple_soc:
        
        print("\n", "SOC =", soc)
       
        ## DATA PREPATATION
               
        keep_var = [soc, 'MinHourlySalary']
       
        # Variable selection        
        sample = df[keep_var]
       
    
        ## PREPROCESSING
       
        # One-Hot Encoding
        sample = pd.get_dummies(sample, columns=[soc], drop_first=True)
         
        y = np.log(sample['MinHourlySalary'])
        X = sample.drop(['MinHourlySalary'], axis =1)
        
        
        ## K-SPLIT FOR CROSS VALIDATION
        
        kf = KFold(n_splits=n_kfold, shuffle=True, random_state=seed)
        
        
        ## MODEL
        
        model = LinearRegression()
                                  
        dic_scores_r2[nb] = cross_val_score(model, X, y, cv=kf, scoring='r2')
        
        mean_scores_r2 = {nb:v.mean() for nb,v in dic_scores_r2.items()}
        
   
    return {
        "mean_r2": mean_scores_r2,
        "r2_scores": dic_scores_r2,
    }

occ_alone = OLS_SOC_comparison_CV(wage_sample, tuple_soc, n_kfold = 5, seed = 42)

r2_s = occ_alone['mean_r2']

## TOPICS + OCCUPATIONS

def OLS_topic_SOC_comparison_CV(df, k_range, tuple_soc, n_kfold = 5,
                                   seed = 42):   
    
    dic_scores_r2 = {}
    mean_scores_r2 = {}
        
    for k in k_range:
        
        dic_scores_r2[k] = {}
        mean_scores_r2[k] = {}
        
        for soc, nb in tuple_soc:
            
            print("\n", "K=", k, "SOC =", soc)
            
            ## DATA PREPATATION
            
            # Variable selection 
            topics = ['T' + str(k) + '_' + str(x) for x in range(k)]
            keep_var = topics[:-1] + [soc, 'MinHourlySalary']
                   
            sample = df[keep_var]
            
            
            ## PREPROCESSING
            
            # One-Hot Encoding
            sample = pd.get_dummies(sample, columns=[soc], drop_first=True)
            
            
            y = np.log(sample['MinHourlySalary'])
            X = sample.drop(['MinHourlySalary'], axis =1)
            
            
            ## K-SPLIT FOR CROSS VALIDATION
        
            kf = KFold(n_splits=n_kfold, shuffle=True, random_state=seed)
            
            
            ## MODEL
            
            model = LinearRegression()
            
            dic_scores_r2[k][nb] = cross_val_score(model, X, y, cv=kf, scoring='r2')
                        
            mean_scores_r2 = {k:{nb:v.mean() for nb,v in dic_scores_r2[k].items()} for k in dic_scores_r2.keys()}
            
            
            
    return {
        "mean_r2": mean_scores_r2,
        "r2_scores": dic_scores_r2,
    }

topics_occupation = OLS_topic_SOC_comparison_CV(wage_sample, k_range, tuple_soc)

r2_ts = topics_occupation['mean_r2']


r2_df = pd.DataFrame(r2_ts).T
r2_df.columns = ['SOC_9', 'SOC_25', 'SOC_90', 'SOC_370']
r2_df['TOPICS_ALONE'] = pd.Series(r2_t)

first_k = next(iter(r2_ts))
r2_st = {
    nb: {k: r2_ts[k][nb] for k in r2_ts}
    for nb in r2_ts[first_k]
}

r2_df_invert = pd.DataFrame(r2_st).T
r2_df_invert.columns = ['T_5', 'T_10', 'T_20', 'T_50', 'T_100']
r2_df_invert['OCCUPATIONS_ALONE'] = pd.Series(r2_s)

fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, gridspec_kw={'wspace': 0.1}, constrained_layout=True)

axes[0].set_ylabel('Coefficient of determination R2')
axes[0].plot(r2_df_invert.index, r2_df_invert['T_5'], linestyle='--', marker='o', label='with k=5')
axes[0].plot(r2_df_invert.index, r2_df_invert['T_10'], linestyle='--', marker='o', label='with k=10')
axes[0].plot(r2_df_invert.index, r2_df_invert['T_20'], linestyle='--', marker='o', label='with k=20')
axes[0].plot(r2_df_invert.index, r2_df_invert['T_50'], linestyle='--', marker='o', label='with k=50')
axes[0].plot(r2_df_invert.index, r2_df_invert['T_100'], linestyle='--', marker='o', label='with k=100')
axes[0].plot(r2_df_invert.index, r2_df_invert['OCCUPATIONS_ALONE'], linestyle='-', marker='o', label='occupations alone')
axes[0].legend()
axes[0].set_xlabel('Number of occupational categories')
axes[0].set_title('Topics added to occupations')

axes[1].plot(r2_df.index, r2_df['SOC_9'], linestyle='--', marker='o', label='with 1-digit')
axes[1].plot(r2_df.index, r2_df['SOC_25'], linestyle='--', marker='o', label='with 2-digit')
axes[1].plot(r2_df.index, r2_df['SOC_90'], linestyle='--', marker='o', label='with 3-digit')
axes[1].plot(r2_df.index, r2_df['SOC_370'], linestyle='--', marker='o', label='with 4-digit')
axes[1].plot(r2_df.index, r2_df['TOPICS_ALONE'], linestyle='-', marker='o', label='topics alone')
axes[1].legend()
axes[1].set_xlabel('Number of LDA biterm topics')
axes[1].set_title('Occupations added to topics')

plt.savefig(os.path.join(path_reg_output, "Models_comparison_R2_topicsoc.pdf"),
bbox_inches='tight')  
plt.show()


##############
# FIGURE S20 #
##############


plt.plot(r2_df_invert.index, r2_df_invert['T_5'], linestyle='--', marker='o', label='with k=5')
plt.plot(r2_df_invert.index, r2_df_invert['T_10'], linestyle='--', marker='o', label='with k=10')
plt.plot(r2_df_invert.index, r2_df_invert['T_20'], linestyle='--', marker='o', label='with k=20')
plt.plot(r2_df_invert.index, r2_df_invert['T_50'], linestyle='--', marker='o', label='with k=50')
plt.plot(r2_df_invert.index, r2_df_invert['T_100'], linestyle='--', marker='o', label='with k=100')
plt.plot(r2_df_invert.index, r2_df_invert['OCCUPATIONS_ALONE'], linestyle='-', marker='o', label='occupations alone')
plt.legend()
plt.ylabel('Coefficient of determination R2')
plt.yticks(np.arange(0.1, 0.5, 0.1))
plt.xlabel('Number of occupational categories')
#plt.title('Topics added to occupations')
plt.savefig(os.path.join(path_reg_output, "S20_Models_comparison_R2_topic_added_to_soc.pdf"),
bbox_inches='tight')  
plt.show()












