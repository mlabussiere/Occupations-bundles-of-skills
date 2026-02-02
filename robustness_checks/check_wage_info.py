"""
CHECK_WAGE_INFO.py
RObustness check selection bias in missing information on wage
"""

from SCR0_initialization import *

## IMPORT RELEVANT DATAFRAMES

# Sample data with wage
with open(os.path.join(path_df_pickle, 'mmd_df_wage'), 'rb') as f:
    mmd_df_wage  = pickle.load(f)


# Population data with additional characteristics
list_var = ['JobID', 'Language', 'Region', 'InternshipFlag',
            'CanonJobType', 'CanonJobHours', 'WorkFromHome',
            'SICSection', 'CanonMinimumDegree', 'MinExperience',
            'MinDegreeLevel']

with open(os.path.join(path_df_pickle, 'population_main_2019'), 'rb') as f:
        df_pop  = pickle.load(f).loc[:, list_var]

# Merging

df_compare = pd.merge(mmd_df_wage, df_pop, how='left', on='JobID')



## COMPARISON FULL SAMPLE vs. WAGE SAMPLE

# Definitions

# Set restricted_sample = 1 when wage is recorded
df_compare['restricted_sample'] = np.where(df_compare['MinHourlySalary'].notna(), 1, 0)

cat_var = ['Major_SOC','InternshipFlag', 'Language',
           'Region', 'SICSection', 'CanonJobType', 'CanonJobHours',
           'WorkFromHome']

num_var = [str(k) for k in range(19)]
num_var.extend(['MinExperience', 'MinDegreeLevel'])


# Numerical variables

############
# TABLE S1 #
############

df_mean = df_compare.groupby('restricted_sample')[num_var].mean().transpose()
df_sd = df_compare.groupby('restricted_sample')[num_var].std().transpose()

df_num = pd.DataFrame()
df_num['mean 0'] = df_mean[0]
df_num['std 0'] = df_sd[0]
df_num['mean 1'] = df_mean[1]
df_num['std 1'] = df_sd[1]

round(df_num,2).to_csv(os.path.join(path_descriptives, 'S1_wage_selectivity_numerical_var.csv'))


# Categorical variables

############
# TABLE S2 #
############

dic_cat = {}
for var in cat_var:
    res_var = df_compare.groupby('restricted_sample')[var].value_counts(dropna=False, normalize=True).unstack(fill_value=0).transpose()
    dic_cat[var] = res_var

df_cat = pd.concat([dic_cat[df] for df in cat_var], ignore_index=False)

round(df_cat*100,2).to_csv(os.path.join(path_descriptives, 'S2_wage_selectivity_categorical_var.csv'))


## NUMBER OF JOB POSTINGS with (min wage = max wage)

mineqmax = (df_compare.loc[(df_compare['restricted_sample'] == 1),'MaxHourlySalary'] == 
            df_compare.loc[(df_compare['restricted_sample'] == 1),'MinHourlySalary'])

print("Percentage of job postings with min wage = max wage:", round(mineqmax.value_counts(normalize=True)[True]*100,2))

