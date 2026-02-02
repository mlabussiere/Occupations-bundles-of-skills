"""
SCRIPT 1
Stratified sampling of 2019 job ads in the SKILLS BGT datasets, based on NOMIS employment figures
"""

from SCR0_initialization import *

# SPECIFIC PATHS

# SET PATH TO NOMIS DATA
path_NOMISdata    =  os.path.join(absolute_path, 'other_data', 'Nomis_data')

path_output_nomis =  os.path.join(path_output, 'NOMIS_comparison')

if not os.path.exists(path_output_nomis):
        os.makedirs(path_output_nomis)
        

## DEFINITIONS

def stratify_data(df_data, n_sample, stratify_column_name, stratify_values, stratify_proportions, random_state=756):
    """Returns a stratified random sample according to the values and proportions passed in
    Args:
        df_data (DataFrame): source data
        n_sample: size of the stratified sample
        stratify_column_name (str): The name of the single column in the dataframe that holds the data values that will be used to stratify the data
        stratify_values (list of str): A list of all of the potential values for stratifying 
        stratify_proportions (list of float): A list of numbers representing the desired propotions for stratifying. 
                                              The list values must add up to 1 and must match the number of values in stratify_values
        random_state (int, optional): sets the random_state. Defaults to None.
    Returns:
        DataFrame: a new dataframe based on df_data that has the new proportions represnting the desired strategy for stratifying
        
        Adapted from https://towardsdatascience.com/stratified-random-sampling-using-python-and-pandas-1c84f0362ebc
    """
    df_stratified = pd.DataFrame(columns = df_data.columns) # Create an empty DataFrame with column names matching df_data

    pos = -1
    for i in range(len(stratify_values)): # iterate over the stratify values 
        pos += 1
        if pos == len(stratify_values) - 1:
            # if this is the final iteration make sure we calculate the 
            # number of values for the last set such that the return data 
            # has the same number of rows as the source data
            ratio_len = n_sample - len(df_stratified) 
        else:
            ratio_len = int(n_sample * stratify_proportions[i]) # Calculate the number of rows to match the desired proportion
        
    # for i in range(len(stratify_values)):
    #     ratio_len = int(n_sample * stratify_proportions[i])
            
        df_filtered = df_data[df_data[stratify_column_name] == stratify_values[i]] # Filter the source data based on the currently selected stratify value
        df_temp = df_filtered.sample(replace=False, n=ratio_len, random_state=random_state) # Sample the filtered data using the calculated ratio
        
        df_stratified = pd.concat([df_stratified, df_temp]) # Add the sampled / stratified datasets together to produce the final result
        
        print("Stratified sample: strata: ", i)
        
    return df_stratified # Return the stratified, re-sampled data   



## EXTRACTION 2019 NOMIS DATA


with open(os.path.join(path_NOMISdata, 'Nomis_employment_by_occupation2019_clean.csv')) as f:
        nomis_df = pd.read_csv(f, 
                              sep=";",
                              header=None,
                              names=['SOC_label', 'Count']) 

nomis_df['SOC_code'] = nomis_df['SOC_label'].apply(lambda x: re.findall(r'\b\d+\b',x)).str.get(0)
# str.get(0) to access the first str element of the list created by regexp

nomis_df['len_code'] = nomis_df['SOC_code'].apply(lambda x: len(x))

nomis_major_df    = nomis_df.loc[(nomis_df['len_code']==1), ['SOC_label','Count', 'SOC_code']]
nomis_submajor_df = nomis_df.loc[(nomis_df['len_code']==2), ['SOC_label','Count', 'SOC_code']]
nomis_minor_df    = nomis_df.loc[(nomis_df['len_code']==3), ['SOC_label','Count', 'SOC_code']]
# Note: there is a discrepancy: 
# Total number of employed is 200 lower when considering the sub-major groups 
#                             100 lower when considering the minor groups 

nomis_major_df['NOMIS_Percent']    = nomis_major_df['Count']/sum(nomis_major_df['Count'])*100
nomis_submajor_df['NOMIS_Percent'] = nomis_submajor_df['Count']/sum(nomis_submajor_df['Count'])*100
nomis_minor_df['NOMIS_Percent']    = nomis_minor_df['Count']/sum(nomis_minor_df['Count'])*100

nomis_major_df.set_index(['SOC_code'], inplace=True)
nomis_submajor_df.set_index(['SOC_code'], inplace=True)
nomis_minor_df.set_index(['SOC_code'], inplace=True)


## EXTRACTION 2019 BGT MAIN DATA


if not os.path.exists(os.path.join(path_df_pickle, 'population_main_2019')): 
    dic_ad_SOC = {}
    for prefix, folder in [("Main", "Main")] :
        temp_path = os.path.join(path_BGTdata, 'Coded', prefix, str(year))
        for month in ["01","02","03","04","05","06", "07", "08", "09", "10", "11", "12"] :
                zip_month = zf.ZipFile(os.path.join(temp_path, folder + "_" + str(year) + "-" + month + ".zip"), "r")
                zip_month.extract(folder + "_" + str(year) + "-" + month + ".txt", temp_path)
                with open(os.path.join(temp_path, folder + "_" + str(year) + "-" + month + ".txt"), 'rb') as f:
                    df = pd.read_csv(f, 
                                    sep="\t",
                                    header=0,
                                    na_values=["na",-999],
                                    encoding="cp1252")
                os.remove(os.path.join(temp_path, folder + "_" + str(year) + "-" + month + ".txt"))
                
                list_var = ['JobID', 'Language', 'Region', 'CanonCounty',
                            'CanonJobType', 'CanonJobHours', 'WorkFromHome',
                            'SICSection', 'CanonMinimumDegree', 'MinExperience',
                            'MinDegreeLevel', 'UKSOCCode', 'CleanJobTitle',
                            'MinHourlySalary', 'MaxHourlySalary', 'MinAnnualSalary',
                            'MaxAnnualSalary', 'JobDate']
                
                if month == '01':
                    dic_ad_SOC = df.loc[:, list_var].to_dict(orient='list')
    
                else :
                    for var in list_var:                    
                        dic_ad_SOC[var].extend(df[var].tolist())
                
                print("MAIN data Month", month, "done")
    
    df_ad_SOC = pd.DataFrame(dic_ad_SOC)
    
    with open(os.path.join(path_df_pickle, 'population_main_2019'), 'wb') as f:
        pickle.dump(df_ad_SOC, f)
      
else : 
    print("USE SERIALIZED POPULATION MAIN DATA 2019")
    with open(os.path.join(path_df_pickle, 'population_main_2019'), 'rb') as f:
        df_ad_SOC  = pickle.load(f)
        

# Preparation SOC code variables (major, sub-major, minor)

SOC_categories = ['jobad_major', 'jobad_submajor', 'jobad_minor']
nb_strings = [1,2,3]
tuple_categories_strings = list(zip(SOC_categories,nb_strings))

df_ad_SOC['UKSOCCode'] = df_ad_SOC['UKSOCCode'].astype(str)
for SOC_label, nb_str in tuple_categories_strings:
    df_ad_SOC[SOC_label] = df_ad_SOC['UKSOCCode'].str[:nb_str]
    df_ad_SOC[SOC_label] = df_ad_SOC[SOC_label].astype(float, errors='ignore')
    df_ad_SOC[SOC_label] = np.where(df_ad_SOC[SOC_label] == 'n', np.NaN, df_ad_SOC[SOC_label])
    df_ad_SOC[SOC_label] = np.where(df_ad_SOC[SOC_label] == 'na', np.NaN, df_ad_SOC[SOC_label])
    df_ad_SOC[SOC_label] = np.where(df_ad_SOC[SOC_label] == 'nan', np.NaN, df_ad_SOC[SOC_label])

# Remove the decimals for the minor groups:
df_ad_SOC['jobad_minor'] = df_ad_SOC['jobad_minor'].apply(lambda x: "{:.0f}".format(float(x)))


# Extract relevant SOC information for merging with the skill dataset 

jobID_SOC = df_ad_SOC[['JobID', 'jobad_major', 'jobad_submajor']]



## EXTRACTION 2019 BGT SKILL DATA


dic_data = {}
jobID_skills = []

for prefix, folder in [("Skill", "Skills")] :
    temp_path = os.path.join(path_BGTdata, 'Coded', prefix, str(year))
    for month in ["01","02","03","04","05","06", "07", "08", "09", "10", "11", "12"] :
            zip_month = zf.ZipFile(os.path.join(temp_path, folder + "_" + str(year) + "-" + month + ".zip"), "r")
            zip_month.extract(folder + "_" + str(year) + "-" + month + ".txt", temp_path)
            
            with open(os.path.join(temp_path, folder + "_" + str(year) + "-" + month + ".txt")) as f:
                df = pd.read_csv(f, 
                                sep="\t",
                                header=0,
                                na_values=["na",-999])
            os.remove(os.path.join(temp_path, folder + "_" + str(year) + "-" + month + ".txt"))
            
            # Monthly dataframes 
            year_month = str(year) + ' ' + month
            dic_data[year_month] = df[['JobID', 'JobDate','Skill','IsBaseline','IsSoftware']]
            
            # List of unique job ads
            for j in list(df['JobID'].unique()) :
                    jobID_skills.append(j)
            
            print("SKILL data Month", month, "done")
            
df_jobID_skills = pd.DataFrame(jobID_skills, columns=['JobID'])


# Checks

len(df_jobID_skills['JobID'].unique()) == len(df_jobID_skills)
# Job ads only appear once (no month dupplicates)

###########
# TABLE 1 # see also SCR2
###########
jobads_missing_skills = round((len(jobID_SOC) - len(df_jobID_skills))/len(jobID_SOC)*100, 2)
print('Job ads with missing skill requirements:', jobads_missing_skills, '%')


# Merge to get SOC code for the 2019 skill population 

df_merge = pd.merge(df_jobID_skills, jobID_SOC, how='left', on='JobID')

jobads_missing_soc = round(df_merge['jobad_major'].isnull().value_counts()[True]/len(df_merge)*100,2)
print('Job ads with missing occupational code:', jobads_missing_soc, '%')


## COMPARISON WITH NOMIS


skills_major = df_merge['jobad_major'].value_counts(normalize=True)*100
skills_submajor = df_merge['jobad_submajor'].value_counts(normalize=True)*100


#############
# FIGURE S1 #
#############

major_comp = nomis_major_df.join(skills_major)

X = major_comp.index
X_axis = np.arange(len(X))
plt.bar(X_axis -0.2, major_comp['NOMIS_Percent'], 0.5, alpha=0.7, label="Employed (ONS APS 2019)")
plt.bar(X_axis + 0.2, major_comp['proportion'], 0.5, alpha=0.4, label="Job postings (Lightcast 2019)", color='red')
plt.xticks(X_axis, X)
plt.xlabel("SOC 2010 Major groups")
plt.ylabel("Percentage (%)")
plt.legend(fontsize=12)
plt.savefig(os.path.join(path_output_nomis, 'FS1_Comparison_NOMIS_BGT_2019_major.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(path_output_nomis, 'FS1_Comparison_NOMIS_BGT_2019_major.png'), bbox_inches='tight')
plt.show()

#############
# FIGURE S2 #
#############

submajor_comp = nomis_submajor_df.join(skills_submajor)

plt.show()
X = submajor_comp.index
X_axis = np.arange(len(list(X)))
plt.bar(X_axis -0.15, submajor_comp['NOMIS_Percent'], 0.5, alpha=0.7, label="Employed (ONS APS 2019)")
plt.bar(X_axis + 0.15, submajor_comp['proportion'], 0.5, alpha=0.4, label="Job postings (Lightcast 2019)", color='red')
plt.xticks(X_axis, X)
plt.xlabel("SOC 2010 Sub-Major groups")
plt.ylabel("Percentage (%)")
plt.legend(fontsize=12)
plt.savefig(os.path.join(path_output_nomis, 'FS2_Comparison_NOMIS_BGT_2019_submajor.pdf'), bbox_inches='tight')
plt.savefig(os.path.join(path_output_nomis, 'FS2_Comparison_NOMIS_BGT_2019_submajor.png'), bbox_inches='tight')

    

## SELECTION STRATIFIED SAMPLES  


stratify_column_name = 'jobad_submajor'
stratify_values      = list(nomis_submajor_df.index)
stratify_proportions = nomis_submajor_df['NOMIS_Percent'].divide(100, axis=0).to_list()  

df = pd.concat([df for df in dic_data.values()], ignore_index=True)

print('POPULATION - Number of job ads:', df['JobID'].nunique())
print('POPULATION - Number of distinct skills:', df['Skill'].nunique())

df_ad_SOC_selection = df_ad_SOC.loc[:,['JobID','UKSOCCode', 'jobad_major', 'jobad_submajor', 'jobad_minor']]


## SAMPLE OF 100k

# Used for determining the number of topics in LDA

df_stratified = stratify_data(df_merge, 100000, stratify_column_name, stratify_values, stratify_proportions)

list_stratified_jobid = list(df_stratified['JobID'])
 
stratified_sample_100k = df.loc[df['JobID'].isin(list_stratified_jobid),:]

stratified_sample_withSOC_100k = pd.merge(stratified_sample_100k, df_ad_SOC_selection, how='left', on='JobID')

print('SAMPLE - Number of job ads:', stratified_sample_withSOC_100k['JobID'].nunique())
print('SAMPLE - Number of skill requirements:', len(stratified_sample_withSOC_100k))
print('SAMPLE - Number of distinct skills:', stratified_sample_withSOC_100k['Skill'].nunique())

with open(os.path.join(path_df_pickle, 'stratified_sample_2019_100k'), 'wb') as f:
    pickle.dump(stratified_sample_withSOC_100k, f)
    
    
## SAMPLE OF 600k

# Used for the analysis
   
df_stratified = stratify_data(df_merge, 600000, stratify_column_name, stratify_values, stratify_proportions)

list_stratified_jobid = list(df_stratified['JobID'])

stratified_sample_600k = df.loc[df['JobID'].isin(list_stratified_jobid),:]

stratified_sample_withSOC_600k = pd.merge(stratified_sample_600k, df_ad_SOC_selection, how='left', on='JobID')

print('SAMPLE - Number of job ads:', stratified_sample_withSOC_600k['JobID'].nunique())
print('SAMPLE - Number of skill requirements:', len(stratified_sample_withSOC_600k))
print('SAMPLE - Number of distinct skills:', stratified_sample_withSOC_600k['Skill'].nunique())

with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'wb') as f:
    pickle.dump(stratified_sample_withSOC_600k, f)
    
    

## CHECKS 


# Comparison skills excluded from the random sample

nbr_job_ads_psk_pop = df.groupby('Skill').size()
(nbr_job_ads_psk_pop==1).value_counts(normalize=True)

nbr_job_ads_psk_sample = stratified_sample_600k.groupby('Skill').size()
(nbr_job_ads_psk_sample==1).value_counts(normalize=True)


list_excluded = list(set(df['Skill'])-set(stratified_sample_600k['Skill']))

dic_excluded = {key:nbr_job_ads_psk_pop[value] for key, value in zip(list_excluded, list_excluded)}

pd.DataFrame(dic_excluded.values()).describe()
# 75% of the excluded skills appear in less than 8 job postings
# Maximum is 98 



