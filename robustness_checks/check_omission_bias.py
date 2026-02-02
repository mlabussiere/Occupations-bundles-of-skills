# -*- coding: utf-8 -*-
"""
CHECK_OMISSION_BIAS.py
Robustness check: assess omission bias in job postings for regulated professions
NB Use the population data instead of the sample data to ensure enough job ads per regulated profession
"""

from SCR0_initialization import *

## IMPORT RELEVANT DATASETS

# Sample of 2019 job postings with skill requirements
with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'rb') as f:
    sample  = pickle.load(f)


# Population data with job titles from main BGT folder
list_var = ['JobID', 'CleanJobTitle','UKSOCCode']

with open(os.path.join(path_df_pickle, 'population_main_2019'), 'rb') as f:
        pop_jobtitles  = pickle.load(f).loc[:, list_var]

# Population data with skill information from skill BGT folder
dic_data = {}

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
                       
            print(year, month)
            
pop_skills = pd.concat([df for df in dic_data.values()], ignore_index=True)


## MERGING

# Merging sample and population job titles
df_sample_merge = sample.merge(pop_jobtitles[['JobID','CleanJobTitle']], on='JobID')
df_sample_merge['UKSOCCode'] = df_sample_merge['UKSOCCode'].apply(lambda x: int(str(x)[:4]))
    
# Merging population job titles and population skills  
df_pop_merge = pop_skills.merge(pop_jobtitles[['JobID','CleanJobTitle']], on='JobID')


## PREVALENCE OF THE CHOSEN REGULATED PROFESSIONS 

# Identification of clean job titles in the sample
jobtitles_architect = df_sample_merge.loc[df_sample_merge['UKSOCCode']==2431,'CleanJobTitle']
jobtitles_dentist = df_sample_merge.loc[df_sample_merge['UKSOCCode']==2215,'CleanJobTitle']
jobtitles_nurserynurse = df_sample_merge.loc[df_sample_merge['UKSOCCode']==6121,'CleanJobTitle']

reg_professions = ['Architect', 'Dentist', 'Nursery Nurse', 'Lawyer', 'Pharmacist', 'Veterinary Surgeon', 'Dental Nurse', 'Radiographer']

#############
# TABLE S10 #
#############

# Counts
dic_nbr_jobads = {}
for jobtitle in reg_professions:
    dic_nbr_jobads[jobtitle] = df_pop_merge.loc[df_pop_merge['CleanJobTitle']==jobtitle,'JobID'].nunique()

# Percentages
dic_nbr_jobads_per = {}
for jobtitle in reg_professions:
    dic_nbr_jobads_per[jobtitle] = df_pop_merge.loc[df_pop_merge['CleanJobTitle']==jobtitle,'JobID'].nunique()/df_pop_merge['JobID'].nunique()*100


## EXTRACTION TOP SKILL REQUIREMENTS FOR SELECTED JOB TITLES

###########################
# TABLE S12 and TABLE S13 #
###########################

# Top 20 skills per regulated profession
dic_top20_skills = {}
for jobtitle in reg_professions:
    dic_top20_skills[jobtitle] = df_pop_merge.loc[df_pop_merge['CleanJobTitle']==jobtitle, 'Skill'].value_counts()[:20]/dic_nbr_jobads[jobtitle]*100



## SHARE OF BASELINE/ICT SKILLS

# Number/Share of skills, soft skills, ict skills (mean, median, std)
nbr_skills = df_pop_merge.groupby('JobID').size().reset_index(name='Nbr_skills')

df_pop_merge = df_pop_merge.merge(nbr_skills, on="JobID")


# Baseline skills
nbr_soft = df_pop_merge.groupby('JobID')['IsBaseline'].sum().reset_index(name='Nbr_soft')

df_pop_merge = df_pop_merge.merge(nbr_soft, on="JobID")

df_pop_merge['Share_soft'] = df_pop_merge['Nbr_soft']/df_pop_merge['Nbr_skills']

# ICT skills
nbr_ict = df_pop_merge.groupby('JobID')['IsSoftware'].sum().reset_index(name='Nbr_ict')

df_pop_merge = df_pop_merge.merge(nbr_ict, on="JobID")

df_pop_merge['Share_ict'] = df_pop_merge['Nbr_ict']/df_pop_merge['Nbr_skills']

# Dataset without job posting dupplicates
df_merge_joblevel = df_pop_merge.drop_duplicates(subset='JobID')

#############
# TABLE S11 # (key: 'Share_soft')
#############

dic_skills_stats = {}
for var in ['Nbr_skills', 'Nbr_soft', 'Nbr_ict', 'Share_soft', 'Share_ict']:
    dic_skills_stats[var] = {}
    dic_skills_stats[var]['mean'] = {}
    dic_skills_stats[var]['median'] = {}
    dic_skills_stats[var]['std']  = {}
    dic_skills_stats[var]['mean']['ALL']    = f"{df_merge_joblevel[var].mean()!s}"
    dic_skills_stats[var]['std']['ALL']     = f"{df_merge_joblevel[var].std()!s}"
    dic_skills_stats[var]['median']['ALL']  = f"{df_merge_joblevel[var].median()!s}"
    
    for jobtitle in reg_professions:
        dic_skills_stats[var]['mean'][jobtitle] = f"{df_merge_joblevel.loc[df_merge_joblevel['CleanJobTitle']==jobtitle, var].mean()!s}"
        dic_skills_stats[var]['median'][jobtitle]  = f"{df_merge_joblevel.loc[df_merge_joblevel['CleanJobTitle']==jobtitle, var].median()!s}"
        dic_skills_stats[var]['std'][jobtitle]  = f"{df_merge_joblevel.loc[df_merge_joblevel['CleanJobTitle']==jobtitle, var].std()!s}"








