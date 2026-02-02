"""
SCRIPT 2
Descriptive statistics on 2019 stratified sample
"""

from SCR0_initialization import *


## DEFINITIONS

with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'rb') as f:
    sample  = pickle.load(f)
    
dic_major_SOC_labels = {}
dic_major_SOC_labels[1] = "Managers, directors and senior officials"
dic_major_SOC_labels[2] = "Professional occupations (occ.)"
dic_major_SOC_labels[3] = "Associate professionals and technical occ."
dic_major_SOC_labels[4] = "Administrative and secretarial occ."
dic_major_SOC_labels[5] = "Skilled trades occ."
dic_major_SOC_labels[6] = "Caring, leisure and other service occ."
dic_major_SOC_labels[7] = "Sales and customer service occ."
dic_major_SOC_labels[8] = "Process, plant and machine operatives"
dic_major_SOC_labels[9] = "Elementary occupations"
    

## DISTRIBUTION NUMBER OF SKILL REQUIREMENTS

sample.groupby('JobID').size().value_counts()

nbr_skills = sample.groupby('JobID').size()
print("Average number of skill requirements", round(nbr_skills.mean(),2))
print("Std number of skill requirements", round(nbr_skills.std(),2))
nbr_skills.describe()

plt.hist(nbr_skills, bins=60, alpha=0.8, color='steelblue', edgecolor='steelblue')
plt.xlabel("Number of skill requirements identified", labelpad=10)
plt.ylabel("Number of job postings", labelpad=10)
current_values = plt.gca().get_yticks()
plt.gca().set_yticklabels(['{:,.0f}'.format(x) for x in current_values])
plt.savefig(os.path.join(path_descriptives, "Hist_nbr_skill_requirements.pdf"), bbox_inches='tight')

thres = 20
per_thres = len(nbr_skills.loc[nbr_skills >= thres])/len(sample.drop_duplicates(subset='JobID'))*100
print("Percentage of job postings with ", thres, "or more skill requirements", round(per_thres,2))
plt.show()

#############
# FIGURE S3 #
#############
# Truncated at 20 skills
thres = 20
nbr_skills_trunc = nbr_skills.copy()
nbr_skills_trunc.loc[nbr_skills_trunc > thres] = thres
hist, bins, _ = plt.hist(nbr_skills_trunc, bins=thres, alpha=0.9, color='steelblue', edgecolor='black', align='mid')
plt.xlabel("Number of skill requirements (truncated at " + str(thres) + ")", labelpad=10)
# custom label for last value
xlabels = [str(l) for l in range(1,thres)]
xlabels.append("≥"+str(thres))
# centered ticks
bin_w = (max(bins) - min(bins)) / (len(bins) - 1)
plt.xticks(np.arange(min(bins)+bin_w/2, max(bins), bin_w), xlabels)
plt.xlim(bins[0], bins[-1])
plt.ylabel("Number of job postings", labelpad=7)
# y-values with thousand separator
y_values = plt.gca().get_yticks()
plt.gca().set_yticklabels(['{:,.0f}'.format(x) for x in y_values])
plt.savefig(os.path.join(path_descriptives, "FS3_Hist_nbr_skill_requirements_trunc" + str(thres) + ".pdf"), bbox_inches='tight')



## VARIATION NUMBER OF SKILL REQUIREMENTS BETWEEN OCCUPATIONS

sample['total_skills'] = sample.groupby('JobID')['JobID'].transform('count')

sample_unique_jobads = sample.drop_duplicates(subset='JobID')

# Plots mean and standard deviation (/!\ not reliable owing to non-normal distribution)
nbrsk_byocc_mean = sample_unique_jobads.groupby('jobad_major')['total_skills'].mean()
nbrsk_byocc_std = sample_unique_jobads.groupby('jobad_major')['total_skills'].std()

fig, ax = plt.subplots()
(_, caps, _) = ax.errorbar(nbrsk_byocc_mean, nbrsk_byocc_mean.index,
              xerr=nbrsk_byocc_std,
              capsize=4, color='steelblue', alpha=0.9, ecolor='steelblue', 
              marker='o', markerfacecolor='steelblue',
              linestyle='')
for cap in caps:
    cap.set_markeredgewidth(1)
plt.xlim((0, 15)) 
plt.yticks(nbrsk_byocc_mean.index, list(dic_major_SOC_labels.values()))
plt.xlabel('Average number of skill requirements')
plt.show()


#############
# FIGURE S4 #
#############
# Box plots
order_y = [str(i) for i in range(1,10)]
ax = sns.boxplot(x="total_skills", y="jobad_major", data=sample_unique_jobads,
                 boxprops = {'alpha':0.9},
                 showfliers=False, order=order_y, color='steelblue',
                 linewidth=0.8)
plt.xticks(range(0,20,2))
plt.xlabel('Number of skill requirements')
plt.ylabel('Major occupational group', labelpad=10)
plt.yticks(range(0,9), list(dic_major_SOC_labels.values()))
plt.savefig(os.path.join(path_descriptives, "FS4_Boxplots_nbr_skill_per_occ.pdf"), bbox_inches='tight')
plt.show()


## NUMBER OF JOB ADS PER SKILL

nbr_job_ads_psk = sample.groupby('Skill').size()

nbr_job_ads_psk.describe()



## NUMBER OF DISTINCT JOB TITLES in 2019 POPULATION DATA

list_var = ['JobID', 'CleanJobTitle','UKSOCCode', 'MinHourlySalary', 'MaxHourlySalary']

with open(os.path.join(path_df_pickle, 'population_main_2019'), 'rb') as f:
        df_main  = pickle.load(f).loc[:, list_var]


###########
# TABLE 1 # See also SCR 1
###########
print("Number of unique job titles", df_main['CleanJobTitle'].nunique())

# Missing values
df_main['UKSOCCode'].isna().value_counts(normalize=True)
df_main['MinHourlySalary'].isna().value_counts(normalize=True)
df_main['MaxHourlySalary'].isna().value_counts(normalize=True)



## MISCELLENAOUS

# JOB TITLES OF EXAMPLE JOP POSTINGS 
# For the skill profiles given as examples in Tables 5 and 6
# See SCR3_LDA_analysis.py
df_main.loc[(df_main['JobID'] ==764505734), 'CleanJobTitle']
df_main.loc[(df_main['JobID'] ==764987517), 'CleanJobTitle']
df_main.loc[(df_main['JobID'] ==764987517), 'UKSOCCode']

















































