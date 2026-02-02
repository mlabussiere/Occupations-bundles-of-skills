"""
SCRIPT 3
LDA Biterm on the 2019 stratified sample
"""

from SCR0_initialization import *


## SPECIFIC PACKAGES

from functions.FCT_LDA_BITERM import choice_k, topics_analysis, topics_descriptive_stat

import pyLDAvis
import statistics # output coherence metric
from wakepy import keep


## SPECIFIC PATHS

path_choice_k = os.path.join(path_LDA_output, 'Choice_of_k')

if not os.path.exists(path_choice_k):
        os.makedirs(path_choice_k)


## LOAD DATA (100k sample for choosing k)

with open(os.path.join(path_df_pickle, 'stratified_sample_2019_100k'), 'rb') as f:
    sample_100k  = pickle.load(f)


## CHOICE OF K

k_start = 2
k_end = 50

if not (os.path.exists(os.path.join(path_choice_k, 'perplexity'))) or not (os.path.exists(os.path.join(path_choice_k, 'coherence'))) : 
    print("/!\ WARNING: long running time (approx. 12 hours)")
    with keep.running():
        perplexity, coherence = choice_k(sample_100k, path_choice_k, k_start, k_end, hp_alpha= None, hp_beta= None)
    
    with open(os.path.join(path_choice_k, 'perplexity'), 'wb') as f:
        pickle.dump(perplexity, f)
    with open(os.path.join(path_choice_k, 'coherence'), 'wb') as f:
        pickle.dump(coherence, f)

else:
    print("Perplexity and coherence for choice of k already saved")
    with open(os.path.join(path_choice_k, 'perplexity'), 'rb') as f:
        perplexity  = pickle.load(f)
    with open(os.path.join(path_choice_k, 'coherence'), 'rb') as f:
        coherence  = pickle.load(f)
    

#############
# FIGURE S8 #
#############
    
# Plot Umass
# Calculate average coherence for each cluster solution
av_coherence = []
for i in range(len(coherence)) :
    av_coherence.append((coherence[i][0],statistics.fmean(coherence[i][-1])))
   
x_val = [x[0] for x in av_coherence]
y_val_umass = [x[1] for x in av_coherence]
fig, ax = plt.subplots(figsize=(12, 6))
plt.plot(x_val,y_val_umass)
plt.scatter(x_val,y_val_umass)
plt.title('Number of topics vs. UMass coherence')
plt.xlabel('Number of Topics')
plt.ylabel('UMass Coherence')
plt.xticks(np.arange(k_start, k_end+1, step=1))  
plt.savefig(os.path.join(path_choice_k, "S8_Umass_coherence.pdf"),
bbox_inches='tight')  
plt.show()


#############
# FIGURE S7 #
#############

# Plot perplexity
x_val = [x[0] for x in perplexity]
y_val_perpx = [x[1] for x in perplexity]
fig, ax = plt.subplots(figsize=(12, 6))
plt.plot(x_val,y_val_perpx)
plt.scatter(x_val,y_val_perpx)
plt.title('Number of topics vs. Perplexity')
plt.ylabel('Perplexity')
plt.xticks(np.arange(k_start, k_end+1, step=1)) 
plt.savefig(os.path.join(path_choice_k, "S7_Perplexity.pdf"),
bbox_inches='tight')  
plt.show()



### ANALYSIS K TOPIC SOLUTION - 600k sample


k = 19
label_k = "LDA_sol_" + str(k) + "_600k"
path_k_sol = os.path.join(path_LDA_output, label_k)

if not os.path.exists(path_k_sol):
        os.makedirs(path_k_sol)


with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'rb') as f:
    sample_600k  = pickle.load(f)


if not os.path.exists(os.path.join(path_k_sol, 'pickle_dic_' + label_k)) :
    print("/!\ WARNING: long running time")
    with keep.running():
        dic_topics = topics_analysis(sample_600k, path_k_sol, label_k, k, hp_alpha = None, hp_beta = None)

else :
    print("Dictionary with LDA outputs for chosen k already saved")
    with open(os.path.join(path_k_sol, 'pickle_dic_' + label_k), 'rb') as f:
        dic_topics  = pickle.load(f)
   

### PREPARATION DATAFRAME FOR MMD

docs_topics = pd.DataFrame(dic_topics['docs_topics'])

sample_uniqueJobID = sample_600k.drop_duplicates(subset='JobID', ignore_index=True)

mmd_df = docs_topics.join(sample_uniqueJobID.loc[:,'UKSOCCode':'jobad_minor'],
            on=None, how='left', sort=False)

mmd_df.columns = mmd_df.columns.astype(str)

mmd_df.rename({'UKSOCCode'     : 'SOC',
               'jobad_major'   : 'Major_SOC', 
               'jobad_submajor': 'SubMajor_SOC',
               'jobad_minor'   : 'Minor_SOC'}, 
              axis='columns', inplace=True)

mmd_df['SOC'] = mmd_df['SOC'].apply(lambda x:"{:.0f}".format(float(x)))

with open(os.path.join(path_df_pickle, 'mmd_df'), 'wb') as f:
    pickle.dump(mmd_df, f)
           

### DESCRIPTIVE STATISTICS


path_k_sol_desc = os.path.join(path_k_sol, 'Descriptives')

if not os.path.exists(path_k_sol_desc):
        os.makedirs(path_k_sol_desc)
        
path_ChatGPT_tables = os.path.join(path_k_sol_desc, 'ChatGPT_tables')

if not os.path.exists(path_ChatGPT_tables):
        os.makedirs(path_ChatGPT_tables)


# Topic-terms table for ChatGPT

topic_terms = pd.DataFrame(dic_topics['topics_terms'].transpose(), columns=["t"+str(x) for x in range(19)])

topic_terms['Skill'] = topic_terms.index
topic_terms['Skill'] = topic_terms['Skill'].apply(lambda x: dic_topics['vocabulary'][x])

for k in range(19) : 
    topic_terms.iloc[:,[k,19]].sort_values(by='t'+str(k), ascending=False).to_csv(
        os.path.join(path_ChatGPT_tables, 'ChaptGPT_t' + str(k) + '.csv'), sep=';')


# Dictionary with ChatGPT labels based on the top-100 highest words probabilities
chatGPT_topics_labels = {}
chatGPT_topics_labels[0] = "Financial operations"
chatGPT_topics_labels[1] = "Facility Maintenance"
chatGPT_topics_labels[2] = "Office administration and management"
chatGPT_topics_labels[3] = "Business strategy"
chatGPT_topics_labels[4] = "Engineering and Technical Expertise"
chatGPT_topics_labels[5] = "Communication and Interpersonal Abilities"
chatGPT_topics_labels[6] = "Healthcare and Patient Care"
chatGPT_topics_labels[7] = "Graphic Design and Creative Media"
chatGPT_topics_labels[8] = "Project Management"
chatGPT_topics_labels[9] = "Digital Marketing and Content Strategy"
chatGPT_topics_labels[10] = "Customer Service and Retail Operations"
chatGPT_topics_labels[11] = "Logistics and Supply Chain Management"
chatGPT_topics_labels[12] = "Caregiving and Support Services"
chatGPT_topics_labels[13] = "Scientific Research and Laboratory Work"
chatGPT_topics_labels[14] = "Sales and Business Development"
chatGPT_topics_labels[15] = "Technical Support and Troubleshooting"
chatGPT_topics_labels[16] = "Data Management and Analysis"
chatGPT_topics_labels[17] = "Web Development and Software Engineering"
chatGPT_topics_labels[18] = "Manufacturing and Engineering"


########################################################################
# FIGURE 3, FIGURE S13, FIGURE S14, FIGURE S15, FIGURE S16, FIGURE S17 #
########################################################################

topics_descriptive_stat(dic_topics, path_k_sol_desc, chatGPT_topics_labels, 5, 4)


# Export the N most relevant words from pyLDAvis

vis = pyLDAvis.prepare(dic_topics['topics_terms'], dic_topics['docs_topics'], dic_topics['docs_lens'], dic_topics['vocabulary'], dic_topics['term_freq'], R=10)

def tables_n_relevant_skills(vis, lambd, outcome_folder, table_label, num_topics = 19, num_terms = 15):
    """
    Generates a table with the n most relevant terms for each of the k topics of a given LDAvis object 

    Parameters
    ----------
    vis : pyLDAvis object
        outcome of pyLDAvis.prepare function
    lambd : [0,1]
        relevance metric (see Sievert and Shirley 2014:66)
    table_label : string
        title for the output table
    num_topics : scalar
        Number of topics. The default is 19.
    num_terms : scalar
        Number of top terms. The default is 15.

    Returns
    -------
    Csv table

    """
        
    relevant_skills = {}

    for i in range(1,num_topics+1): ## Indecies are 1-based, not 0-based
        topic = vis.topic_info[vis.topic_info.Category == 'Topic'+str(i)].copy()
        topic['relevance'] = topic['loglift']*(1-lambd)+topic['logprob']*lambd
        relevant_skills['Topic '+str(i)] = topic.sort_values(by='relevance', ascending=False).Term[:num_terms].values
    
    relevant_skills_list = {}
    for i in range(num_topics):
        relevant_skills_list[i] = ', '.join(relevant_skills[ 'Topic {}'.format(i+1)])
        
        
    # Dictionary with ChatGPT labels, index based on the ordering of LDA vis .topic_info 
    chatGPT_topics_labels_LDAvis_order = {}
    chatGPT_topics_labels_LDAvis_order[0] = "Project Management"
    chatGPT_topics_labels_LDAvis_order[1] = "Office administration and management"
    chatGPT_topics_labels_LDAvis_order[2] = "Sales and Business Development"
    chatGPT_topics_labels_LDAvis_order[3] = "Communication and Interpersonal Abilities"
    chatGPT_topics_labels_LDAvis_order[4] = "Caregiving and Support Services"
    chatGPT_topics_labels_LDAvis_order[5] = "Customer Service and Retail Operations"
    chatGPT_topics_labels_LDAvis_order[6] = "Digital Marketing and Content Strategy"
    chatGPT_topics_labels_LDAvis_order[7] = "Financial operations"
    chatGPT_topics_labels_LDAvis_order[8] = "Web Development and Software Engineering"
    chatGPT_topics_labels_LDAvis_order[9] = "Logistics and Supply Chain Management"
    chatGPT_topics_labels_LDAvis_order[10] = "Facility Maintenance"
    chatGPT_topics_labels_LDAvis_order[11] = "Healthcare and Patient Care"
    chatGPT_topics_labels_LDAvis_order[12] = "Business stragegy"
    chatGPT_topics_labels_LDAvis_order[13] = "Engineering and Technical Expertise"
    chatGPT_topics_labels_LDAvis_order[14] = "Manufacturing and Engineering"
    chatGPT_topics_labels_LDAvis_order[15] = "Data Management and Analysis"
    chatGPT_topics_labels_LDAvis_order[16] = "Technical Support and Troubleshooting"
    chatGPT_topics_labels_LDAvis_order[17] = "Graphic Design and Creative Media"
    chatGPT_topics_labels_LDAvis_order[18] = "Scientific Research and Laboratory Work"
    
    file_name = table_label + 'topics_'+ str(num_terms) + '_relevant_l' + str(lambd) + '_skills.csv'
    with open(os.path.join(outcome_folder, file_name), mode='w') as fo:
        for i in range(len(relevant_skills_list)):
            fo.write('"'+chatGPT_topics_labels_LDAvis_order[list(relevant_skills_list.keys())[i]]+'"')
            fo.write(',')
            fo.write('"'+list(relevant_skills_list.values())[i]+'"')
            fo.write(',')
            fo.write('\n')
   
    
###########
# TABLE 4 #
###########

tables_n_relevant_skills(vis, 0.7, path_k_sol, "M4_")


############
# TABLE S3 #
############

tables_n_relevant_skills(vis, 1, path_k_sol, "S3_")


#######################
# TABLE 5 and TABLE 6 #
#######################  

# Add the job identifier jobID that is missing from mmd_df
mmd_df_jid = mmd_df.join(sample_uniqueJobID.loc[:,['JobID', 'UKSOCCode']],
            on=None, how='left', sort=False)

# Add the document length 
mmd_df_jid['doc_length'] =dic_topics['docs_lens']

# Extract relevant JOb IDs.
mmd_df_jid['max_proba'] = mmd_df_jid.iloc[:,0:19].max(axis='columns')

mmd_df_jid.loc[(mmd_df_jid['Minor_SOC'] == "813"),['JobID', 'doc_length','max_proba']]

docs813 = mmd_df_jid.loc[(mmd_df_jid['Minor_SOC'] == "813") & (mmd_df_jid['doc_length'] > 4), ['JobID', 'doc_length','max_proba']]

print("Legionella Risk Assessor, specialized profile")
print(sample_600k.loc[sample_600k['JobID'] == 764505734, ['Skill', 'UKSOCCode']])
print("Legionella Risk Assessor, generalist profile")
print(sample_600k.loc[sample_600k['JobID'] == 764987517,  ['Skill', 'UKSOCCode']])

topic_labels = [{str(k):v} for k,v in chatGPT_topics_labels.items()]

profile_ex1 = mmd_df_jid.loc[mmd_df_jid['JobID'] == 764505734, '0': '18']
profile_ex2 = mmd_df_jid.loc[mmd_df_jid['JobID'] == 764987517, '0': '18']

profile_ex1.rename(columns=dict(zip(profile_ex1.columns, chatGPT_topics_labels.values())), inplace=True)
profile_ex2.rename(columns=dict(zip(profile_ex2.columns, chatGPT_topics_labels.values())), inplace=True)

profile_ex1.transpose().to_csv(
    os.path.join(path_k_sol_desc, 'M5_SkillProfile_ex1.csv'), sep=',')

profile_ex2.transpose().to_csv(
    os.path.join(path_k_sol_desc, 'M6_SkillProfile_ex2.csv'), sep=',')






