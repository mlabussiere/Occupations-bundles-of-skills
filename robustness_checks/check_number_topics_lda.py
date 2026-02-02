# -*- coding: utf-8 -*-
"""
SCRIPT ROBUSTNESS CHECK NUMBER OF TOPICS 1/2
GENERATES 5, 10, 20, 50, 100-TOPIC LDA SOLUTIONS
"""

from SCR0_initialization import *

## SPECIFIC PACKAGES

from functions.FCT_LDA_BITERM import choice_k, topics_analysis, topics_descriptive_stat
from functools import reduce 

from wakepy import keep


## SPECIFIC PATHS

path_nbrt_output = os.path.join(path_output, 'LDA_Biterm', 'Robustnesscheck_differentK')


## LOAD DATA

with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'rb') as f:
    sample_600k  = pickle.load(f)

label_df = '600k'


## LDA LOOP OVER DIFFERENT NUMBERS OF TOPICS: 5, 10, 20, 50, 100


output_list = []
for k in [5, 10, 20, 50, 100]:
    
    print("k=", k)
    label_k = "LDA_sol_" + str(k) + "_" + label_df
    path_k_sol = os.path.join(path_nbrt_output, label_k)
    
    for folder in [path_k_sol]:    
        if not os.path.exists(folder):
                os.makedirs(folder)  
    
    
    # Create or extract LDA outputs dictionary
    
    if not os.path.exists(os.path.join(path_k_sol, 'pickle_dic_' + label_k)) :
        print(r"/!\ WARNING: long running time")
        with keep.running():
            dic_topics = topics_analysis(sample_600k, path_k_sol, label_k, k, hp_alpha = None, hp_beta = None)
    
    else :
        print("Dictionary with LDA outputs for chosen k already saved")
        with open(os.path.join(path_k_sol, 'pickle_dic_' + label_k), 'rb') as f:
            dic_topics  = pickle.load(f)
    
            
    # Create dataframe with all topic solutions
        
    docs_topics = pd.DataFrame(dic_topics['docs_topics'])
    
    docs_topics.rename(columns=lambda x: 'T'+ str(k) + '_' + str(x), inplace=True)
    
    output_list.append(docs_topics)
    

# Merge with other job characteristics 

output_df = reduce(lambda left, right:  
                left.join(right),
                output_list)

sample_uniqueJobID = sample_600k.drop_duplicates(subset='JobID', ignore_index=True)

lda_sample = output_df.join(sample_uniqueJobID,
            on=None, how='left', sort=False)

# Save output DataFrame 
    
with open(os.path.join(path_nbrt_output, 'lda_sample_checkK'), 'wb') as f:
    pickle.dump(lda_sample, f)






