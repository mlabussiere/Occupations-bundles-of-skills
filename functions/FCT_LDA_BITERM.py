"""
FCT_LDA_BITERM
LDA BITERM functions - Functions to choose the number of topics (k) and analyze a given topic solution
"""

from SCR0_initialization import *


# SPECIFIC PACKAGES 

import time 
import warnings 
import re
import pyLDAvis
import bitermplus as btm


def choice_k(data, output_folder, k_start= 5, k_end= 20, hp_alpha= None, hp_beta= None):
    
    """
        Runs LDA models with varying number of topics for a given data frame
        
        Arguments
        ----------
            Data (job ad x skills observations as rows and skills characteristics as columns)
            Output folder: path to the folder where the output visualizations are saved
            Number of topics, from k_start to k_end included (by default: {5,20})
            Hyperparameter alpha (by default = 1/k)
            Hyperparameter beta (by default = 1/k)
            
        Fixed parameters
        ----------------
            M number of top words for coherence calculation (=3)
            
        Outputs
        -------
            Visualisation for each cluster solution (html)
            
        Returns
        -------
            Perplexity
            Coherence U_mass
    """
    
    # OUTPUT SUBFOLDER FOR SAVING VISUALISATIONS
   
    if not os.path.exists(os.path.join(output_folder, 'vis')):
        os.mkdir(os.path.join(output_folder, 'vis'))   
    
    N_jobads = data['JobID'].nunique()
    print('Number of job ads:',  N_jobads) 

    # RECODING
    
    # Check string length for bitermplus -> one-letter skills
    data['Skill_len'] = data['Skill']. apply(len)
    print('Skills made of one letter only:')
    print(data.loc[(data['Skill_len']==1), 'Skill'].value_counts())
    
    # Replace one-letter skills 
    data['Skill'] = np.where(data['Skill'] == 'R', 'Rlanguage', data['Skill'])

    # Check special characters
    print('Skills with a + symbol', 
          data.loc[(data['Skill'].str.find('+') > -1),'Skill'].unique())
    print('Skills with a # symbol', 
          data.loc[(data['Skill'].str.find('#') > -1),'Skill'].unique())
    
    # Replace special characters        
    data['Skill'].replace([r'\+','#'], ['plus','hash'], regex=True, inplace=True) 
    # NB '+' is a regex character: needs to be escaped. 

    
    # TEXT PRE-PROCESSING
    
    # Remove the spaces 
    data['Skill_concat'] =  ["".join(data.iloc[i,2].split()) for i in range(0,len(data))]
    # Remove special characters
    data['Skill_concat'] = [re.sub(r"[^a-zA-Z0-9 ]", "", skill) for skill in data['Skill_concat']]

       
    # PREPARATION CORPUS
        
    # Dictionary {key=ads, value=sets of skills} 
    dic_ad_words = {}
    for job in data['JobID'].unique():
        dic_ad_words[job] = ' '.join(data.loc[data['JobID']== job,'Skill_concat'].tolist())
          
    # List of sets of skills by job ad
    list_words = list(dic_ad_words.values())
  
    # Convert to lower cases because get_words_freqs() converts all strings
    # to lower case = conflict between vocabulary and list_words 
    list_words = list(map(lambda x: x.lower(), list_words))

    
    # BITERM PREPROCESSING
    
    # Obtain terms frequency in a sparse matrix and corpus vocabulary
    X, vocabulary, vocab_dict = btm.get_words_freqs(list_words)
      
    # Vectorize documents
    # words are replaced by their IDs
    docs_vec = btm.get_vectorized_docs(list_words, vocabulary)

    # Extract length of each document        
    docs_lens = list(map(len, docs_vec))

    # Generate biterms
    biterms = btm.get_biterms(docs_vec)
    
    
    # INITIALIZING AND RUNNING MODELS FOR DIFFERENT VALUES OF K
    
    # Metrics
    coherence_umass = []
    perplexity = []
    
    # Parameters
    nb_top_topics = 3
    
    for k in range(k_start,k_end+1):
        
        start_time = time.time()
        model = btm.BTM(
            X, vocabulary, seed=50, T=k, M=nb_top_topics, alpha=1/k, beta=1/k)
        model.fit(biterms, iterations=2000)
        
        print('Time taken by LDA BTM model', k, "topics:",  f'{(time.time() - start_time)/60:.0f}', 'minutes')
        
        # To avoid Deprecation warnings about the imp module
        warnings.filterwarnings("ignore", category=DeprecationWarning) 
          
        # Return documents vs. topics probability matrix
        docs_topics = model.transform(docs_vec)
        
        # Return topics vs. terms probability matrix
        topics_terms = model.matrix_topics_words_
        
        # Extract frequency for each term
        term_freq = np.sum(X.todense(), axis=0).tolist()[0]

        # Calculate metrics
        perplexity.append((k,btm.perplexity(model.matrix_topics_words_, docs_topics, X, k)))
        coherence_umass.append((k,btm.coherence(model.matrix_topics_words_, X, M=nb_top_topics)))
        
        # Extract labels
        # btm.get_docs_top_topic(list_words, model.matrix_docs_topics_)
                    
        # Create visualization with PYLDAVIS
        vis = pyLDAvis.prepare(topics_terms, docs_topics, docs_lens, vocabulary, term_freq, R=10)

        '''
        pyLDAvis.prepare(topic_term_dists, doc_topic_dists, doc_lengths, vocab, term_frequency, R=30, ...)
    
        topic_term_dists    matrix of topic-term probabilities (n_topics, n_terms)
        doc_topic_dists     matrix of document-topic probabilities (n_docs, n_topics)
        doc_lengths         the length (number of words) of each document, array of shape n_docs
        vocab               list of all the words in the corpus used to train the model, array of shape n_terms
        term_frequency      count of each particular term over the entire corpus, array of shape n_terms
        '''
        
        # Save as html
                    
        pyLDAvis.save_html(vis, os.path.join(output_folder, 'vis', 'btmplus' + str(k) + '.html'))
        
        print("Number of topics k", k)
        
        
    return perplexity, coherence_umass


def topics_analysis(data, output_folder, label, k, hp_alpha = None, hp_beta = None):
        
    """
        Runs LDA on a given dataset with for given number of topics
        
        Arguments
        ---------
            Data (job ad x skills observations as rows and skills characteristics as columns)
            Output path: path where the outputs are saved
            Label: label to be used for the output file names (string)
            k: the number of topics
            Hyperparameter alpha (by default = 1/k)
            Hyperparameter beta (by default = 1/k)
            
        Returns
        -------
            In a dictionary:
                X:            sparse mat(n_documents, n_terms)
                vocabulary:   array (n_terms)
                vocab_dict:   dic(ID,term)
                docs_topics:  mat(n_documents, n_topics)
                topics_terms: mat(n_topics, n_terms)
                docs_lens:    list(n_documents) of document length
                term_freq:    list(n_terms) of term frequency 
                top_skills:   mat(20,n_topics)
                mat_sk_type:  3 skill type vectors (ordered by IDs)
                ->  this dictionary is also saved as a pickle in the output folder.
                
        Outputs
        -------
            Visualisation for each cluster solution (html)
            Dictionary containing for each ad the concatenated skills as a list (pickle)
    """
    
    # Default values hyperparameters
    
    if hp_alpha is None:
        hp_alpha = 1/k
    if hp_beta is None:
        hp_beta = 1/k

    
    # RECODING
    
    # Check string length for bitermplus -> one-letter skills
    data['Skill_len'] = data['Skill'].apply(len)
    print(data.loc[(data['Skill_len']==1), 'Skill'].value_counts())
    
    # Replacement one-letter skills 
    data['Skill'] = np.where(data['Skill'] == 'R', 'Rlanguage', data['Skill'])

    # Check special characters
    print('Skills with a + symbol', 
          data.loc[(data['Skill'].str.find('+') > -1),'Skill'].unique())
    print('Skills with a # symbol', 
          data.loc[(data['Skill'].str.find('#') > -1),'Skill'].unique())
    
    # Replacement special characters        
    data['Skill'].replace([r'\+','#'], ['plus','hash'], regex=True, inplace=True) 
    # NB '+' is a regex character: needs to be escaped. 


    # EXTRACTION SKILL TYPE DATAFRAME 
    
    df_uniqskills = data.drop_duplicates(subset=['Skill'])[['Skill','IsBaseline','IsSoftware']]
    
    # Softwares coded as baseline skills are only coded as softwares 
    print('Number of recoded software and baseline skills into softwares: ',
          len(df_uniqskills.loc[(df_uniqskills['IsBaseline'] == 1) & (df_uniqskills['IsSoftware'] == 1),:]))
    df_uniqskills['IsBaseline'] = np.where(
                (df_uniqskills['IsBaseline'] == 1) & (df_uniqskills['IsSoftware'] == 1),
                0, df_uniqskills['IsBaseline'])
    
    # Creation category for occupation specific skills 
    df_uniqskills['IsOccspecific'] = np.where(
                (df_uniqskills['IsBaseline'] == 0) & (df_uniqskills['IsSoftware'] == 0),
                1, 0) 
    
    # Remove the spaces 
    df_uniqskills['Skill_concat'] =  ["".join(df_uniqskills.iloc[i,0].split()) for i in range(0,len(df_uniqskills))]
    
    # Remove special characters
    df_uniqskills['Skill_concat'] = [re.sub(r"[^a-zA-Z0-9 ]", "", skill) for skill in df_uniqskills['Skill_concat']]
    
    # Lower case
    df_uniqskills['Skill_concat'] = df_uniqskills['Skill_concat'].str.lower()
    
    # Additional dupplicates due to different spelling
    print('Additional dupplicates due to different spelling',
          df_uniqskills[df_uniqskills.duplicated(['Skill_concat'], keep=False)])
    
    df_uniqskills = df_uniqskills.drop_duplicates(subset=['Skill_concat'])
    
    
    # TEXT PRE-PROCESSING
    
    # Remove the spaces 
    data['Skill_concat'] =  ["".join(data.iloc[i,2].split()) for i in range(0,len(data))]
    # Remove special characters
    data['Skill_concat'] = [re.sub(r"[^a-zA-Z0-9 ]", "", skill) for skill in data['Skill_concat']]
    
    
    # PREPARATION CORPUS
    
    # Dictionary {key=ads, value=sets of skills} 
    if not os.path.exists(os.path.join(path_LDA_output, 'pickle_dic_ad_words')):
        print("Creation of the dictionary {key=ads, value=sets of skills} (/!\ Time consuming, about 2,30 hours)")
        start_time = time.time()
        dic_ad_words = {}
        for job in data['JobID']:
            dic_ad_words[job] = ' '.join(data.loc[data['JobID']== job,'Skill_concat'].tolist())
            
        dic_time = time.time()
        print("dic_ad_words created after", f'{(dic_time-start_time)/3600:.2f}', 'hours')
        
        with open(os.path.join(path_LDA_output, 'pickle_dic_ad_words'), 'wb') as f:
                pickle.dump(dic_ad_words, f)
            
    else:
        print("Dictionary {key=ads, value=sets of skills} already saved")
        with open(os.path.join(path_LDA_output, 'pickle_dic_ad_words'), 'rb') as f:
               dic_ad_words = pickle.load(f)
 
    
    # List of sets of skills by job ad
    list_words = list(dic_ad_words.values())
    
    # Convert to lower cases because get_words_freqs() converts all strings
    # to lower case = vocabulary and list_words should match
    list_words = list(map(lambda x: x.lower(), list_words))
    
    print("list_words created")
       
    # BITERM PREPROCESSING
    
    # Obtain terms frequency in a sparse matrix and corpus vocabulary
    X, vocabulary, vocab_dict = btm.get_words_freqs(list_words)
    
    # Vectorize documents
    # words are replaced by their IDs
    docs_vec = btm.get_vectorized_docs(list_words, vocabulary)

    # Extract length of each document        
    docs_lens = list(map(len, docs_vec))

    # Generate biterms
    biterms = btm.get_biterms(docs_vec)
    
    print("biterm pre-processing done")
    
    # MATRICE OF SKILL TYPE (sorted by IDs) for FIGURE 3
    # Retrieve skills and their IDs
    ids_df = pd.DataFrame(vocab_dict.items(), columns=['Skill_concat', 'IDs'])
    # Merge with information about skill type
    df_id_sk_type = ids_df.merge(df_uniqskills, on='Skill_concat', how='inner', sort=False)
    df_id_sk_type = df_id_sk_type.sort_values(by='IDs')
    df_id_sk_type = df_id_sk_type.drop(columns=df_id_sk_type.loc[:,['Skill', 'Skill_concat']])
    mat_sk_type = np.array([df_id_sk_type['IsSoftware'].to_numpy(),
                           df_id_sk_type['IsBaseline'].to_numpy(),
                           df_id_sk_type['IsOccspecific'].to_numpy()]).transpose()

    
    # INITIALIZING AND RUNNING MODEL 
            
    # Parameters
    nb_top_topics = 3
    
    print("Biterm model running /!\ Time-consuming")
    model = btm.BTM(
        X, vocabulary, seed=50, T=k, M=nb_top_topics, alpha=hp_alpha, beta=hp_beta)
    model.fit(biterms, iterations=2000)
      
    # Return documents vs. topics probability matrix
    docs_topics = model.transform(docs_vec)
    
    # Return topics vs. terms probability matrix
    topics_terms = model.matrix_topics_words_
    
    # Extract frequency for each term
    term_freq = np.sum(X, axis=0).tolist()[0]
    # Note X is a CSR sparse matrix: do not use to_dense() to avoid high
    # memory requirements 
    
    # Extract the top terms
    top_skills = btm.get_top_topic_words(model, words_num=20)
 
    # Save all outputs in dictionary 
    dic_topics = {}
    dic_topics['X']            = X
    dic_topics['vocabulary']   = vocabulary
    dic_topics['vocab_dict']   = vocab_dict
    dic_topics['topics_terms'] = topics_terms
    dic_topics['docs_topics']  = docs_topics 
    dic_topics['term_freq']    = term_freq
    dic_topics['docs_lens']    = docs_lens
    dic_topics['mat_sk_type']  = mat_sk_type
    dic_topics['top_skills']   = top_skills
             
    
    with open(os.path.join(output_folder, 'pickle_dic_' + label), 'wb') as f:
            pickle.dump(dic_topics, f)
    
    # VISUALIZATION
    vis = pyLDAvis.prepare(topics_terms, docs_topics, docs_lens, vocabulary, term_freq, R=10)
    pyLDAvis.save_html(vis, os.path.join(output_folder, 'Vis_'+ label + '.html'))
    
    
    return dic_topics  
    

def topics_descriptive_stat(dic_topics, output_folder, topics_labels, row, col):

    """
        Runs descriptive statistics based on LDA outputs
        
        Arguments
        ---------
            Dic_topics: dictionary of LDA outputs, containing:
                docs_topics: mat(n_documents, n_topics)
                topics_terms: mat(n_topics, n_terms)
                top_skills: mat(20,n_topics)
                vocab_dict: dic(ID,term)
                mat_sk_type: 3 skill type vectors (ordered by IDs)
            Output_folder: path where the outputs are saved
            Topics_labels: labels to be used for the topics, stored in a dict of length k
            Row: number of rows for the multiple plots
            Col: number of columns for the multple plots
            
        Outputs
        -------
            Plots for highest and second highest topic weight + rank
            FIG 3 Distribution of skill type within each topic 
            Figures for supplementary materials: S13, S14, S15, S16, S17
    """
    
        
    # EXTRACTION LDA OUTPUTS
    
    topics_terms = dic_topics['topics_terms']
    docs_topics  = dic_topics['docs_topics']
    vocab_dict = dic_topics['vocab_dict']
    mat_sk_type = dic_topics['mat_sk_type']
    
    k = len(topics_terms)
    
    # PERCENTAGE OF SOFTWARE & BASELINE SKILLS IN EACH TOPIC
    
    topics_sktype = np.dot(topics_terms, mat_sk_type)
    topics_sktype = pd.DataFrame(topics_sktype, columns=['IsSoftware','IsBaseline','IsOccspecific'])
    topics_sktype.rename(index=topics_labels, inplace=True)
    
    ############
    # FIGURE 3 #
    ############
    # Plot in stacked bar chart
    topics_sktype.sort_values(by=['IsSoftware'], ascending=False, inplace=True)
    w = 0.6
    plt.plot()    
    plt.barh(topics_sktype.index, topics_sktype['IsSoftware'], w,
            label="Software", alpha=0.8, color='#DDAA33')
    plt.barh(topics_sktype.index, topics_sktype['IsBaseline'], w, 
            left=topics_sktype['IsSoftware'],
            label="Baseline", alpha=0.8, color='#004488')
    plt.barh(topics_sktype.index, topics_sktype['IsOccspecific'], w, 
            left=topics_sktype['IsSoftware'] + topics_sktype['IsBaseline'],
            label="Job-specific", 
            alpha=0.8, color='#BB5566')
    plt.legend(bbox_to_anchor=(0.5,-0.25), loc="lower center", ncol=3, title='Skill type')
    plt.xlabel('Cumulative probability of skill types within the skill category')
    plt.ylabel('LDA latent skill categories')  
    plt.savefig(os.path.join(output_folder, 'M3_topics_by_skilltype.pdf'),
    bbox_inches='tight')  
    plt.show()
    
    # EXPORT OUTPUT MATRIX
   
    # # Topic-terms matrix with skill labels (-->cosine similarity)
    # topics_terms_df = pd.DataFrame(topics_terms)
    # topics_terms_df.rename(columns=dict(map(reversed, vocab_dict.items())), inplace=True)
    
    # pickles_filepath = os.path.join(output_folder, 'pickle_topics_terms_wlabels')
    # with open(pickles_filepath, 'wb') as f:
    #         pickle.dump(topics_terms_df, f)      

    
    # DESCRIPTIVE STATISTICS
    
    ##############  
    # FIGURE S13 #
    ##############             
    # Documents' highest topic weight
    max_weight = pd.DataFrame(docs_topics).max(axis=1)
    
    print("Distribution higest probability")
    print(max_weight.describe())
    
    plt.figure()    
    plt.hist(max_weight, 
             weights=np.ones(len(max_weight))/len(max_weight),
             alpha=0.7, rwidth=0.93, bins=10)                 
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
    plt.xlabel("Probability")
    plt.ylabel("Percentage of job postings")
    plt.savefig(os.path.join(output_folder, 'S13_hist_1hprob_n.pdf'),
    bbox_inches='tight')  


    ##############  
    # FIGURE S14 #
    ##############          
    # Second highest topic weight (/!\ long running time)
    secondmax_weight = pd.DataFrame(docs_topics).apply(lambda row: row.nlargest(2).values[-1], axis=1)  
    # nlargest() returns a serie -> value + takes last element
    
    print("Distribution second-higest probability")
    print(secondmax_weight.describe())
    
    plt.figure()    
    plt.hist(secondmax_weight, 
              weights=np.ones(len(secondmax_weight))/len(secondmax_weight),
              alpha=0.7, rwidth=0.93, bins=10)                 
    plt.gca().yaxis.set_major_formatter(PercentFormatter(1))
    plt.xlabel("Probability")
    plt.ylabel("Percentage of job postings")
    plt.savefig(os.path.join(output_folder, 'S14_hist_2hprob_n.pdf'),
    bbox_inches='tight')
    
    ##############
    # FIGURE S15 #
    ##############
    plt.figure()
    fig, ax = plt.subplots(row,col, figsize=(11.69,8.27))
    fig.tight_layout(h_pad=4, w_pad=2.8)
    fig.suptitle('', fontsize=14)
    fig.subplots_adjust(top=0.92)
    t = 0
    for i in list(range(0,row)):
        for j in list(range(0,col)):
                if t<k:            
                    ax[i,j].hist(pd.DataFrame(docs_topics).iloc[:,0:19].iloc[:,t], 
                                 range=(0,1), bins=20, log=True,
                                 density = True, alpha=0.7, edgecolor='white')
                    ax[i,j].set_title(topics_labels[t], fontsize=10)
                    ax[i,j].set_ylabel('Log-scale density', fontsize=8)
                    ax[i,j].set_xlabel('Topic probability', fontsize=8, labelpad=7)
                    ax[i,j].tick_params(axis='both', which='major', pad=-1.2, labelsize=8)
                    ax[i,j].tick_params(axis='x', pad=5)
                    t=t+1    
                else:
                    ax[i,j].axis('off')
    plt.savefig(output_folder + "/S15_marginal_distributions_log.pdf", bbox_inches='tight')
    
    
    ##############
    # FIGURE S16 #
    ##############  
    plt.figure()
    fig, ax = plt.subplots(row,col, figsize=(11.69,8.27))
    fig.tight_layout(h_pad=4, w_pad=2.8)
    fig.suptitle('', fontsize=14)
    fig.subplots_adjust(top=0.92)
    t = 0
    for i in list(range(0,row)):
        for j in list(range(0,col)):
                if t<k:        
                    yval, bins = np.histogram(pd.DataFrame(docs_topics).iloc[:,0:19].iloc[:,t], range=(0,1), bins=20,
                    density=True)
                    log_yval = np.log(1+100*yval)
                    ax[i,j].bar(bins[:-1], log_yval, width=np.diff(bins), align='edge', alpha=0.7, edgecolor='white')
                    ax[i,j].set_title(topics_labels[t], fontsize=10)
                    ax[i,j].set_ylabel('Log-scale density', fontsize=8)
                    ax[i,j].set_ylim( top=8 )
                    ax[i,j].set_xlabel('Topic probability', fontsize=8, labelpad=7)
                    ax[i,j].tick_params(axis='both', which='major', pad=-1.2, labelsize=8)
                    ax[i,j].tick_params(axis='x', pad=5)
                    t=t+1    
                else:
                    ax[i,j].axis('off')
    plt.savefig(output_folder + "/S16_marginal_distributions_log_manual.pdf", bbox_inches='tight')

    
    ##############  
    # FIGURE S17 #
    ##############      
    # Rank distribution per topic
    rank_df = pd.DataFrame(docs_topics).rank(axis=1, ascending=False, method='min').astype(int)
        
    plt.figure()
    fig, ax = plt.subplots(row, col, figsize=(11.69,8.27), sharey=True)
    plt.setp(ax, xticks=range(0,k,2))
    fig.tight_layout(h_pad=4, w_pad=2.8)
    fig.subplots_adjust(top=0.92)
    l = 0
    for i in list(range(0,row)):
        for j in list(range(0,col)):
                if l<k:
                    ax[i,j].hist(rank_df[l], bins=k, alpha=0.7, ec="white", align='mid',
                                 weights = np.ones(len(rank_df)) / len(rank_df))
                    ax[i,j].set_title(topics_labels[l], fontsize=10)
                    ax[i,j].set_xlabel('Rank', fontsize=9)
                    ax[i,j].tick_params(axis='x', labelsize=8)
                    ax[i,j].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                    ax[i,j].set_yticks([0,0.1,0.2])
                    ax[i,j].set_ylabel('% of job ads', fontsize=8)
                    l=l+1
                else:
                    ax[i,j].axis('off')           
    plt.savefig(os.path.join(output_folder, 'S17_rank_distribution_pertopic_percents.pdf'),
    bbox_inches='tight')
 
    

