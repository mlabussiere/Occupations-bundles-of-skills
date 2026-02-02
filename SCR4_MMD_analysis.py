
"""
SCRIPT 4
Calculation of MMD distances on the stratified 600k sample
"""

from SCR0_initialization import *


## SPECIFIC PATHS

path_MMD_output = os.path.join(path_output, "MMD")

if not os.path.exists(path_MMD_output):
        os.makedirs(path_MMD_output)
        
## SPECIFIC PACKAGES 

from functions.FCT_MMD import *
from sklearn.metrics.pairwise import euclidean_distances
from wakepy import keep


## DEFINITIONS

k = 19 

with open(os.path.join(path_df_pickle, 'stratified_sample_2019_600k'), 'rb') as f:
    sample_600k = pickle.load(f)
    
with open(os.path.join(path_df_pickle, 'mmd_df'), 'rb') as f:
    mmd_df = pickle.load(f)


## VARIANCE OF EACH DIMENSION

var_dim = mmd_df.loc[:,"0":str(k-1)].var()
mean_dim = mmd_df.loc[:,"0":str(k-1)].mean()
plt.plot(var_dim, label='Variance')
plt.plot(mean_dim, label='Mean')
plt.xlabel('Topic dimensions')
plt.legend(fontsize=12)
plt.savefig(os.path.join(path_MMD_output, "MeanVarDimensions.pdf"), bbox_inches='tight')



## DETERMINATION OF GAMMA WITH MEDIAN HEURISTIC

gamma_heuristic = 1.49

try: 
    gamma_heuristic
except NameError: 
    print("Determination of median heuristic by bootstrapping /!\ time consuming (< 1 hour)")

    X = mmd_df.iloc[:,:k]
    
    # Random sample of 30k to decrease computing time
    # Bootstrapping: we take the average gamma from 10 random samples 
    N_sample = 30000 
    L_seed = [345,432,543,876,12,543,765,987,432,132]
    
    dic_gamma = {}
    for seed in L_seed:
        X_sample = X.sample(n=N_sample, replace=False, random_state=seed).to_numpy()
        pairwise_dist = euclidean_distances(X_sample, X_sample)
        np.fill_diagonal(pairwise_dist, np.nan)
        dic_gamma[seed] = 1/(np.nanmedian(pairwise_dist)*np.nanmedian(pairwise_dist))
        print('Seed', seed, 'done')
        
    print("Average gamma", round(np.mean(list(dic_gamma.values())), 2), 
          "Std"          , round(np.std(list(dic_gamma.values())), 3))
    
    gamma_heuristic = round(np.mean(list(dic_gamma.values())), 2)



## MMD RBF GAUSSIAN KERNEL FUNCTION  

def MMD_SOC_heatmaps(df_kminus1, gamma, path_MMD_output, output_label, unit = None) :

    """
    Calculates the MMD distance between Major, Sub-major, Minor and (optionnally Unit)
    groups for a given gamma and produces the associated heatmaps
    
    Parameters
    ----------
    df_kminus1 : DataFrame
        DataFrame N x k-1 with N the number of job ads and k the topic loads 
    gamma : scalar
        Gamma parameter for the MMD distance (see Schrab et al. 2023).
    path_MMD_output : path
        Path to the MMD outputs folder
    output_label : list of at least three strings
        Prefix for the saved outputs (ends preferably with "_" for readability)
        by decreasing order of aggregation (major, submajor, minor(, unit))
    unit : boolean, optional
        If True, calculates the distance matrix/heatmap between Unit groups
        

    Returns
    -------
    Heatmaps at major, submajor, minor levels  
    Serialized distance matrices 
    Serialized label dictionaries
    """ 
    
    # Optional parameter: calculates the distance matrix between unit groups
    if unit == None:
        unit = False
    
    # Output folder
    path_MMD_output_gamma = os.path.join(path_MMD_output, "Gamma_" + str(gamma))
    
    if not os.path.exists(path_MMD_output_gamma):
            os.makedirs(path_MMD_output_gamma)
    
    # Seaborn parameters
    sns.set_theme(style="white")
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    
    # Major groups #
    ################
    
    SOC_var = 'Major_SOC'
    dist_df, Major_keys = MMD_dist_df_gauss(df_kminus1, SOC_var, path_MMD_output, gamma, k)
    
    # Seaborn mask
    mask = np.triu(np.ones_like(dist_df, dtype=bool))
    
    # MMD Heatmap 
    fig, ax = plt.subplots(figsize=(20, 10))
    sns.heatmap(dist_df, mask=mask, cmap=cmap, #vmax=1.2, #(for _comparable)
                square=True, linewidths=.5,
                xticklabels=list(Major_keys.keys()),
                yticklabels=list(Major_keys.keys()),
                cbar_kws={"shrink": 0.9, 'pad':0.0001})
    plt.setp(ax.get_xticklabels(), ha="center", rotation=0, va="bottom", size=12)
    plt.setp(ax.get_yticklabels(), ha="center", rotation=0, va="center", size=12)
    plt.savefig(os.path.join(path_MMD_output_gamma, output_label[0] + "Heatmap_MMD_" + SOC_var + ".pdf"), bbox_inches='tight')
 
    
    # Sub-Major groups #
    ####################
    
    SOC_var = 'SubMajor_SOC'
    dist_df, SubMajor_keys = MMD_dist_df_gauss(df_kminus1, SOC_var, path_MMD_output, gamma, k)
    
    # Seaborn mask
    mask = np.triu(np.ones_like(dist_df, dtype=bool))
    
    # MMD Heatmap 
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.heatmap(dist_df, mask=mask, cmap=cmap, #=1.2, #(for _comparable)
                square=True, linewidths=.5,
                xticklabels=list(SubMajor_keys.keys()),
                yticklabels=list(SubMajor_keys.keys()),
                cbar_kws={"shrink": 0.9, 'pad':0.01})
    plt.setp(ax.get_xticklabels(), ha="center", rotation=90, va="bottom")
    plt.setp(ax.get_yticklabels(), ha="center", rotation=0, va="center")
    plt.savefig(os.path.join(path_MMD_output_gamma, output_label[1] + "Heatmap_MMD_" + SOC_var + ".pdf"), bbox_inches='tight')

       
    # Minor groups #
    ################
    
    SOC_var = 'Minor_SOC'
    dist_df, Minor_keys = MMD_dist_df_gauss(df_kminus1, SOC_var, path_MMD_output, gamma, k)
      
    # Seaborn mask
    mask = np.triu(np.ones_like(dist_df, dtype=bool))
    
    # MMD Heatmap 
    fig, ax = plt.subplots(figsize=(20, 10))
    sns.heatmap(dist_df, mask=mask, cmap=cmap, #vmax=1.2, #(for _comparable)
                square=True, linewidths=.5,
                xticklabels=list(Minor_keys.keys()),
                yticklabels=list(Minor_keys.keys()),
                cbar_kws={"shrink": 0.9, 'pad':0.01})
                #robust=True)
    plt.setp(ax.get_xticklabels(), ha="center", rotation=90, va="bottom", size=8)
    plt.setp(ax.get_yticklabels(), ha="center", rotation=0, va="center", size=8)
    plt.savefig(os.path.join(path_MMD_output_gamma, output_label[2] + "Heatmap_MMD_" + SOC_var + ".pdf"), bbox_inches='tight')
    

    # Unit groups #
    ################    
    if unit == True:
        
        SOC_var = 'SOC'
        dist_df, SOC4d_keys = MMD_dist_df_gauss(mmd_df_dimless, SOC_var, path_MMD_output, gamma, k)
        
        # Seaborn mask 
        mask = np.triu(np.ones_like(dist_df, dtype=bool))
        
        # MMD Heatmap
        fig, ax = plt.subplots(figsize=(40, 20))
        sns.heatmap(dist_df, mask=mask, cmap=cmap, 
                    square=True, linewidths=.5,
                    xticklabels=list(SOC4d_keys.keys()),
                    yticklabels=list(SOC4d_keys.keys()),
                    cbar_kws={"shrink": 0.9, 'pad':0.01})
        plt.setp(ax.get_xticklabels(), ha="center", rotation=90, va="bottom", size=1)
        plt.setp(ax.get_yticklabels(), ha="center", rotation=0, va="center", size=1)
        plt.savefig(os.path.join(path_MMD_output_gamma, output_label[3] + "Heatmap_MMD_" + SOC_var + ".pdf"), bbox_inches='tight')



## HEATMAPS FOR DIFFERENT GAMMA VALUES 

# Remove one dimension 
mmd_df_dimless = mmd_df.drop(['0'], axis=1)

with keep.running():

    ##############################################  
    # FIGURE 4, FIGURE 5B, FIGURE 6B, FIGURE S18 #
    ##############################################  
    
    MMD_SOC_heatmaps(mmd_df_dimless, gamma_heuristic, path_MMD_output, ['M4_', 'M5B_', 'M6B_','S18_'], unit=True)
      
    #############
    # FIGURE S9 #
    #############
    
    MMD_SOC_heatmaps(mmd_df_dimless, 0.1, path_MMD_output, ['', '', 'S9_'])
    
    ##############
    # FIGURE S10 #
    ##############
    
    MMD_SOC_heatmaps(mmd_df_dimless, 5, path_MMD_output, ['', '', 'S10_'])
    
    ##############
    # FIGURE S12 #
    ##############
    
    MMD_SOC_heatmaps(mmd_df_dimless, 10, path_MMD_output, ['', '', 'S12_'])
    


## THEORETICAL HEATMAPS 

# Seaborn parameters
sns.set_theme(style="white")
cmap = sns.diverging_palette(230, 20, as_cmap=True)

gamma = gamma_heuristic 
# NB choice of gamma is arbitrary; 
# The distance matrix is just retrieved to get the right size
gamma_label = str(gamma).replace('.','')
path_to_dist_matrix = os.path.join(path_MMD_output, 'Gamma_' + str(gamma), 'Serialized_MMD_outputs')


## SUBMAJOR GROUPS

SOC_var = 'SubMajor_SOC'

with open(os.path.join(path_MMD_output, 'MMDlabel_keys_' + SOC_var), 'rb') as f:
    SubMajor_keys = pickle.load(f) 

invert_SubMajor_keys = dict([(v,k) for k,v in SubMajor_keys.items()]) 

with open(os.path.join(path_to_dist_matrix, 'MMDdist_matrix_' + SOC_var + gamma_label), 'rb') as f:
    dist_df  = pd.DataFrame(pickle.load(f))

dist_df_smaj = dist_df*0
for i in range(len(invert_SubMajor_keys)):
    for j in range(i+1,len(invert_SubMajor_keys)):
        if(np.floor(int(invert_SubMajor_keys[i])/10)==np.floor(int(invert_SubMajor_keys[j])/10)):
            dist_df_smaj.loc[j,i]  = np.abs(np.random.normal(0,10**(-1)))
        else:
            dist_df_smaj.loc[j,i]  = np.abs(np.random.normal(1,10**(-1)))

mask = np.triu(np.ones_like(dist_df, dtype=bool))

#############
# FIGURE 5A #
#############
 
fig, ax = plt.subplots(figsize=(12, 6))
sns.heatmap(dist_df_smaj,mask=mask, cmap=cmap, cbar=False,
            square=True, linewidths=.5,
            xticklabels=list(SubMajor_keys.keys()),
            yticklabels=list(SubMajor_keys.keys()),
            cbar_kws={"shrink": 0.95})
plt.setp(ax.get_xticklabels(), ha="center", rotation=90, va="bottom")
plt.setp(ax.get_yticklabels(), ha="center", rotation=0, va="center")
plt.savefig(os.path.join(path_MMD_output, "M5A_Heatmap_MMD_" + SOC_var + "_theoretical.pdf"), bbox_inches='tight')



## MINOR GROUPS

SOC_var = 'Minor_SOC'

with open(os.path.join(path_MMD_output, 'MMDlabel_keys_' + SOC_var), 'rb') as f:
    Minor_keys = pickle.load(f) 

invert_Minor_keys = dict([(v,k) for k,v in Minor_keys.items()])

with open(os.path.join(path_to_dist_matrix, 'MMDdist_matrix_' + SOC_var + gamma_label), 'rb') as f:
    dist_df  = pd.DataFrame(pickle.load(f))

dist_df_min = dist_df*0
for i in range(len(invert_Minor_keys)):
    for j in range(i+1,len(invert_Minor_keys)):
        key_dif = abs(np.floor(int(invert_Minor_keys[i])/100)-np.floor(int(invert_Minor_keys[j])/100))
        if(key_dif==0):
            dist_df_min.loc[j,i] += np.abs(np.random.normal(0,10**(-1)))
        else:
            dist_df_min.loc[j,i] += np.abs(np.random.normal(1+key_dif*0.2,10**(-1)))
        key_dif = abs(np.floor(int(invert_Minor_keys[i])/10)-np.floor(int(invert_Minor_keys[j])/10))      
        if(key_dif==0):
            dist_df_min.loc[j,i] += np.abs(np.random.normal(0,10**(-1)))
        else:
            dist_df_min.loc[j,i] += np.abs(np.random.normal(1+key_dif*0.0,10**(-1)))

mask = np.triu(np.ones_like(dist_df, dtype=bool))

#############
# FIGURE 6A #
#############

fig, ax = plt.subplots(figsize=(20, 10))
sns.heatmap(dist_df_min, mask=mask, cmap=cmap, cbar=False,
            square=True, linewidths=.5,
            xticklabels=list(Minor_keys.keys()),
            yticklabels=list(Minor_keys.keys()))
plt.setp(ax.get_xticklabels(), ha="center", rotation=90, va="bottom", size=8)
plt.setp(ax.get_yticklabels(), ha="center", rotation=0, va="center", size=8)
plt.savefig(os.path.join(path_MMD_output, "M6A_Heatmap_MMD_" + SOC_var + "_theoretical.pdf"), bbox_inches='tight')

  
  