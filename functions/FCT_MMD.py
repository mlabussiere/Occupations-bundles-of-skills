"""
FCT_MMD
Functions to calculate the Maximum mean discrepancy (MMD) between occupations
"""

from SCR0_initialization import *

# SPECIFIC PACKAGES 
from sklearn import metrics



#######
# MMD #
########


def MMD_dist_df_gauss(df, SOC_var, path_MMD_output, gamma, k=19, block_size=2000):
    """
        Function performing the MMD distance with a gaussian kernel between the given SOC categories
        /!\ Memory efficient: calculates by blocks
        /!\ May produce numerical errors when gamma is very small 
        
        Parameters
        ---------
        df: DataFrame
            The documents-topics df with SOC variables 
        SOC_var: string
            The variable to be used for SOC membership ('Major_SOC', 'SubMajor_SOC' or 'Minor_SOC')
        path_MMD_output: path
            Path to the MMD outputs folder 
        gamma: scalar
            Gamma value for the RBF kernel (see Schrab et al. 2023).
        k: scalar
            The number of topics of the LDA biterm model (=19 by default)
        block_size: scalar
            Size to be used for the block calculation (=2000 by default)
            
        Returns
        -------
            a distance matrix (also saved as a pickle)
            a dictionary of keys for the SOC labels 
    """   
    
    
    
    # Output folder
    path_serialized_mmd = os.path.join(path_MMD_output, "Gamma_" + str(gamma), "Serialized_MMD_outputs")

    if not os.path.exists(path_serialized_mmd):
            os.makedirs(path_serialized_mmd)
            
    gamma_label = str(gamma).replace('.','')
    
    
    # Split the docs-topics matrix in occupation-specific matrices
    min_topic_index = 0
    max_topic_index = k-1
    dic_soc_matrices = {}
    for s in set(df.loc[df[SOC_var].notna(), SOC_var]):
             dic_soc_matrices["{:.0f}".format(float(s))] = df.loc[(df[SOC_var] == s)].iloc[:, min_topic_index:max_topic_index].to_numpy()
    
    
    # Dictionary of keys for the SOC labels 
    if not os.path.exists(os.path.join(path_MMD_output, 'MMDlabel_keys_' + SOC_var)):
        print("Creation key dictionary for", SOC_var)
        SOC_keys = {}
        for i, k in enumerate(sorted(dic_soc_matrices.keys())):
            SOC_keys["{:.0f}".format(float(k))] = i  
        
        # Export label keys
        with open(os.path.join(path_MMD_output, 'MMDlabel_keys_' + SOC_var), 'wb') as f:
            pickle.dump(SOC_keys, f)
    
    else:
        print("Key dictionary for", SOC_var, "already saved")
        with open(os.path.join(path_MMD_output, 'MMDlabel_keys_' + SOC_var), 'rb') as f:
            SOC_keys = pickle.load(f) 
        
    dic_soc_matrices_iter = {SOC_keys[new_key]:value 
                             for new_key, value 
                             in zip(dic_soc_matrices.keys(),dic_soc_matrices.values())}
        
    nbr_soc = len(dic_soc_matrices_iter.keys())
    

    # MMD DISTANCE MATRIX
    if not os.path.exists(os.path.join(path_serialized_mmd, 'MMDdist_matrix_' + SOC_var + gamma_label)):  
        print("Creation MMD distance matrix for", SOC_var, "Gamma", gamma, "/!\ Time-consuming")
        XX = np.zeros(nbr_soc) 
        dist_matrix = np.zeros((nbr_soc,nbr_soc))

        # Calculate quadratic terms        
        for i in range(nbr_soc):
            nb_features_i = len(dic_soc_matrices_iter[i])
            for ik in range(0,nb_features_i, block_size):
                idx_ik = range(ik, min(block_size + ik, nb_features_i))
                XX[i] += metrics.pairwise.rbf_kernel(dic_soc_matrices_iter[i][idx_ik,:],
                                                     dic_soc_matrices_iter[i][idx_ik,:], gamma).sum()/nb_features_i/nb_features_i
                for il in range(ik + block_size, nb_features_i, block_size):
                    idx_il = range(il ,min(block_size + il, nb_features_i))
                    XX[i] += 2*metrics.pairwise.rbf_kernel(dic_soc_matrices_iter[i][idx_ik,:], 
                                                           dic_soc_matrices_iter[i][idx_il,:], gamma).sum()/nb_features_i/nb_features_i
                
                for j in range(i+1, nbr_soc) :
                    nb_features_j = len(dic_soc_matrices_iter[j])
                    for jk in range(0,nb_features_j, block_size):
                        idx_jk = range(jk, min(block_size + jk, nb_features_j))
                        dist_matrix[i,j] += metrics.pairwise.rbf_kernel(dic_soc_matrices_iter[i][idx_ik,:], 
                                                    dic_soc_matrices_iter[j][idx_jk,:], gamma).sum()/nb_features_j/nb_features_i
                
            print(round(1-(nbr_soc	-i)*(nbr_soc-i-1)/(nbr_soc*(nbr_soc+1)),3), "/1 done")
            
        # Calculate term-by-term distances
        for i in range(nbr_soc) :
             for j in range(i+1,nbr_soc) :
                 dist_matrix[i,j] = XX[i] + XX[j] - 2*dist_matrix[i,j]
                 dist_matrix[j,i] = dist_matrix[i,j]    
    
        
        with open(os.path.join(path_serialized_mmd, 'MMDdist_matrix_' + SOC_var + gamma_label), 'wb') as f:
            pickle.dump(dist_matrix, f)

    else :  
        print("MMD distance matrix for", SOC_var, "already saved")
        with open(os.path.join(path_serialized_mmd, 'MMDdist_matrix_' + SOC_var + gamma_label), 'rb') as f:
            dist_matrix  = pickle.load(f)
        
    # MMD distance dataframe
    dist_df = pd.DataFrame(dist_matrix)
    
    return dist_df, SOC_keys



