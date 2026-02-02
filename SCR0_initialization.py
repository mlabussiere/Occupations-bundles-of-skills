# -*- coding: utf-8 -*-
"""
SCRIPT 0
Initialization
Sets relative paths with IDE Spyder (-> to run with F5)
Import all necessary packages
"""

import os
import sys 


# MAKE SURE TO USE THE ASSOCIATED CONDA ENVIRONMENT bundles-of-skills-env (see environment.yml)


# SET WORKING DIRECTORY

__file__ = 'SCR0_initialization.py'
absolute_path = os.path.realpath(os.path.join(os.path.dirname(__file__)))

os.chdir(absolute_path)


# SET PATH TO BGT DATA (fill X)

# path_BGTdata = os.path.realpath(os.path.join(os.path.dirname(__file__), X)


# CREATION OUTPUT (SUB)FOLDERS

path_output  = os.path.join(absolute_path, 'Outputs')
        
path_df_pickle = os.path.join(path_output, 'Serialized_DataFrames')

path_descriptives = os.path.join(path_output, 'Sample_descriptives')

path_LDA_output = os.path.join(path_output, 'LDA_Biterm')

for folder in [path_output, path_df_pickle, path_descriptives, path_LDA_output]  :    
    if not os.path.exists(folder):
            os.makedirs(folder)  
            
            
# SET KEY VARIABLES

year = 2019


# IMPORT GENERAL PACKAGES
        
import zipfile as zf
import csv # check if used
import pickle 

import pandas as pd
import numpy as np
import re
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.ticker import FormatStrFormatter
from matplotlib import ticker # scientific notation
from matplotlib.ticker import PercentFormatter
import matplotlib.colors as colors
import matplotlib.cm as cmx
plt.style.use("seaborn-v0_8")





