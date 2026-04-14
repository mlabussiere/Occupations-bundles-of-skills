## **Replication code for the paper "Are occupations ``bundles of skills''? Identifying latent skill profiles in the labor market using topic modeling"**

### General Information
This repository contains replication code for the paper ["Are occupations ``bundles of skills''? Identifying latent skill profiles in the labor market using topic modeling"](https://sociologicalscience.com/articles-v13-13-362/) published in *Sociological Science* (doi 10.15195/v13.a16).
The code is released under the MIT License to facilitate reuse and reproducibility.

#### Conda Environment Setup
The code uses a conda environment specified in the environment.yml file. To recreate this environment in conda, use:
```bash
conda env create --file environment.yml
```
See the official conda documentation for details: [Creating an environment from an environment.yml file](https://docs.conda.io/projects/conda/en/latest/user-guide/tasks/manage-environments.html#create-env-from-file)

#### Data
This paper uses proprietary data from [Lighcast](https://lightcast.io/), formerly known as Burning Glass Technology. If you own this data and want to replicate the analysis, you can specify the path to the data in ```SCR0_initialization.py```. 

```python
path_BGTdata = os.path.realpath(os.path.join(os.path.dirname(__file__), ...))
```
The ONS employment figures from the Annual Population Survey (APS), which were used for the stratified sampling, are publicly available (see query on [NOMISWEB](https://www.nomisweb.co.uk/query/construct/summary.asp?mode=construct&version=0&dataset=168)) and can be found in the folder ```Other_data```.

#### Running the Code
The code was developed using the Spyder IDE in Python. To ensure that relative paths based on ```__file__``` are set correctly, the script ```SCR0_initialization.py``` should be executed using ```Run > Run``` or by pressing ```F5``` within Spyder.
To generate all tables and figures, run the scripts in order, from SCR0 to SCR5. This will automatically create the required output folders and subfolders as needed.

#### Computation Time
Some parts of the code are computationally intensive. These sections are usually preceded by 
```pyhton
with keep.running():
```
from the [wakepy](https://pypi.org/project/wakepy/) package, which helps keep the CPU awake during long computations.



### Figure and Table Generation
To locate the code used to produce a specific figure or table, please refer to the index below, which maps each figure or table to its corresponding script.

#### **Figures and Tables in manuscript** 
_(prefix M in output folder)_


|     Figure         |     Location in code                                 |
|--------------------|------------------------------------------------------|
|     1              |     Illustration                                     |
|     2              |     Illustration                                     |
|     3              |     SCR3 (FCT_LDA_BITERM topics_descriptive_stat)    |
|     4              |     SCR4                                             |
|     5 (A and B)    |     SCR4                                             |
|     6 (A and B)    |     SCR4                                             |

|     Table    | Location in code     |
|--------------|----------------------|
|     1        |     SCR1 and SCR2    |
|     2        |     Illustration     |
|     3        |     Illustration     |
|     4        |     SCR3             |
|     5        |     SCR3             |
|     6        |     SCR3             |
|     7        |     SCR5             |


#### **Figures and Tables in Supplementary Materials** 
_(prefix S in output folder)_

|     Figure    |     Location in code                                 |
|---------------|------------------------------------------------------|
|     S1        |     SCR1                                             |
|     S2        |     SCR1                                             |
|     S3        |     SCR2                                             |
|     S4        |     SCR2                                             |
|     S5        |     SCR5                                             |
|     S6        |     SCR5                                             |
|     S7        |     SCR3                                             |
|     S8        |     SCR3                                             |
|     S9        |     SCR4                                             |
|     S10       |     SCR4                                             |
|     S11       |     = Figure 6B in Manuscript                        |
|     S12       |     SCR4                                             |
|     S13       |     SCR3 (FCT_LDA_BITERM topics_descriptive_stat)    |
|     S14       |     SCR3 (FCT_LDA_BITERM topics_descriptive_stat)    |
|     S15       |     SCR3 (FCT_LDA_BITERM topics_descriptive_stat)    |
|     S16       |     SCR3 (FCT_LDA_BITERM topics_descriptive_stat)    |
|     S17       |     SCR3 (FCT_LDA_BITERM topics_descriptive_stat)    |
|     S18       |     SCR4                                             |
|     S19       |     Check_number_topics_reg                          |
|     S20       |     Check_number_topics_reg                          |

**Table**
|     Table    |     Location in code                                                                    |
|---------------|----------------------------------------------------------------------------------------|
|     S1        |     Check_wage_info                                                                    |
|     S2        |     Check_wage_info                                                                    |
|     S3        |     SCR3                                                                               |
|     S4        |     SCR5                                                                               |
|     S5        |     SCR5                                                                               |
|     S6        |     SCR5                                                                               |
|     S7        |     SCR5                                                                               |
|     S8        |     SCR5                                                                               |
|     S9        |     SCR5                                                                               |
|     S10       |     Check_omission_bias (python dictionaries dic_nbr_jobads and dic_nbr_jobads_per)    |
|     S11       |     Check_omission_bias (python dictionary dic_skills_stats)                           |
|     S12       |     Check_omission_bias (python dictionary dic_top20_skills)                           |
|     S13       |     Check_omission_bias (python dictionary dic_top20_skills)                           |
|     S14       |     Check_reg_controls  (python dictionary general_attrib) 	                         |
|     S15       |     Check_reg_controls                                                                 |
|     S16       |     Check_out_of_sample                                                                |
