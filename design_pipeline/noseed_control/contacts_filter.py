# python script to filter backbones

import pandas as pd
import numpy as np
import subprocess as sb
import sys 
from Bio.PDB import *    
import glob
from tqdm import tqdm

from contacts import *

#name = sys.argv[1]

#name = "rele_HSs_1"
path_name = "/path/to/workdir/batch_1/20251028_4/rele_binder_design/RFD_control"

contact_data_1= {'backbone':[],'#_of_contacts':[],'contacts':[]}

print('script starting')


# # compute contacts
parser = PDBParser(QUIET=True)

pdb_files = glob.glob(path_name+"/structs/*.pdb")

for backbone in tqdm(pdb_files, desc="Processing backbones"):
    #print(backbone)
    backbone_name = backbone.rsplit("/")[11].rsplit(".")[0]
    
    # find interface residues
    struct = parser.get_structure('structure1', backbone)
    interface_residues = find_interface_residues(struct, cutoff=4)
    target_contacts = set(interface_residues[1]) # target contact resids
    new_contacts = return_prot_contacts(struct, target_contacts, protfirst=True) # reindexed target contacts so they can be compared later

    contact_data_1['backbone'].append(backbone_name)
    contact_data_1['#_of_contacts'].append(len(target_contacts))
    contact_data_1['contacts'].append(new_contacts)

dataframe_1 = pd.DataFrame(contact_data_1)
dataframe_1.to_csv(path_name+"/"+"_contacts.csv")

dataframe_1= pd.read_csv(path_name+"/"+backbone.rsplit("/")[6]+backbone.rsplit("/")[7]+"_contacts.csv")
# get top 25 percentile
top25 = np.percentile(dataframe['#_of_contacts'], 75)
print(top25)

#copy over top 25 percentile
for bb, score in zip(dataframe_1['backbone'], dataframe['#_of_contacts']):
    print(bb)
    if score > top25:
        print("cp "+path_name+"/structs/"+bb+".pdb ./"+path_name+"/contacts/")
        #sb.run("cp ./"+path_name+"/rla_filtered/"+bb+".pdb ./"+path_name+"/contacts/", shell=True)

