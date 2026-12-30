# python script to filter backbones

import pandas as pd
import numpy as np
import subprocess as sb
import sys 
from Bio.PDB import *    
import glob

from contacts import *

name = sys.argv[1]

#name = "rele_HSs_1"
path_name = "SwanSeeds_binder_design/"+name

contact_data= {'backbone':[],'#_of_contacts':[],'contacts':[]}

print('script starting')

# # compute contacts
parser = PDBParser(QUIET=True)
for backbone in glob.glob("./"+path_name+"/structs/*.pdb"):
    print(backbone)
    backbone_name = backbone.rsplit("/")[4].rsplit(".")[0]
    
    # find interface residues
    struct = parser.get_structure('structure1', backbone)
    interface_residues = find_interface_residues(struct, cutoff=5)
    target_contacts = set(interface_residues[1]) # target contact resids
    new_contacts = return_prot_contacts(struct, target_contacts, protfirst=True) # reindexed target contacts so they can be compared later

    contact_data['backbone'].append(backbone_name)
    contact_data['#_of_contacts'].append(len(target_contacts))
    contact_data['contacts'].append(new_contacts)

dataframe = pd.DataFrame(contact_data)
dataframe.to_csv("./"+path_name+"/"+name+"_contacts_noRLAfilter.csv")

dataframe= pd.read_csv("./"+path_name+"/"+name+"_contacts_noRLAfilter.csv")
# get top 25 percentile
top25 = np.percentile(dataframe['#_of_contacts'], 75)
print(top25)

#copy over top 25 percentile
for bb, score in zip(dataframe['backbone'], dataframe['#_of_contacts']):
    print(bb)
    if score > top25:
        print("cp ./"+path_name+"/structs/"+bb+".pdb ./"+path_name+"/contacts/")
        #sb.run("cp ./"+path_name+"/rla_filtered/"+bb+".pdb ./"+path_name+"/contacts/", shell=True)
