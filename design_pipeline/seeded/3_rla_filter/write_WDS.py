# script to convert pdbs into wds , readable for RLA
import os
print(os.getenv('CONDA_DEFAULT_ENV'))
import sys
sys.path.insert(0, '/path/to/rla_shared')
print(f"Using Python: {sys.executable}")
from WDS_functions import *
import glob

name = sys.argv[1]
dir_ = "/path/to/workdir/rele_Repeat_jgan/rele_binder_design/"+name+"/backbones/"
parser = PDBParser()
root_pdb = dir_
outputs = []

for i, pdb_file in tqdm.tqdm(enumerate(glob.glob(dir_+"*.pdb")), total=len(glob.glob(dir_+"*.pdb"))):
#for i, pdb_file in tqdm.tqdm(enumerate(os.listdir(dir_)), total=len(os.listdir(dir_))):
    pdb_file = pdb_file.strip()
    pdb_file = os.path.join(dir_, pdb_file)
    out = process_pdb_raw(parser, pdb_file)
    pdb_id = pdb_file.split('.')[0]
    outputs.append((out, pdb_id))
    # os.remove(pdb_filename)

output_dicts = {'train': []} #{'train': [], 'test': [], 'val': []}
for o, pdb_id in tqdm.tqdm(outputs):
    if o is None:
        continue
    output_dicts['train'].append((o, pdb_id))

for k, dataset in output_dicts.items():
    if k == 'train':
        tar_name = "/path/to/rla_shared/wds/rf_"+name+".wds"
        write_dataset(dataset, tar_name)
