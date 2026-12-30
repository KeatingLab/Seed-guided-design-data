import pandas as pd
import numpy as np
import subprocess as sb
import sys

name = sys.argv[1]
the_path = sys.argv[2]
full_path = f"{the_path}/{name}"

rla_data = pd.read_csv(full_path + "/" + name + "_rla_scores.csv")
rla_scores = rla_data['RLA']
top25 = np.percentile(rla_scores, 75)
#top25=rla_scores

for bb, score in zip(rla_data['models'], rla_data['RLA']):
    if score > top25:
        # Uncomment these lines if you need to move or copy files
        print("mv " + bb + ".pdb " + name + "/rla_filtered/")
        sb.run("cp " + bb + ".pdb " + full_path + "/rla_filtered/", shell=True)
        pass  # This line ensures the block is syntactically complete

        # print("mv " + bb + ".pdb " + name + "/rla_filtered/")
        # sb.run("cp " + bb + ".pdb " + name + "/rla_bb_1/", shell=True)

