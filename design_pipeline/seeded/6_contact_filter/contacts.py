# contacts helper functions
from Bio.PDB import *    
import glob
import subprocess as sb

# helper functions from Lindsey

def get_residues(structure, i):
    """
    Returns the residues of the i-th chain in the structure.
    """
    model = list(structure.get_models())[0]
    chains = list(model.get_chains())[i]
    return list(chains.get_residues())


def get_residues_id(structure, chain_id):
    """
    Returns the residues of chain_id chain in the structure.
    """
    model = list(structure.get_models())[0]
    chain = model[chain_id]
    return list(chain.get_residues())

def find_interface_residues(struct, peptide_chain=0, protein_chain=1, cutoff=6):
    """
    Returns a list of residue indices that participate in a binding interface
    between the chains in struct. Protein assumed to be 2nd chain,
    peptide assumed to be 1st chain.

    Interaction between two residues is defined as having
    at least one atom `cutoff` distance away from each other (angstroms).

    Could modify this to be atom type specific or something
    (like, if you only care about c-alphas. but if you are using
    backbone-only, then this will be fine.)
    """

    # Find interface residues for predicted structure
    if peptide_chain == 0 and protein_chain == 1:
        peptide_residues = get_residues(struct, 0)
        protein_residues = get_residues(struct, 1)
    else:
        peptide_residues = get_residues_id(struct, peptide_chain)
        protein_residues = get_residues_id(struct, protein_chain)

    prot_interface_residues = set()
    pep_interface_residues = set()

    pairs = []
    for prot_res in protein_residues:
        for pep_res in peptide_residues:
            for prot_atom in prot_res.get_atoms():
                for pep_atom in pep_res.get_atoms():
                    if prot_atom - pep_atom < cutoff:
                        prot_interface_residues.add(prot_res)
                        pep_interface_residues.add(pep_res)

    prot_res_ids = sorted([s.get_full_id()[3][1] for s in prot_interface_residues])
    pep_res_ids = sorted([s.get_full_id()[3][1] for s in pep_interface_residues])

    return pep_res_ids,prot_res_ids

def find_interchain_interactions(struct,
                                 peptide_chain,
                                 protein_chain,
                                 cutoff=6,
                                 ignore_hetatoms=True):
    """
    Returns a DataFrame of specific interactions.

    Interaction between two residues is defined as having
    at least one atom `cutoff` distance away from each other.

    struct: Biopython structure object
    peptide_chain: chain ID
    protein_chain: chain ID
    cutoff: distance cutoff (angstrom)
    ignore_hetatoms: ignore non-canonical amino acid residues
    """

    # Find interface residues for predicted structure
    peptide_residues = get_residues_id(struct, peptide_chain)
    protein_residues = get_residues_id(struct, protein_chain)

    prot_interface_residues = set()
    pep_interface_residues = set()

    pairs = []
    for prot_res in protein_residues:
        if ignore_hetatoms and prot_res.id[0] != ' ':
            continue
        for pep_res in peptide_residues:
            if ignore_hetatoms and pep_res.id[0] != ' ':
                continue
            for prot_atom in prot_res.get_atoms():
                for pep_atom in pep_res.get_atoms():
                    if prot_atom - pep_atom < cutoff:
                        pairs.append(((prot_res.id[1], prot_res.get_resname()),
                                      (pep_res.id[1], pep_res.get_resname())))

    return set(pairs)

def return_prot_contacts(struct, contacts, protfirst = False):
    """
    Return a corrected list of the contacts given that the index for RelE changes when
    RFDiffusion inserts a backbone at the front of the pdb

    assumes protein is the second structure
    """
    prot = get_residues(struct,1)

    start_name= prot[0].get_resname()
    if start_name=='MET':
        start_id = prot[0].get_full_id()[3][1]
    else:
        #raise ValueError("This protein doesn't have a MET start")
        start_id = prot[0].get_full_id()[3][1]

    if protfirst == False:
        new_contacts = [x -1 + start_id for x in contacts] # the adjusted contacts
        #names = [prot[x-1].get_resname() for x in contacts] # the resnames for verification
    else:
        new_contacts = [x +1 - start_id for x in contacts] # the adjusted contacts
        #names = [prot[x+1].get_resname() for x in contacts] # the resnames for verification
    return new_contacts#,names
