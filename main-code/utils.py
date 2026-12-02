"""Graph batching, fixed random partition, and the CaReOR GCN factory."""
import dgl
import torch
import torch.nn.functional as F


def split_dataset(args, dataset):
    from dgllife.utils import RandomSplitter
    if args["split"] != "random":
        raise ValueError("Chemical-cluster partitions are loaded from the fixed manifest")
    train_ratio, val_ratio, test_ratio = map(float, args["split_ratio"].split(","))
    return RandomSplitter.train_val_test_split(
        dataset, frac_train=train_ratio, frac_val=val_ratio,
        frac_test=test_ratio, random_state=42)


def collate_molgraphs(data):
    if len(data[0]) == 3:
        smiles, graphs, labels = map(list, zip(*data))
        masks = None
    else:
        smiles, graphs, labels, masks = map(list, zip(*data))
    bg = dgl.batch(graphs)
    bg.set_n_initializer(dgl.init.zero_initializer)
    bg.set_e_initializer(dgl.init.zero_initializer)
    labels = torch.stack(labels, dim=0)
    masks = torch.ones(labels.shape) if masks is None else torch.stack(masks, dim=0)
    return smiles, bg, labels, masks


def load_model(exp_configure):
    if exp_configure["model"] != "GCN":
        raise ValueError("The current CaReOR backbone uses GCN")
    from dgllife.model import GCNPredictor
    model = GCNPredictor(
                in_feats=exp_configure['in_node_feats'],
                hidden_feats=[exp_configure['gnn_hidden_feats']] * exp_configure['num_gnn_layers'],
                activation=[F.relu] * exp_configure['num_gnn_layers'],
                residual=[exp_configure['residual']] * exp_configure['num_gnn_layers'],
                batchnorm=[exp_configure['batchnorm']] * exp_configure['num_gnn_layers'],
                dropout=[exp_configure['dropout']] * exp_configure['num_gnn_layers'],
                predictor_hidden_feats=exp_configure['predictor_hidden_feats'],
                predictor_dropout=exp_configure['dropout'],
                n_tasks=exp_configure['n_tasks'])
    return model
