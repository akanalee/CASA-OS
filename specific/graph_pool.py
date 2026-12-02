"""Graph pooling of the source-specific DRL scheduler."""

import torch


def g_pool_cal(graph_pool_type, batch_size, n_nodes, device):
    if graph_pool_type == "average":
        elem = torch.full(
            size=(batch_size[0] * n_nodes, 1),
            fill_value=1 / n_nodes,
            dtype=torch.float32,
            device=device,
        ).view(-1)
    else:
        elem = torch.full(
            size=(batch_size[0] * n_nodes, 1), fill_value=1, dtype=torch.float32, device=device
        ).view(-1)
    idx_0 = torch.arange(start=0, end=batch_size[0], device=device, dtype=torch.long)
    idx_0 = idx_0.repeat(n_nodes, 1).t().reshape((batch_size[0] * n_nodes, 1)).squeeze()
    idx_1 = torch.arange(start=0, end=n_nodes * batch_size[0], device=device, dtype=torch.long)
    idx = torch.stack((idx_0, idx_1))
    graph_pool = torch.sparse_coo_tensor(
        idx, elem, torch.Size([batch_size[0], n_nodes * batch_size[0]]), dtype=torch.float32
    ).to(device)
    return graph_pool
