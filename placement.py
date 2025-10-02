

import torch
import torch.nn.functional as F
import torch.optim as optim
from enum import IntEnum


# ============================================================
# ENUMS for tensor feature indexing
# ============================================================

class CellFeatureIdx(IntEnum):
    AREA = 0
    NUM_PINS = 1
    X = 2
    Y = 3
    WIDTH = 4
    HEIGHT = 5


class PinFeatureIdx(IntEnum):
    CELL_IDX = 0
    PIN_X = 1
    PIN_Y = 2
    X = 3
    Y = 4
    WIDTH = 5
    HEIGHT = 6


# ============================================================
# GENERATE SYNTHETIC NETLIST
# ============================================================

def generate_placement_input(num_macros, num_std_cells):
    """Generate synthetic placement input data."""
    MIN_MACRO_AREA = 100.0
    MAX_MACRO_AREA = 10000.0
    STANDARD_CELL_AREAS = [1.0, 2.0, 3.0]
    STANDARD_CELL_HEIGHT = 1.0
    MIN_STANDARD_CELL_PINS = 3
    MAX_STANDARD_CELL_PINS = 6

    total_cells = num_macros + num_std_cells

    # Macros: random area, square-shaped
    macro_areas = (
        torch.rand(num_macros) * (MAX_MACRO_AREA - MIN_MACRO_AREA) + MIN_MACRO_AREA
    )
    macro_widths = torch.sqrt(macro_areas)
    macro_heights = torch.sqrt(macro_areas)

    # Std cells: fixed height, width = area
    std_cell_areas = torch.tensor(STANDARD_CELL_AREAS)[
        torch.randint(0, len(STANDARD_CELL_AREAS), (num_std_cells,))
    ]
    std_cell_widths = std_cell_areas / STANDARD_CELL_HEIGHT
    std_cell_heights = torch.full((num_std_cells,), STANDARD_CELL_HEIGHT)

    # Combine
    areas = torch.cat([macro_areas, std_cell_areas])
    widths = torch.cat([macro_widths, std_cell_widths])
    heights = torch.cat([macro_heights, std_cell_heights])

    # Pins
    num_pins_per_cell = torch.zeros(total_cells, dtype=torch.int)
    for i in range(num_macros):
        sqrt_area = int(torch.sqrt(macro_areas[i]).item())
        num_pins_per_cell[i] = torch.randint(sqrt_area, 2 * sqrt_area + 1, (1,)).item()
    num_pins_per_cell[num_macros:] = torch.randint(
        MIN_STANDARD_CELL_PINS, MAX_STANDARD_CELL_PINS + 1, (num_std_cells,)
    )

    cell_features = torch.zeros(total_cells, 6)
    cell_features[:, CellFeatureIdx.AREA] = areas
    cell_features[:, CellFeatureIdx.NUM_PINS] = num_pins_per_cell.float()
    cell_features[:, CellFeatureIdx.X] = 0.0
    cell_features[:, CellFeatureIdx.Y] = 0.0
    cell_features[:, CellFeatureIdx.WIDTH] = widths
    cell_features[:, CellFeatureIdx.HEIGHT] = heights

    total_pins = num_pins_per_cell.sum().item()
    pin_features = torch.zeros(total_pins, 7)
    PIN_SIZE = 0.1

    pin_idx = 0
    for cell_idx in range(total_cells):
        n_pins = num_pins_per_cell[cell_idx].item()
        w = widths[cell_idx].item()
        h = heights[cell_idx].item()
        margin = PIN_SIZE / 2
        if w > 2 * margin and h > 2 * margin:
            pin_x = torch.rand(n_pins) * (w - 2 * margin) + margin
            pin_y = torch.rand(n_pins) * (h - 2 * margin) + margin
        else:
            pin_x = torch.full((n_pins,), w / 2)
            pin_y = torch.full((n_pins,), h / 2)

        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.CELL_IDX] = cell_idx
        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.PIN_X] = pin_x
        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.PIN_Y] = pin_y
        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.X] = pin_x
        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.Y] = pin_y
        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.WIDTH] = PIN_SIZE
        pin_features[pin_idx: pin_idx + n_pins, PinFeatureIdx.HEIGHT] = PIN_SIZE
        pin_idx += n_pins

    # Random edges
    edge_list = []
    adjacency = [set() for _ in range(total_pins)]
    for p in range(total_pins):
        num_connections = torch.randint(1, 4, (1,)).item()
        for _ in range(num_connections):
            q = torch.randint(0, total_pins, (1,)).item()
            if q == p or q in adjacency[p]:
                continue
            if p < q:
                edge_list.append([p, q])
            else:
                edge_list.append([q, p])
            adjacency[p].add(q)
            adjacency[q].add(p)

    if edge_list:
        edge_list = torch.tensor(edge_list, dtype=torch.long)
        edge_list = torch.unique(edge_list, dim=0)
    else:
        edge_list = torch.zeros((0, 2), dtype=torch.long)

    return cell_features, pin_features, edge_list


# ============================================================
# LOSS FUNCTIONS
# ============================================================

def wirelength_attraction_loss(cell_features, pin_features, edge_list):
    """Differentiable total wirelength loss (Manhattan distance)."""
    if edge_list.shape[0] == 0:
        return torch.tensor(0.0, requires_grad=True)

    cell_positions = cell_features[:, 2:4]
    cell_indices = pin_features[:, PinFeatureIdx.CELL_IDX].long()

    pin_x = cell_positions[cell_indices, 0] + pin_features[:, PinFeatureIdx.PIN_X]
    pin_y = cell_positions[cell_indices, 1] + pin_features[:, PinFeatureIdx.PIN_Y]

    src, tgt = edge_list[:, 0].long(), edge_list[:, 1].long()
    dx = (pin_x[src] - pin_x[tgt]).abs()
    dy = (pin_y[src] - pin_y[tgt]).abs()

    alpha = 0.1
    smooth_manhattan = alpha * torch.logsumexp(torch.stack([dx / alpha, dy / alpha]), dim=0)

    return smooth_manhattan.mean()


def overlap_repulsion_loss(cell_features):
    """Differentiable overlap loss penalizing overlapping area."""
    N = cell_features.shape[0]
    if N <= 1:
        return torch.tensor(0.0, device=cell_features.device)

    x = cell_features[:, CellFeatureIdx.X]
    y = cell_features[:, CellFeatureIdx.Y]
    w = cell_features[:, CellFeatureIdx.WIDTH]
    h = cell_features[:, CellFeatureIdx.HEIGHT]

    dx = x.unsqueeze(0) - x.unsqueeze(1)
    dy = y.unsqueeze(0) - y.unsqueeze(1)

    min_sep_x = (w.unsqueeze(0) + w.unsqueeze(1)) / 2.0
    min_sep_y = (h.unsqueeze(0) + h.unsqueeze(1)) / 2.0

    overlap_x = F.relu(min_sep_x - dx.abs())
    overlap_y = F.relu(min_sep_y - dy.abs())
    overlap_area = overlap_x * overlap_y

    mask = torch.triu(torch.ones_like(overlap_area), diagonal=1)
    overlap_area = overlap_area * mask

    num_pairs = N * (N - 1) / 2
    return overlap_area.sum() / (num_pairs + 1e-6)


# ============================================================
# TRAINING LOOP
# ============================================================

def train_placement(
    cell_features,
    pin_features,
    edge_list,
    num_epochs=1000,
    lr=0.01,
    lambda_wirelength=1.0,
    lambda_overlap=10.0,
    verbose=True,
):
    """Run gradient descent to optimize placement."""
    cell_features = cell_features.clone()
    initial_cell_features = cell_features.clone()

    cell_positions = cell_features[:, 2:4].clone().detach()
    cell_positions.requires_grad_(True)

    optimizer = optim.Adam([cell_positions], lr=lr)

    for epoch in range(num_epochs):
        optimizer.zero_grad()
        current_features = cell_features.clone()
        current_features[:, 2:4] = cell_positions

        wl_loss = wirelength_attraction_loss(current_features, pin_features, edge_list)
        ov_loss = overlap_repulsion_loss(current_features)
        total_loss = lambda_wirelength * wl_loss + lambda_overlap * ov_loss

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_([cell_positions], max_norm=5.0)
        optimizer.step()

        if verbose and epoch % 200 == 0:
            print(f"Epoch {epoch}: Total {total_loss.item():.4f}, WL {wl_loss.item():.4f}, OV {ov_loss.item():.4f}")

    final_features = cell_features.clone()
    final_features[:, 2:4] = cell_positions.detach()

    return {
        "final_cell_features": final_features,
        "initial_cell_features": initial_cell_features,
    }


# ============================================================
# TEST-SUITE METRICS
# ============================================================

def calculate_normalized_metrics(cell_features, pin_features, edge_list):
    """Compute normalized overlap & wirelength metrics (for test harness)."""
    N = cell_features.shape[0]
    x = cell_features[:, CellFeatureIdx.X].detach().numpy()
    y = cell_features[:, CellFeatureIdx.Y].detach().numpy()
    w = cell_features[:, CellFeatureIdx.WIDTH].detach().numpy()
    h = cell_features[:, CellFeatureIdx.HEIGHT].detach().numpy()

    # Count overlaps
    cells_with_overlaps = set()
    for i in range(N):
        for j in range(i + 1, N):
            dx = abs(x[i] - x[j])
            dy = abs(y[i] - y[j])
            min_sep_x = (w[i] + w[j]) / 2
            min_sep_y = (h[i] + h[j]) / 2
            if dx < min_sep_x and dy < min_sep_y:
                cells_with_overlaps.add(i)
                cells_with_overlaps.add(j)

    num_cells_with_overlaps = len(cells_with_overlaps)
    overlap_ratio = num_cells_with_overlaps / N if N > 0 else 0.0

    if edge_list.shape[0] == 0:
        normalized_wl = 0.0
        num_nets = 0
    else:
        wl_loss = wirelength_attraction_loss(cell_features, pin_features, edge_list)
        total_wirelength = wl_loss.item() * edge_list.shape[0]
        total_area = cell_features[:, CellFeatureIdx.AREA].sum().item()
        num_nets = edge_list.shape[0]
        normalized_wl = (total_wirelength / num_nets) / (total_area ** 0.5) if total_area > 0 else 0.0

    return {
        "overlap_ratio": overlap_ratio,
        "normalized_wl": normalized_wl,
        "num_cells_with_overlaps": num_cells_with_overlaps,
        "total_cells": N,
        "num_nets": num_nets,
    }
