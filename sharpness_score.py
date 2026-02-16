import os
import pandas as pd

from autrainer.core.utils import Timer, set_device
from omegaconf import DictConfig
import torch
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from aucurriculum.curricula.scoring import AbstractScore


class SharpnessScore(AbstractScore):
    """Per-sample sharpness scoring based on parameter-space loss landscape
    probes. This implements the same idea as in the example notebook
    `_dev01.ipynb`: for each sample we build two random directions, normalize
    them per-filter to match the parameter norms, sweep alpha/beta on a grid
    and compute the increase in loss in the neighbourhood. The score for a
    sample is defined as max(loss_grid) - loss_center (higher means sharper).

    Notes:
        - Uses batched inference: for each (alpha, beta) grid point, the model
          parameters are set once and inference is run over the entire dataset
          in batches. This is O(grid_size^2) batched passes instead of
          O(N * grid_size^2) single-sample passes.
        - Defaults match the notebook but can be configured via the scoring
          config (grid_size, alpha_range, beta_range, batch_size).
    """

    def __init__(
        self,
        output_directory: str,
        results_dir: str,
        experiment_id: str,
        run_name: str,
        stop: str = "best",
        subset: str = "train",
        grid_size: int = 41,
        alpha_range: tuple = (-1.0, 1.0),
        beta_range: tuple = (-1.0, 1.0),
        batch_size: int = 32,
        num_workers: int = 4,
        number_of_rand_directions: int = 1,
    ) -> None:
        super().__init__(
            output_directory=output_directory,
            results_dir=results_dir,
            experiment_id=experiment_id,
            run_name=run_name,
            stop=stop,
            subset=subset,
            reverse_score=False,  # higher sharpness -> harder
        )
        self.grid_size = grid_size
        self.alpha_range = alpha_range
        self.beta_range = beta_range
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.number_of_rand_directions = number_of_rand_directions

    def run(self, config: DictConfig, run_config: DictConfig, run_name: str) -> None:
        run_name, full_run_name = self.split_run_name(run_name)
        run_path = os.path.join(self.output_directory, full_run_name)
        data, model = self.prepare_data_and_model(run_config)
        dataset = self.get_dataset_subset(data, self.subset)
        
        device = set_device(config.device)
        
        # Setup DataLoader with optimizations matching autrainer training
        use_cuda = device.type == "cuda"
        pin_memory = use_cuda
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=pin_memory,
            persistent_workers=self.num_workers > 0,
        )
        self.load_model_checkpoint(model, run_name)

        # criterion with reduction='none' to get per-sample losses
        criterion = torch.nn.CrossEntropyLoss(reduction='none')

        # Collect labels once (need to iterate to get them)
        labels = []
        for _, y, _ in DataLoader(dataset, batch_size=self.batch_size, shuffle=False):
            labels.extend(y.cpu().numpy().tolist())
        labels = np.array(labels, dtype=np.int64)
        num_samples = len(labels)

        # Store per-point losses for all random directions
        # all_pt_losses[direction_idx][pt_str] = np.array of shape (num_samples,)
        all_pt_losses = []

        # Loop over multiple random directions with progress bar
        direction_pbar = tqdm(
            range(self.number_of_rand_directions),
            desc="Random directions",
            disable=not config.get("progress_bar", False)
        )
        for direction_idx in direction_pbar:
            # Use seed = direction_idx + 1 for each random direction (seed=1, 2, 3, ...)
            current_seed = direction_idx + 1
            
            direction_pbar.set_description(
                f"Random directions [{direction_idx + 1}/{self.number_of_rand_directions}] (seed={current_seed})"
            )
            
            # Compute sharpness for this random direction
            pt_losses = self._compute_sharpness_for_direction(
                model, orig_weights=None, loader=loader, device=device, 
                criterion=criterion, config=config, pin_memory=pin_memory,
                seed=current_seed, num_samples=num_samples
            )
            
            all_pt_losses.append(pt_losses)
            
            # Save intermediate results for this seed
            seed_filename = os.path.join(run_path, f"sharpness_seed_{current_seed}.csv")
            self._save_grid_losses(pt_losses, labels, data, seed_filename)
        
        # Now aggregate all directions: average per-point losses across directions
        # Then compute final sharpness score
        aggregated_pt_losses = self._aggregate_grid_losses(all_pt_losses)
        
        # Compute final sharpness scores from aggregated grid losses
        final_scores = self._compute_final_scores(aggregated_pt_losses, num_samples)
        
        # Save final averaged scores
        df = self.create_dataframe(final_scores, labels, data)
        self.save_scores(df, run_path)
    
    def _compute_sharpness_for_direction(
        self, model, orig_weights, loader, device, criterion, config, pin_memory, 
        seed, num_samples
    ):
        """Compute grid point losses for a single random direction.
        
        Returns:
            pt_losses: dict mapping pt_str (e.g., "pt_0_0") to numpy array of losses
        """
        # helpers for direction manipulation
        def normalize_directions_filter(direction, weights, eps=1e-10, ignore_biasbn=True):
            normed = []
            for d, w in zip(direction, weights):
                if d.dim() <= 1:
                    if ignore_biasbn:
                        normed.append(torch.zeros_like(d))
                    else:
                        normed.append(w.clone())
                else:
                    dcopy = d.clone()
                    first_dim = dcopy.size(0)
                    for i in range(first_dim):
                        df = dcopy[i]
                        wf = w[i]
                        denom = df.norm().clamp(min=eps)
                        factor = wf.norm() / denom
                        dcopy[i] = df * factor
                    normed.append(dcopy)
            return normed

        def apply_directions_to_model(m, orig_weights, dx, dy, alpha, beta):
            """Apply perturbation to model parameters. All tensors assumed on same device."""
            for p, w, d_x, d_y in zip(m.parameters(), orig_weights, dx, dy):
                p.data.copy_(w + alpha * d_x + beta * d_y)

        def restore_model_weights(m, orig_weights):
            """Restore original model parameters."""
            for p, w in zip(m.parameters(), orig_weights):
                p.data.copy_(w)

        def compute_all_losses_batched(m, loader, device, criterion, show_progress=False, non_blocking=False):
            """Run batched inference over entire dataset, return per-sample losses as tensor."""
            all_losses = []
            batch_iter = tqdm(
                loader,
                desc="  Batched inference",
                leave=False,
                disable=not show_progress
            )
            for x, y, _ in batch_iter:
                x = x.to(device, non_blocking=non_blocking)
                y = y.to(device, non_blocking=non_blocking)
                out = m(x)
                losses = criterion(out, y)  # per-sample losses
                all_losses.append(losses)
            return torch.cat(all_losses, dim=0)

        # Setup
        model.to(device)
        model.eval()
        
        # Save original weights once - keep on same device as model
        orig_weights = [p.data.clone() for p in model.parameters()]
        
        # Set seed for reproducible random directions
        torch.manual_seed(seed)
        np.random.seed(seed)
        
        # Make random directions and normalize (same for all samples)
        # Keep directions on same device as model for fast parameter updates
        dx = [torch.randn_like(p.data) for p in model.parameters()]
        dy = [torch.randn_like(p.data) for p in model.parameters()]
        dx = normalize_directions_filter(dx, orig_weights)
        dy = normalize_directions_filter(dy, orig_weights)

        # Create grid - but only use edge points + center for efficiency
        alphas = np.linspace(self.alpha_range[0], self.alpha_range[1], self.grid_size)
        betas = np.linspace(self.beta_range[0], self.beta_range[1], self.grid_size)
        
        # Find center indices (alpha=0, beta=0)
        a0 = np.argmin(np.abs(alphas))
        b0 = np.argmin(np.abs(betas))
        
        # Build list of (i, j) grid points to evaluate: center + edges only
        # Edge points are: top row, bottom row, left column, right column
        grid_points = set()
        
        # Center point
        grid_points.add((a0, b0))
        
        # Top edge (i=0, all j)
        for j in range(len(betas)):
            grid_points.add((0, j))
        
        # Bottom edge (i=last, all j)
        for j in range(len(betas)):
            grid_points.add((len(alphas) - 1, j))
        
        # Left edge (all i, j=0)
        for i in range(len(alphas)):
            grid_points.add((i, 0))
        
        # Right edge (all i, j=last)
        for i in range(len(alphas)):
            grid_points.add((i, len(betas) - 1))
        
        grid_points = list(grid_points)
        
        # Store losses only for evaluated points: dict[(i,j)] -> losses tensor (on device)
        loss_dict = {}

        # Batched evaluation: for each (alpha, beta) edge/center point
        total_grid_points = len(grid_points)
        show_progress = config.get("progress_bar", False)
        non_blocking = pin_memory  # Use non_blocking when pin_memory is enabled
        progress_bar = tqdm(
            total=total_grid_points,
            desc=f"Sharpness scoring (edge+center, {total_grid_points} points)",
            disable=not show_progress
        )
        
        with torch.no_grad():
            for i, j in grid_points:
                a, b = alphas[i], betas[j]
                
                # Set model params for this (alpha, beta)
                apply_directions_to_model(model, orig_weights, dx, dy, float(a), float(b))
                
                # Compute losses for ALL samples at this grid point
                all_losses = compute_all_losses_batched(
                    model, loader, device, criterion,
                    show_progress=show_progress,
                    non_blocking=non_blocking
                )
                
                loss_dict[(i, j)] = all_losses  # Keep as tensor on device
                
                progress_bar.update(1)
        
        progress_bar.close()
        
        # Restore original weights
        restore_model_weights(model, orig_weights)

        # Convert loss_dict to point-based format: pt_str -> numpy array
        pt_losses = {}
        for (i, j), loss_tensor in loss_dict.items():
            pt_str = f"pt_{i}_{j}"
            pt_losses[pt_str] = loss_tensor.cpu().numpy()
        
        return pt_losses
    
    def _save_grid_losses(self, pt_losses, labels, data, filename):
        """Save per-point losses as CSV with columns: index, label, pt_0_0, pt_0_1, ..."""
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Create index array (0 to num_samples-1)
        num_samples = len(labels)
        indices = np.arange(num_samples)
        
        # Build dataframe
        df_dict = {
            'index': indices,
            'label': labels,
        }
        
        # Add each grid point as a column
        for pt_str in sorted(pt_losses.keys()):
            df_dict[pt_str] = pt_losses[pt_str]
        
        df = pd.DataFrame(df_dict)
        df.to_csv(filename, index=False)
        print(f"  Saved grid losses to {filename}")
    
    def _aggregate_grid_losses(self, all_pt_losses):
        """Average grid point losses across all random directions.
        
        Args:
            all_pt_losses: List of dicts, each dict maps pt_str -> numpy array
        
        Returns:
            aggregated_pt_losses: dict mapping pt_str -> averaged numpy array
        """
        aggregated = {}
        
        # Get all point names from first direction
        point_names = sorted(all_pt_losses[0].keys())
        
        for pt_str in point_names:
            # Stack losses from all directions
            losses_list = [pt_losses[pt_str] for pt_losses in all_pt_losses]
            stacked = np.stack(losses_list, axis=0)  # shape: (num_directions, num_samples)
            
            # Average across directions
            aggregated[pt_str] = stacked.mean(axis=0)  # shape: (num_samples,)
        
        return aggregated
    
    def _compute_final_scores(self, aggregated_pt_losses, num_samples):
        """Compute final sharpness scores from aggregated grid losses.
        
        Args:
            aggregated_pt_losses: dict mapping pt_str -> numpy array of shape (num_samples,)
            num_samples: number of samples
        
        Returns:
            scores: numpy array of shape (num_samples,) with final sharpness scores
        """
        # Find center point (pt_X_Y where X and Y have minimum absolute values)
        point_names = sorted(aggregated_pt_losses.keys())
        
        # Extract indices from point names
        indices = []
        for pt_str in point_names:
            parts = pt_str.split('_')
            i, j = int(parts[1]), int(parts[2])
            indices.append((i, j))
        
        # Find center (minimum absolute values)
        center_pt = min(indices, key=lambda x: abs(x[0]) + abs(x[1]))
        center_pt_str = f"pt_{center_pt[0]}_{center_pt[1]}"
        loss_center = aggregated_pt_losses[center_pt_str]
        
        # Find max loss for each sample across all non-center points
        edge_points = [pt for pt in point_names if pt != center_pt_str]
        all_edge_losses = np.stack([aggregated_pt_losses[pt] for pt in edge_points], axis=1)
        loss_max = all_edge_losses.max(axis=1)
        
        # Sharpness score per sample
        scores = ((loss_max - loss_center) / (1 + loss_center) * 100.0).astype(np.float32)
        
        return scores