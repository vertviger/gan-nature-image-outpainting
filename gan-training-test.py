import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader 

# method to mask the baseline images, returns originals, cropped and mask
def create_outpaint_batch(
        original_images: torch.Tensor, 
        area_ratio: float = 0.75,
        device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_images = original_images.to(device)
    batch_size, _, image_height, image_width = target_images.shape

    side_scale = area_ratio*0.5
    inner_height = max(1, int(round(image_height * side_scale)))
    inner_width = max(1, int(round(image_width * side_scale)))

    top_row = (image_height - inner_height) // 2
    bottom_row =  inner_height + top_row
    left_col = (image_width - inner_width) // 2
    right_col = inner_width + left_col

    binary_masks = torch.zeros(
        (batch_size, 1, image_height, image_width),
        dtype = target_images.dtype, 
        device=device
        )
    binary_masks[:, :, top_row:bottom_row, left_col:right_col] = 1.0

    masked_images = torch.where(
        binary_masks > 0.5, 
        target_images, 
        torch.full_like(target_images, -1.0)
    )
    return target_images, masked_images, binary_masks

def tensor_display_image(tensor_to_convert: torch.Tensor) -> torch.Tensor:
    return ((tensor_to_convert.detach().cpu() + 1.0)*0.5).clamp(0, 1)

def save_outpaint_grid(
        generator: nn.Module,
        sample_images: torch.Tensor,
        noise_vectors: list[torch.Tensor],
        area_ratio: float, 
        device: torch.device, 
        save_path: str, 
        title: str,
):
    generator.eval()
    target_images, masked_images, masks = create_outpaint_batch(sample_images, area_ratio = area_ratio, device=device) 
    rows_to_plot = [masked_images]
    row_labels = [f"Masked Input ({int(area_ratio * 100)}% center)"]

    with torch.no_grad():
        for noise_index, noise_vec in enumerate(noise_vectors):
            completed_batch = generator(masked_images, masks, noise_vec)
            rows_to_plot.append(completed_batch)
            row_labels.append(f"Generated (noise n{noise_index+1})")

    rows_to_plot.append(target_images)
    row_labels.append("Original")

    num_samples = target_images.size(0)
    num_rows = len(rows_to_plot)

    figure, axes = plt.subplots(num_rows, num_samples, figsize = (2.6 * num_samples, 2.6 * num_rows))
    if num_samples == 1:
        axes = axes.reshape(num_rows, 1)

    for row_idx, batch_tensor in enumerate(rows_to_plot):
        for col_idx in enumerate(num_samples):
            img_display = tensor_display_image(batch_tensor[col_idx])
            axes[row_idx, col_idx].imshow(img_display.permute(1, 2, 0).numpy())
            if col_idx == 0:
                axes[row_idx, col_idx].set_ylabel(row_labels[row_idx], fontsize = 9)
            axes[row_idx, col_idx].set_xticks([])
            axes[row_idx, col_idx].set_yticks([])
    
    plt.suptitle(title, fontsize = 11)
    plt.tight_layout()
    plt.savefig(save_path, dpi = 150)
    plt.close(figure)

def compute_outpaint_metrics(
        generator: nn.Module, 
        data_loader: DataLoader,
        noise_dimension: int,
        area_ratio: float, 
        device: torch.device
        ) -> dict[str, float]:
    generator.eval()
    total_border_l1 = 0.0
    total_border_pixels = 0
    total_diversity_l1 = 0.0
    num_batches = 0

    with torch.no_grad():
        for images, _labels in data_loader:
            target_images, masked_images, binary_masks = create_outpaint_batch(
                images, area_ratio=area_ratio, device=device
            )
            batch_size = target_images.size(0)
            missing_mask = 1.0 - binary_masks

            noise_a = torch.randn(batch_size, noise_dimension, device=device)
            noise_b = torch.randn(batch_size, noise_dimension, device=device)

            output_a = generator(masked_images, binary_masks, noise_a)
            output_b = generator(masked_images, binary_masks, noise_b)
            
            border_diff = (output_a - target_images).abs() * missing_mask
            total_border_l1 += border_diff.sum().item()
            total_border_pixels = (missing_mask.sum().item()*3)

            diversity_diff = (output_a - output_b).abs() * missing_mask
            mean_batch_diversity = diversity_diff.sum().item() / (
                missing_mask.sum().item() * 3 + 1e-8
            )
            total_border_l1 += mean_batch_diversity
            num_batches += 1

        return {
            "border_l1_error": total_border_l1 / max(total_border_pixels, 1),
            "noise_diversity_l1": total_diversity_l1 / max(num_batches, 1),
        }
