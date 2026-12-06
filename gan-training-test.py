import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader 
import os
import time
import torch.nn.functional as func
import torchvision
import torchvision.transforms as transforms

from gan_image_outpainting import OutpaintGenerator, Discriminator

# method to mask the baseline images, returns originals, cropped and mask
def create_outpaint_batch(
        original_images: torch.Tensor, 
        area_ratio: float = 0.75,
        device: torch.device = torch.device("cpu"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    target_images = original_images.to(device)
    batch_size, _, image_height, image_width = target_images.shape

    side_scale = area_ratio**0.5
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
        for col_idx in range(num_samples):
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
            total_border_pixels += (missing_mask.sum().item()*3)

            diversity_diff = (output_a - output_b).abs() * missing_mask
            mean_batch_diversity = diversity_diff.sum().item() / (
                missing_mask.sum().item() * 3 + 1e-8
            )
            total_diversity_l1 += mean_batch_diversity
            num_batches += 1

        return {
            "border_error": total_border_l1 / max(total_border_pixels, 1),
            "noise_diversity": total_diversity_l1 / max(num_batches, 1),
        }

def save_checkpoint(
        checkpoint_path: str, 
        epoch: int, 
        generator: nn.Module, 
        discriminator: nn.Module, 
        generator_optimizer: torch.optim.Optimizer, 
        discriminator_optimizer: torch.optim.Optimizer, 
        beast_val_score: float
):
    checkpoint = {
        "epoch": epoch, 
        "generator_state_dict": generator.state_dict(),
        "discriminator_state_dict": discriminator.state_dict(),
        "generator_optimizer_state_dict": generator_optimizer.state_dict(),
        "discriminator_optimizer_state_dict": discriminator_optimizer.state_dict(),
        "best_val_score": beast_val_score
        }
    torch.save(checkpoint, checkpoint_path)

def load_checkpoint(
    checkpoint_path: str,
    generator: nn.Module, 
    discriminator: nn.Module,
    generator_optimizer: torch.optim.Optimizer | None, 
    discriminator_optimizer: torch.optim.Optimizer | None,
    device: torch.device
) -> tuple[int, float]:
    
    checkpoint_data = torch.load(checkpoint_path, map_location = device)
    generator.load_state_dict(checkpoint_data["generator_state_dict"])
    discriminator.load_state_dict(checkpoint_data["discriminator_state_dict"])

    if generator_optimizer is not None and "generator_optimizer_state_dict" in checkpoint_data:
        generator_optimizer.load_state_dict(checkpoint_data["generator_optimizer_state_dict"])
    if discriminator_optimizer is not None and "discriminator_optimizer_state_dict" in checkpoint_data:
        discriminator_optimizer.load_state_dict(checkpoint_data["discriminator_optimizer_state_dict"])

    start_epoch = checkpoint_data.get("epoch", 0) + 1
    best_val_score = checkpoint_data.get("best_val_score", float("inf"))
    
    return start_epoch, best_val_score

def run_training_loop(
        generator: nn.Module,
        discriminator: nn.Module, 
        generator_optimizer: torch.optim.Optimizer, 
        discriminator_optimizer: torch.optim.Optimizer, 
        train_loader: DataLoader,
        valid_loader: DataLoader,
        showcase_images: torch.Tensor, 
        noise_dimension,
        area_ratio, 
        reconstruction_weight, 
        disc_steps_per_gen_step, 
        total_epochs, 
        start_epoch, 
        best_val_score, 
        checkpoint_path, 
        samples_path,
        device: torch.device
):
    os.makedirs(samples_path, exist_ok = True)
    criterion = nn.BCEWithLogitsLoss()

    sample_batch_size = showcase_images.size(0)
    noise_vectors = [
        torch.randn(sample_batch_size, noise_dimension, device = device)
        for _ in range(2)
    ]

    start_time = time.perf_counter()

    for epoch in range(start_epoch, total_epochs):
        generator.train()
        discriminator.train()

        running_discriminator_loss = 0.0
        running_generator_loss = 0.0
        running_real_prob = 0.0
        running_fake_prob = 0.0
        num_batches = 0

        for raw_images, _labels in train_loader:
            target_images, masked_images, masks = create_outpaint_batch(raw_images, area_ratio=area_ratio, device=device)
            batch_size = target_images.size(0)

            # discriminator makes k iterations each generator iteration 
            for _ in range(disc_steps_per_gen_step):
                discriminator_optimizer.zero_grad()
                real_logits = discriminator(target_images, masks)
                real_targets = torch.ones_like(real_logits)
                real_loss = criterion(real_logits, real_targets)

                noise_vector = torch.randn(batch_size, noise_dimension, device = device)
                with torch.no_grad():
                    fake_images = generator(masked_images, masks, noise_vector)

                fake_logits = discriminator(fake_images.detach(), masks)
                fake_targets = torch.zeros_like(fake_logits)
                fake_loss = criterion(fake_logits, fake_targets)

                discriminator_loss = 0.5 * (real_loss + fake_loss)
                discriminator_loss.backward()
                discriminator_optimizer.step()

            # generator training
            generator_optimizer.zero_grad()

            noise_vector = torch.randn(batch_size, noise_dimension, device = device)
            generated_images = generator(masked_images, masks, noise_vector)

            fool_logits = discriminator(generated_images, masks)
            fool_targets = torch.ones_like(fool_logits)
            loss = criterion(fool_logits, fool_targets)

            missing_mask = 1.0 - masks
            border_loss = (
                (generated_images - target_images).abs() * missing_mask
            ).sum() / (missing_mask.sum() * 3 + 1e-8)

            generator_loss = loss + reconstruction_weight * border_loss
            generator_loss.backward()
            generator_optimizer.step()

            running_discriminator_loss += discriminator_loss.item()
            running_generator_loss += generator_loss.item()
            running_real_prob += torch.sigmoid(real_logits).mean().item()
            running_fake_prob += torch.sigmoid(fake_logits).mean().item()
            num_batches += 1

        avg_d_loss = running_discriminator_loss / max(num_batches, 1)
        avg_g_loss = running_generator_loss / max(num_batches, 1)
        avg_real_prob = running_real_prob / max(num_batches, 1)
        avg_fake_prob = running_fake_prob / max(num_batches, 1)

        valid_metrics = compute_outpaint_metrics( generator, valid_loader, noise_dimension, area_ratio, device)
        valid_border = valid_metrics["border_error"]
        valid_diversity = valid_metrics["noise_diversity"]

        print(
            f"Epoch [{epoch + 1}/{total_epochs}] | "
            f"D_Loss: {avg_d_loss:.4f} | G_Loss: {avg_g_loss:.4f} | "
            f"D(real): {avg_real_prob:.3f} | D(fake): {avg_fake_prob:.3f} | "
            f"Val_Border_L1: {valid_border:.4f} | Diversity: {valid_diversity:.4f}"
        )
        
        if valid_border < best_val_score:
            best_val_score = valid_border
            save_checkpoint(
                checkpoint_path, 
                epoch, 
                generator, 
                discriminator, 
                generator_optimizer, 
                discriminator_optimizer, 
                best_val_score
            ) 
            print(f"Saved new checkpoint (Val_Score: {best_val_score:.4f})")

    elapsed_time = time.perf_counter() - start_time
    print(f"Training completed in {elapsed_time:.2f} seconds.")

if __name__ == "__main__":

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device}")

    img_resolution = 256
    area_ratio = 0.5
    noise_dimension = 0 # varying this as an experiment
    base_feature_channels = 64
    learning_rate = 2e-4
    reconstruction_weight = 20.0
    disc_steps_per_gen_step = 1 # varying this as an experiment 2
    total_epochs = 75
    batch_size = 32
    random_images = True

    dataset_root = "./dataset"
    checkpoint_path = f"outpaint_gan_noise{noise_dimension}_best.pth"
    samples_path = f"./outpatint_samples_noise{noise_dimension}" 

    image_transform = transforms.Compose([
        transforms.Resize((img_resolution, img_resolution)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])

    train_dataset = torchvision.datasets.ImageFolder(os.path.join(dataset_root, "train"), transform = image_transform)
    valid_dataset = torchvision.datasets.ImageFolder(os.path.join(dataset_root, "valid"), transform = image_transform)
    test_dataset = torchvision.datasets.ImageFolder(os.path.join(dataset_root, "test"), transform = image_transform)

    train_loader = DataLoader(train_dataset, batch_size = batch_size, shuffle = True, num_workers = 8, pin_memory = True, persistent_workers = True)
    valid_loader = DataLoader(valid_dataset, batch_size = batch_size, shuffle = False, num_workers = 4, pin_memory = True, persistent_workers = True)
    test_loader = DataLoader(test_dataset, batch_size = batch_size, shuffle = True, num_workers = 1, pin_memory = True)

    generator = OutpaintGenerator(noise_dimension = noise_dimension, base_feature_channels = base_feature_channels).to(device)
    discriminator = Discriminator(input_channels = 4, base_feature_channels = base_feature_channels).to(device)

    generator_optimizer = torch.optim.Adam(generator.parameters(), lr = learning_rate, betas=(0.5, 0.999))
    discriminator_optimizer = torch.optim.Adam(discriminator.parameters(), lr = learning_rate, betas=(0.5, 0.999))

    os.makedirs(samples_path, exist_ok=True)
    if random_images:
        num_showcase = min(6, len(test_dataset))
        random_indices = torch.randperm(len(test_dataset))[:num_showcase].tolist()
        showcase_images = torch.stack([test_dataset[idx][0] for idx in random_indices], dim=0)
    else:
        fixed_showcase_indices = [0, 10, 25, 40, 55, 70]
        valid_showcase_indices = [ index for index in fixed_showcase_indices if index < len(test_dataset)]
        showcase_images = torch.stack([test_dataset[index][0] for index in valid_showcase_indices], dim=0)

    print("Choose mode:")
    print("  Y - Train from scratch")
    print("  N - Performance showcase / test only (no training)")
    print("  C - Continue training from saved checkpoint")
    print("  A - Here for a meme")
    user_choice = input("Select Y, C, or N: ").strip().upper()

    # fresh training
    if user_choice == "Y":
        run_training_loop(
            generator=generator,
            discriminator=discriminator,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            train_loader=train_loader,
            valid_loader=valid_loader,
            showcase_images=showcase_images,
            noise_dimension=noise_dimension,
            area_ratio=area_ratio,
            reconstruction_weight=reconstruction_weight,
            disc_steps_per_gen_step=disc_steps_per_gen_step,
            total_epochs=total_epochs,
            start_epoch=0,
            best_val_score=float("inf"),
            checkpoint_path=checkpoint_path,
            samples_path=samples_path,
            device=device,
        )
        # Reload best weights before final showcase
        load_checkpoint(
            checkpoint_path=checkpoint_path,
            generator=generator,
            discriminator=discriminator,
            generator_optimizer=None,
            discriminator_optimizer=None,
            device=device,
        )

    elif user_choice == "C":
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' not found. Run 'Y' first.")
        resumed_epoch, saved_best_score = load_checkpoint(
            checkpoint_path=checkpoint_path,
            generator=generator,
            discriminator=discriminator,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            device=device,
        )
        print(f"Resuming from epoch {resumed_epoch + 1} (best Val_Border_L1: {saved_best_score:.4f})")
        run_training_loop(
            generator=generator,
            discriminator=discriminator,
            generator_optimizer=generator_optimizer,
            discriminator_optimizer=discriminator_optimizer,
            train_loader=train_loader,
            valid_loader=valid_loader,
            showcase_images=showcase_images,
            noise_dimension=noise_dimension,
            area_ratio=area_ratio,
            reconstruction_weight=reconstruction_weight,
            disc_steps_per_gen_step=disc_steps_per_gen_step,
            total_epochs=total_epochs,
            start_epoch=resumed_epoch,
            best_val_score=saved_best_score,
            checkpoint_path=checkpoint_path,
            samples_path=samples_path,
            device=device,
        )
        load_checkpoint(
            checkpoint_path=checkpoint_path,
            generator=generator,
            discriminator=discriminator,
            generator_optimizer=None,
            discriminator_optimizer=None,
            device=device,
        )

    elif user_choice == "N":
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' not found. Train first with 'Y'.")
        load_checkpoint(
            checkpoint_path=checkpoint_path,
            generator=generator,
            discriminator=discriminator,
            generator_optimizer=None,
            discriminator_optimizer=None,
            device=device,
        )
        print("Loaded best saved checkpoint for showcase.")

    else:
        raise ValueError("Invalid selection! Please enter Y, C, or N.")

    test_metrics = compute_outpaint_metrics(
        generator=generator, 
        data_loader = test_loader,
        noise_dimension=noise_dimension,
        area_ratio=area_ratio,
        device=device
    )
    print(
        f"Test Results -> Border L1 Error: {test_metrics['border_error']:.4f} | "
        f"Noise Diversity L1: {test_metrics['noise_diversity']:.4f}"
    )

    noise_rng = torch.Generator(device=device)
    noise_rng.manual_seed(42)

    showcase_noise_vectors = [
        torch.randn(
            showcase_images.size(0),
            noise_dimension,
            generator=noise_rng,
            device=device,
        )
        for _ in range(3)
    ]

    final_grid_path = os.path.join(samples_path, "final_showcase.png")
    save_outpaint_grid(
        generator=generator, 
        sample_images = showcase_images,
        noise_vectors=showcase_noise_vectors, 
        area_ratio=area_ratio, 
        device=device,
        save_path = final_grid_path,
        title="Final Outpainting Showcase"
    )
    print(f"Saved final showcase to: {final_grid_path}")