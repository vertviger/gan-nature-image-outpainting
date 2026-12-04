import torch 
import torch.nn as nn

class ConvolutionBlock(nn.Module):
    def __init__(
            self, 
            input_channels: int, 
            output_channels: int, 
            downsample: bool = True,
            use_normalization: bool = True,
    ):
        super().__init__()

        if downsample:
            self.convolution_operation = nn.Conv2d(
                in_channels = input_channels, 
                out_channels = output_channels,
                kernel_size = 4, 
                stride = 2, 
                padding = 1, 
                bias = not use_normalization 
            )
            self.activation = nn.LeakyReLU(negative_slope=0.2, inplace=True)
        else: 
            self.convolution_operation = nn.Sequential(
                nn.Upsample(
                    scale_factor=2, mode="bilinear", align_corners=False
                ),
                nn.Conv2d(
                    in_channels=input_channels, 
                    out_channels=output_channels, 
                    kernel_size=3, 
                    stride=1,
                    padding=1, 
                    bias = not use_normalization
                )
            )
            self.activation = nn.ReLU(inplace=True)

        if use_normalization: 
            self.normalization = nn.InstanceNorm2d(
                num_features=output_channels
            )
        else:
            self.normalization = nn.Identity()

    def forward(self, feature_map: torch.Tensor) -> torch.Tensor:
        transformed = self.convolution_operation(feature_map)
        normalized = self.normalization(transformed)
        activated = self.activation(normalized)
        return activated

class OutpaintGenerator(nn.Module):
    def __init__(self, noise_dimension: int = 64, base_feature_channels: int = 64):
        super().__init__()
        self.noise_dimension = noise_dimension
        total_imput_channels = 5
        self.noise_projection = nn.Linear(
            in_features=noise_dimension, out_features=base_feature_channels
        )
        self.encoder_level_1 = ConvolutionBlock(
            input_channels=total_imput_channels, 
            output_channels=base_feature_channels, 
            downsample=True, 
            use_normalization=False
        )
        self.encoder_level_2 = ConvolutionBlock(
            input_channels=base_feature_channels, 
            output_channels=base_feature_channels*2, 
            downsample=True, 
            use_normalization=True
        )
        self.encoder_level_3 = ConvolutionBlock(
            input_channels=base_feature_channels * 2, 
            output_channels=base_feature_channels * 4,
            downsample=True, 
            use_normalization=True
        )

        bottleneck_channels = base_feature_channels * 4
        self.bottleneck = nn.Sequential(
            nn.Conv2d(
                in_channels=bottleneck_channels, 
                out_channels=bottleneck_channels,
                kernel_size=3,
                padding=1
            ),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(
                in_channels=bottleneck_channels, 
                out_channels=bottleneck_channels, 
                kernel_size=3, 
                padding=1
            ),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
        )

        self.decoder_level_3 = ConvolutionBlock(
            input_channels= base_feature_channels * 4, 
            output_channels= base_feature_channels * 2,
            downsample=False, 
            use_normalization=True
        )
        self.decoder_level_2 = ConvolutionBlock(
            input_channels= base_feature_channels * 4, 
            output_channels= base_feature_channels,
            downsample=False, 
            use_normalization=True
        )
        self.decoder_level_1 = ConvolutionBlock(
            input_channels= base_feature_channels * 2, 
            output_channels= base_feature_channels,
            downsample=False, 
            use_normalization=True
        )

        self.final_rgb_projection = nn.Sequential(
            nn.Conv2d(
                in_channels=base_feature_channels + 4, 
                out_channels=3,
                kernel_size=3, 
                padding=1
            ),
            nn.Tanh(),
        )

    def forward(
            self, 
            masked_image: torch.Tensor, 
            binary_mask: torch.Tensor, 
            noise_vector: torch.Tensor
    ) -> torch.Tensor:
        batch_size, _, image_height, image_width = masked_image.shape
        projected_noise = self.noise_projection(noise_vector)
        spatial_noise_map = (
            projected_noise.view(batch_size, -1, 1, 1)
            .mean(dim = 1, keepdim=True)
            .expand(batch_size, 1, image_height, image_width)
        )

        generator_input = torch.cat(
            [masked_image, binary_mask, spatial_noise_map], dim = 1
        )

        encoded_1 = self.encoder_level_1(generator_input)
        encoded_2 = self.encoder_level_2(encoded_1)
        encoded_3 = self.encoder_level_3(encoded_2)

        bottleneck_features = self.bottleneck(encoded_3)

        decoded_3 = self.decoder_level_3(bottleneck_features)
        decoded_2 = self.decoder_level_2(torch.cat([decoded_3, encoded_2], dim = 1))
        decoded_1 = self.decoder_level_1(torch.cat([decoded_2, encoded_1], dim = 1))

        generated_full_image = self.final_rgb_projection(torch.cat([decoded_1, masked_image, binary_mask], dim = 1))

        complete_image = (
            binary_mask * masked_image + (1.0  - binary_mask) * generated_full_image
        )
        return complete_image

class Discriminator(nn.Module):
    def __init__(self, input_channels: int = 4, base_feature_channels: int = 64):
        super().__init__()
        self.classifier_layers = nn.Sequential(
            nn.Conv2d(
                in_channels=input_channels, 
                out_channels=base_feature_channels,
                kernel_size=4, 
                stride=2, 
                padding=1
            ), 
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Conv2d(
                in_channels=base_feature_channels,
                out_channels=base_feature_channels * 2, 
                kernel_size=4, 
                stride=2, 
                padding=1,
                bias = False),
            nn.InstanceNorm2d(num_features=base_feature_channels * 2),
            nn.LeakyReLU(negative_slope = 0.2, inplace=True),
            nn.Conv2d(
                in_channels=base_feature_channels * 2,
                out_channels=base_feature_channels * 4, 
                kernel_size=4, 
                stride=2, 
                padding=1,
                bias = False),
            nn.InstanceNorm2d(num_features=base_feature_channels * 4),
            nn.LeakyReLU(negative_slope = 0.2, inplace=True),
            nn.Conv2d(
                in_channels=base_feature_channels * 4,
                out_channels=1, 
                kernel_size=4, 
                stride=2, 
                padding=1,
                bias = False),
        )
    def forward(self, candidate_img: torch.Tensor, binary_mask: torch.Tensor) -> torch.Tensor:
        discriminator_input = torch.cat([candidate_img, binary_mask], dim = 1)
        patch_logits = self.classifier_layers(discriminator_input)
        return patch_logits