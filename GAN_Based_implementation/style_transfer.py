import json
import random
from copy import copy

import torch
# from torch import nn
import torch.nn as nn
import torch.nn.functional as F

# for dataset and dataloader
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image


# ============================================================
# CONTENT ENCODER
# ============================================================
class ContentEncoder(nn.Module):
    # to convert RGB image into a spatial feature map...
    # Each block has 3 steps: convolution, instance normalization, ReLU
    # 1. Mixes nearby information across input channels using learned weights
    # 2. standardises each image’s feature maps (also used by MUNIT)
    # 3. and relu applies nonlinearity

    def __init__(self):
        super().__init__()

        # 3 input channels: rgb
        # 64 output (feature maps) (to represent the colours)
        # the image dimenstions are 128 * 128
        # with padding = 134 * 134
        # and a 7*7 kernel with stride=1
        # only using instanceNorm2D cuz MUNIT also used it
        self.block1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(in_channels=3,
                out_channels=64,
                kernel_size=7,
                stride=1
            ),
            nn.InstanceNorm2d(64),
            nn.ReLU(),
        )

        # reduce the dimensions to 1/2
        # also increase output channels to compensate (is what the paper said)
        # however it still gets smaller
        # block 1 = 64*128*128 and new is 128*64*64
        self.block2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(
                in_channels=64,
                out_channels=128,
                kernel_size=4,
                stride=2 # to reduce the size
            ),
            nn.InstanceNorm2d(128),
            nn.ReLU(),
        )

        # again reduce by 1/2
        # input is 128 from block 2 and output is 256
        self.block3 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(
                in_channels=128,
                out_channels=256,
                kernel_size=4,
                stride=2
            ),
            nn.InstanceNorm2d(256),
            nn.ReLU(),
        )

    # this connects the blocks into a sequential order... one by one
    # pytorch tracks these operations for autograd
    def forward(self, image):
        features = self.block1(image)
        features = self.block2(features)
        features = self.block3(features)

        return features



# ============================================================
# STYLE ENCODER
# ============================================================
# Compress an image into a compact style representation.
# compress the image into a style representation
# no instance normalization as per MUNIT paper (to retain feature statistics that call info about appearance)
class StyleEncoder(nn.Module):
    def __init__(self, style_dim=8):
        super().__init__()

        # convert rgb into 64 feature maps
        # each with 128*128 (after the conv2D and ReLU)
        # for a 7*7 kernel_size it's calculated at padding 3
        self.block1 = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(3, 64, kernel_size=7, stride=1),
            nn.ReLU(),
        )

        # [B, 64, 128, 128] -> [B, 128, 64, 64]
        # downsampling from 128*128 to 64*64 (using padding 1 and stride=2)
        # increase output to 128 (to learn more style patterns)
        self.block2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 128, kernel_size=4, stride=2),
            nn.ReLU(),
        )

        # [B, 128, 64, 64] -> [B, 256, 32, 32]
        self.block3 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(128, 256, kernel_size=4, stride=2),
            nn.ReLU(),
        )


        # [B, 256, 32, 32] -> [B, 256, 16, 16]
        # keeping output channels to 256
        self.block4 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, kernel_size=4, stride=2),
            nn.ReLU(),
        )

        # [B, 256, 16, 16] -> [B, 256, 8, 8]
        # again reduce the size
        self.block5 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, kernel_size=4, stride=2),
            nn.ReLU(),
        )


        # averate out the feature map into one number
        # 8*8 to a 1*1
        self.pool = nn.AdaptiveAvgPool2d(1)
        # now after average pooling, we have 256 numbers for each painting

        # convert the 256 outputs to 8 style outputs (or change depending on style_dim)
        # by multiplying each input by a weight, then add:
        self.projection = nn.Conv2d(
            in_channels=256,
            out_channels=style_dim,
            kernel_size=1,
        )

    def forward(self, image):
        features = self.block1(image)
        features = self.block2(features)
        features = self.block3(features)
        features = self.block4(features)
        features = self.block5(features)

        features = self.pool(features)
        style = self.projection(features)

        return style


# ============================================================
# ADAPTIVE INSTANCE NORMALIZATION (AdaIN)
# ============================================================
# to adjust the content features using reference (style image)
class AdaptiveInstanceNorm(nn.Module):
    def __init__(self):
        super().__init__()


    def forward(self, content, scale, offset):
        # One mean and variance per feature map, per image
        # [B, 256, 32, 32] -> [B, 256, 1, 1]
        # find mean of the content tensor
        mean = content.mean(dim=(2, 3), keepdim=True)

        # variable variance to note how far the values are form mean
        variance = content.var(
            dim=(2, 3),
            keepdim=True,
            unbiased=False,
        )

        # to avoid division by zero
        normalized = (content - mean) / torch.sqrt(variance + 1e-5)

        # The decoder's MLP already predicted these values.
        # [B, 256] -> [B, 256, 1, 1]
        scale = scale[:, :, None, None]
        offset = offset[:, :, None, None]

        # final step: add and multiply the offset and scale
        return normalized * scale + offset



# ============================================================
# DECODER/GENERATOR
# ============================================================
# Combine content features and a style code to produce an image
# using the MUNIT (without residual blocks) (not reuiqred)
class Decoder(nn.Module):
    def __init__(self, style_dim=8):
        super().__init__()


        # Plan: 3 linear layers with hidden width of 256
        # two adain layers... each with 256 feature channels
        # each layer needs 256 scales and offets = 2 * 2* 256 = 1024 param per image
        # style_mlp turns style tensor into AdaIn parameters
        # 8 -> 256 -> 256 -> 1024
        self.style_mlp = nn.Sequential(
            nn.Linear(style_dim, 256),
            nn.ReLU(inplace=True),

            nn.Linear(256, 256),
            nn.ReLU(inplace=True),

            nn.Linear(256, 1024),
        )

        # 1024 outputs because: 2 AdaIN layers * 256 channels * 2 adjustments = 1024 values

        # Style-conditioned convolutions
        # preserves the content feature map dimentions
        self.conv1 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, kernel_size=3),
        )
        self.adain1 = AdaptiveInstanceNorm()

        self.conv2 = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 256, kernel_size=3),
        )
        self.adain2 = AdaptiveInstanceNorm()
        self.activation = nn.ReLU()


        # upsample:
        # input:                 [B, 128,  64,  64]
        # after upsampling:      [B, 128, 128, 128]
        # after padding:         [B, 128, 132, 132]
        # after convolution:     [B,  64, 128, 128]
        # after groupNorm/ReLU:  same
        self.upsample1 = nn.Sequential(
            # upsample only duplicates the values to get the grid (x2)
            nn.Upsample(scale_factor=2, mode="nearest"),
            # padding and conv2d then refine the copied values into more detail
            nn.ReflectionPad2d(2),
            nn.Conv2d(256, 128, kernel_size=5),

            # normalize across channels and spatial dimensions separately for each image
            nn.GroupNorm(num_groups=1, num_channels=128),
            nn.ReLU(),
        )

        # second upsample
        self.upsample2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(2),
            nn.Conv2d(128, 64, kernel_size=5),
            nn.GroupNorm(num_groups=1, num_channels=64),
            nn.ReLU(),
        )

        # RGB output: [B, 64, 128, 128] -> [B, 3, 128, 128]
        # here Tanh matches the training image rango of [-1, 1] (bounds)
        self.output = nn.Sequential(
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, 3, kernel_size=7),
            nn.Tanh(),
        )

    # --------------------------------
    def forward(self, content, style):
        # [B, 8, 1, 1] -> [B, 8]
        style = style.flatten(start_dim=1)
        # Predict separate parameters for both AdaIN layers.
        parameters = self.style_mlp(style)

        scale1, offset1, scale2, offset2 = parameters.chunk(
            chunks=4,
            dim=1,
        )
        # this splits the output into:
        # scale1:  [B, 256]
        # offset1: [B, 256] = First AdaIN
        # scale2:  [B, 256]
        # offset2: [B, 256] = Second AdaIN

        features = self.conv1(content)
        features = self.adain1(features, scale1, offset1)
        features = self.activation(features)
        features = self.conv2(features)
        features = self.adain2(features, scale2, offset2)
        features = self.activation(features)

        # restore image resolution and reporduce a RGB pixel image
        features = self.upsample1(features)
        features = self.upsample2(features)

        return self.output(features)


# ============================================================
# Discriminator
# ============================================================
# examine image at full, half, and quarter resolution
# therfore it's a multiscale discriminator
# each scale has its own independently learned network
class MultiScaleDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()

        # make_network() creates 3 discriminator with same architecture but it's own weights
        self.networks = nn.ModuleList([
            self.make_network(),
            self.make_network(),
            self.make_network(),
        ])

        # Reduce image resolution for self.make_network 2 and 3
        # use average pooling (with a 3*3 kernel to reduce the size)
        # bigger image for finer details and smaller for more fine tuned details
        self.downsample = nn.AvgPool2d(
            kernel_size=3,
            stride=2,
            padding=1,
            count_include_pad=False,
        )

    def make_network(self):
        # 4 downsampling layers
        # channels: 3 -> 64 -> 128 -> 256 -> 512
        # each layer halves height and width
        layers = []
        input_channels = 3

        for output_channels in (64, 128, 256, 512):
            layers.extend([
                nn.ReflectionPad2d(1),
                nn.Conv2d(
                    in_channels=input_channels,
                    out_channels=output_channels,
                    kernel_size=4,
                    stride=2,
                ),

                # Keep a small gradient for negative inputs
                # if x < 0: output = 0.2*x
                nn.LeakyReLU(
                    negative_slope=0.2,
                    inplace=True,
                ),
            ])

            input_channels = output_channels

        # patch scores (not probabilities)
        # convert 512 feature channels into one score channel
        # each score evaluates a region of the input image
        # Sigmoid is not required... will use least-squares GAN loss
        layers.append(
            nn.Conv2d(
                in_channels=512,
                out_channels=1,
                kernel_size=1,
            )
        )

        return nn.Sequential(*layers)

    def forward(self, image):
        scores = []

        for index, network in enumerate(self.networks):
            scores.append(network(image))

            # The next network receives a smaller image
            if index < len(self.networks) - 1:
                image = self.downsample(image)

        # we return the 3 sets of scores form the 3 networks
        # these then act as fake losses
        return scores

# ============================================================
# DISCRIMINATOR LOSS
# ============================================================
# least-squares GAN: real scores should approach 1
# generated-image scores should approach 0
def discriminator_loss(real_scores, fake_scores):
    loss = 0.0

    # sum the losses across all three discriminator scales
    for real, fake in zip(real_scores, fake_scores):
        real_loss = ((real - 1) ** 2).mean()
        fake_loss = (fake ** 2).mean()

        loss = loss + real_loss + fake_loss

    return loss

# ============================================================
# GENERATOR ADVERSARIAL LOSS
# ============================================================
# the generator wants its images to receive real-image scores
def generator_adversarial_loss(fake_scores):
    loss = 0.0

    for fake in fake_scores:
        loss = loss + ((fake - 1) ** 2).mean()

    return loss


# ============================================================
# main control function to manage encoders and decoder
# ============================================================
class DomainGenerator(nn.Module):
    def __init__(self, style_dim=8):
        super().__init__()

        self.content_encoder = ContentEncoder()
        self.style_encoder = StyleEncoder(style_dim=style_dim)
        self.decoder = Decoder(style_dim=style_dim)

    def encode(self, image):
        # extract both representations from the same image
        content = self.content_encoder(image)
        style = self.style_encoder(image)
        return content, style

    def decode(self, content, style):
        # Construct an image in this generator's domain
        return self.decoder(content, style)

    def forward(self, image):
        # Reconstruct an image using its own content and style
        content, style = self.encode(image)
        return self.decode(content, style)


# ============================================================
# IMAGE DATASET
# ============================================================
# read images from one domain: photographs or paintings
class ImageDataset(Dataset):
    def __init__(self, folder, transform):
        self.transform = transform

        # only include image files not annotations or metadata
        extensions = {".jpg", ".jpeg", ".png"}
        self.paths = sorted(path
            for path in Path(folder).rglob("*")
            if path.is_file() and path.suffix.lower() in extensions
        )

        assert self.paths, f"No images found in {folder}"

    def __len__(self):
        # number of available images
        return len(self.paths)

    def __getitem__(self, index):
        # conver grayscale and RGBA images to RGB
        with Image.open(self.paths[index]) as image:
            image = image.convert("RGB")
            image = self.transform(image)

        return image


def create_dataset_splits(
    folder,
    split_file,
    train_transform,
    evaluation_transform,
):
    folder = Path(folder)
    dataset = ImageDataset(folder, transform=train_transform)

    if split_file.exists():
        split_paths = json.loads(split_file.read_text())
    else:
        # relative paths keep the saved split portable between machines
        paths = [str(path.relative_to(folder)) for path in dataset.paths]
        random.Random(42).shuffle(paths)
        assert len(paths) >= 20, "Each domain needs at least 20 images."

        validation_size = max(1, int(len(paths) * 0.05))
        test_size = max(1, int(len(paths) * 0.05))
        split_paths = {
            "validation": paths[:validation_size],
            "test": paths[validation_size:validation_size + test_size],
            "train": paths[validation_size + test_size:],
        }
        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps(split_paths, indent=2))

    datasets = {}
    for name, paths in split_paths.items():
        subset = copy(dataset)
        subset.paths = [folder / path for path in paths]
        subset.transform = (train_transform if name == "train" else evaluation_transform)

        datasets[name] = subset

    return datasets


# ============================================================
# ONE TRAINING STEP
# ============================================================
# update both discriminators
# update both generators
def train_step(
    photographs,
    paintings,
    photo_generator,
    painting_generator,
    photo_discriminator,
    painting_discriminator,
    generator_optimizer,
    discriminator_optimizer,
):
    photo_generator.train()
    painting_generator.train()
    photo_discriminator.train()
    painting_discriminator.train()

    # part 1: update discriminators
    # generators provide fake images without building their gradient graphs during this
    discriminator_optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        photo_content, photo_style = photo_generator.encode(photographs)
        painting_content, painting_style = painting_generator.encode(paintings)

        # sample one target style for each source image
        sampled_painting_style = torch.randn_like(photo_style)
        sampled_photo_style = torch.randn_like(painting_style)

        fake_paintings = painting_generator.decode(
            photo_content,
            sampled_painting_style,
        )
        fake_photos = photo_generator.decode(
            painting_content,
            sampled_photo_style,
        )

    # here no_grad() has already detached the images
    loss_discriminator = (
        discriminator_loss(photo_discriminator(photographs), photo_discriminator(fake_photos.detach()),) + discriminator_loss(
            painting_discriminator(paintings), painting_discriminator(fake_paintings.detach()),)
    )

    loss_discriminator.backward()
    discriminator_optimizer.step()

    # clear discriminator gradients before the generator update
    discriminator_optimizer.zero_grad(set_to_none=True)


    # part 2: update generators
    # freeze discriminator weights (allow gradients to flow)
    # through their oprattions into the generated images
    photo_discriminator.requires_grad_(False)
    painting_discriminator.requires_grad_(False)

    generator_optimizer.zero_grad(set_to_none=True)

    # Recompute features with gradient tracking enabled.
    photo_content, photo_style = photo_generator.encode(photographs)
    painting_content, painting_style = painting_generator.encode(
        paintings
    )


    # reconstruction original images
    reconstructed_photos = photo_generator.decode(photo_content, photo_style,)
    reconstructed_paintings = painting_generator.decode(painting_content, painting_style,)


    # translate into other domain
    # reuse the sampled syles from thsi training step
    fake_paintings = painting_generator.decode(
        photo_content,
        sampled_painting_style,
    )
    fake_photos = photo_generator.decode(
        painting_content,
        sampled_photo_style,
    )


    # recover content and style from translations
    recovered_photo_content, recovered_painting_style = (
        painting_generator.encode(fake_paintings)
    )
    recovered_painting_content, recovered_photo_style = (
        photo_generator.encode(fake_photos)
    )


    # generator losses
    loss_image = (F.l1_loss(reconstructed_photos, photographs) + F.l1_loss(reconstructed_paintings, paintings))
    loss_content = (F.l1_loss(recovered_photo_content, photo_content) + F.l1_loss(recovered_painting_content, painting_content))
    loss_style = (F.l1_loss(recovered_painting_style, sampled_painting_style) + F.l1_loss(recovered_photo_style, sampled_photo_style))

    loss_adversarial = (
        generator_adversarial_loss(painting_discriminator(fake_paintings)) + generator_adversarial_loss(photo_discriminator(fake_photos))
    )
    loss_generator = (loss_adversarial + 10 * loss_image + loss_content + loss_style)

    loss_generator.backward()
    generator_optimizer.step()


    # enable discriminator updates for the next training step
    photo_discriminator.requires_grad_(True)
    painting_discriminator.requires_grad_(True)

    # Return ordinary numbers for printing and logging
    return {
        "discriminator": loss_discriminator.item(),
        "generator": loss_generator.item(),
        "image": loss_image.item(),
        "content": loss_content.item(),
        "style": loss_style.item(),
        "adversarial": loss_adversarial.item(),
    }


# ============================================================
# Main loop
# ============================================================
if __name__ == "__main__":
    torch.manual_seed(42)

    # select the available device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print("Device:", device)

    # set dataset
    project_folder = Path(__file__).resolve().parent

    photo_folder = (project_folder / "data" / "coco2014" / "coco2014" / "images" / "train2014")
    painting_folder = project_folder / "data" / "wikiart"

    # start with small images and batches
    image_size = 128
    batch_size = 1

    image_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomCrop(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),),
    ])

    # Validation and testing use fixed crops and no random augmentation.
    evaluation_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.5, 0.5, 0.5),
            std=(0.5, 0.5, 0.5),
        ),
    ])

    photo_splits = create_dataset_splits(
        photo_folder,
        project_folder / "splits" / "photos.json",
        image_transform,
        evaluation_transform,
    )
    painting_splits = create_dataset_splits(
        painting_folder,
        project_folder / "splits" / "paintings.json",
        image_transform,
        evaluation_transform,
    )
    photo_dataset = photo_splits["train"]
    painting_dataset = painting_splits["train"]

    for name in ("train", "validation", "test"):
        print(
            f"{name}: {len(photo_splits[name])} photographs, "
            f"{len(painting_splits[name])} paintings"
        )

    photo_loader = DataLoader(
        photo_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )
    painting_loader = DataLoader(
        painting_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=True,
    )

    print("Training photographs:", len(photo_dataset))
    print("Training paintings:", len(painting_dataset))


    # two generators and two discriminators, with separate weights
    photo_generator = DomainGenerator(style_dim=8).to(device)
    painting_generator = DomainGenerator(style_dim=8).to(device)

    photo_discriminator = MultiScaleDiscriminator().to(device)
    painting_discriminator = MultiScaleDiscriminator().to(device)


    # each optimizer upadtes both networks of it's type
    generator_optimizer = torch.optim.Adam(
        list(photo_generator.parameters()) + list(painting_generator.parameters()),
        lr=0.0001,
        betas=(0.5, 0.999),
        weight_decay=0.0001,
    )

    discriminator_optimizer = torch.optim.Adam(
        list(photo_discriminator.parameters()) + list(painting_discriminator.parameters()),
        lr=0.0001,
        betas=(0.5, 0.999),
        weight_decay=0.0001,
    )

    # settings:
    # current short trial (swtich to false for full)
    smoke_test = False
    num_epochs = 1 if smoke_test else 20

    # a full epoch covers the larger dataset
    # The smaller dataset restarts whenever it runs out
    steps_per_epoch = max(len(photo_loader),  len(painting_loader),)

    if smoke_test:
        steps_per_epoch = min(100, steps_per_epoch)

    # keep trial checkpoints separate from the full experiment
    run_name = "smoke_test" if smoke_test else "training"
    run_folder = project_folder / "outputs" / run_name
    run_folder.mkdir(parents=True, exist_ok=True)

    checkpoint_path = run_folder / "latest.pt"


    # learning rate schedule
    # reduce the learning rate after 100,000 updates
    generator_scheduler = torch.optim.lr_scheduler.StepLR(
        generator_optimizer,
        step_size=100_000,
        gamma=0.5,
    )

    discriminator_scheduler = torch.optim.lr_scheduler.StepLR(
        discriminator_optimizer,
        step_size=100_000,
        gamma=0.5,
    )

    # Resume from the last epoch
    # restore networks, optimizers and learning rate schedules
    start_epoch = 0
    global_step = 0

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path,
            map_location=device,
            weights_only=True,
        )

        photo_generator.load_state_dict(checkpoint["photo_generator"])
        painting_generator.load_state_dict(checkpoint["painting_generator"])
        photo_discriminator.load_state_dict(checkpoint["photo_discriminator"])
        painting_discriminator.load_state_dict(checkpoint["painting_discriminator"])

        generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])

        generator_scheduler.load_state_dict(checkpoint["generator_scheduler"])
        discriminator_scheduler.load_state_dict(checkpoint["discriminator_scheduler"])

        start_epoch = checkpoint["completed_epochs"]
        global_step = checkpoint["global_step"]

        print(f"Resuming after {start_epoch} completed epochs.")


    # Fixed held-out validation inputs; test images remain unused.
    preview_photo = photo_splits["validation"][0].unsqueeze(0).to(device)
    preview_painting = painting_splits["validation"][0].unsqueeze(0).to(device)

    print("Trial mode:", smoke_test)
    print("Epochs:", num_epochs)
    print("Steps per epoch:", steps_per_epoch)
    print("Output folder:", run_folder)

    # training loop
    for epoch in range(start_epoch, num_epochs):
        photo_iterator = iter(photo_loader)
        painting_iterator = iter(painting_loader)

        epoch_totals = {}

        for step in range(steps_per_epoch):
            # fetch batch from each domain
            # restart the smaller loader when it is exhausted
            # this does not cache the dataset in memory
            photographs = next(photo_iterator, None)
            if photographs is None:
                photo_iterator = iter(photo_loader)
                photographs = next(photo_iterator)

            paintings = next(painting_iterator, None)
            if paintings is None:
                painting_iterator = iter(painting_loader)
                paintings = next(painting_iterator)

            photographs = photographs.to(device)
            paintings = paintings.to(device)

            # update all 4 networks
            losses = train_step(
                photographs,
                paintings,
                photo_generator,
                painting_generator,
                photo_discriminator,
                painting_discriminator,
                generator_optimizer,
                discriminator_optimizer,
            )

            generator_scheduler.step()
            discriminator_scheduler.step()
            global_step += 1

            # Mid-epoch resumes restore these weights, then restart the epoch.
            epoch_finished = step + 1 == steps_per_epoch
            if global_step == 1 or global_step % 100 == 0 or epoch_finished:
                # Write fully before replacing the previous checkpoint.
                checkpoint = {
                    "completed_epochs": epoch + 1 if epoch_finished else epoch,
                    "global_step": global_step,
                    "image_size": image_size,
                    "photo_generator": photo_generator.state_dict(),
                    "painting_generator": painting_generator.state_dict(),
                    "photo_discriminator": photo_discriminator.state_dict(),
                    "painting_discriminator": painting_discriminator.state_dict(),
                    "generator_optimizer": generator_optimizer.state_dict(),
                    "discriminator_optimizer": discriminator_optimizer.state_dict(),
                    "generator_scheduler": generator_scheduler.state_dict(),
                    "discriminator_scheduler": discriminator_scheduler.state_dict(),
                }

                temporary_path = run_folder / "latest.tmp"
                torch.save(checkpoint, temporary_path)
                temporary_path.replace(checkpoint_path)

                print(f"Saved checkpoint at step {global_step}.")


            for name, value in losses.items():
                epoch_totals[name] = epoch_totals.get(name, 0.0) + value

            # Print the first step and then every 50 steps.
            if step == 0 or (step + 1) % 50 == 0:
                print(
                    f"Epoch {epoch + 1}/{num_epochs} | "
                    f"Step {step + 1}/{steps_per_epoch} | "
                    f"G: {losses['generator']:.4f} | "
                    f"D: {losses['discriminator']:.4f}"
                )

        # epoch summary
        print(f"\nEpoch {epoch + 1} averages:")

        for name, total in epoch_totals.items():
            print(f"  {name}: {total / steps_per_epoch:.4f}")

        # save reference guided preview
        # left: photo, middle: reference painting, Right: output
        photo_generator.eval()
        painting_generator.eval()

        with torch.no_grad():
            preview_content = photo_generator.content_encoder(
                preview_photo
            )
            preview_style = painting_generator.style_encoder(
                preview_painting
            )

            preview_output = painting_generator.decode(
                preview_content,
                preview_style,
            )

            preview_grid = torch.cat(
                [preview_photo, preview_painting, preview_output],
                dim=0,
            )

            # Convert [-1, 1] to [0, 1] for saving.
            preview_grid = ((preview_grid + 1) / 2).clamp(0, 1)

            save_image(
                preview_grid,
                run_folder / f"epoch_{epoch + 1:03d}.png",
                nrow=3,
            )

    print("Configured training run finished.")