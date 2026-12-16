from __future__ import annotations

import os
import random
import time
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch
from torch import nn, optim
from torch.optim import lr_scheduler
from torchvision import transforms
from torchvision.datasets.folder import default_loader

from dataset_config import TRAINING
from experiment import DEVICE, network, options, segments


class SegmentDataset(torch.utils.data.Dataset):
    def __init__(self, root, frame, transform):
        self.root = root
        self.samples = sorted(zip(frame.class_label, frame.relative_path))
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        label, path = self.samples[index]
        return self.transform(default_loader(str(self.root / path))), label


def transforms_for(resize):
    if resize:
        data_transforms = {
            "train": transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            ),
            "val": transforms.Compose(
                [
                    transforms.Resize((224, 224)),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            ),
        }
    else:
        data_transforms = {
            "train": transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            ),
            "val": transforms.Compose(
                [
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ]
            ),
        }

    return data_transforms


def train_model(
    model,
    criterion,
    optimizer,
    scheduler,
    num_epochs,
    model_name,
    dataloaders,
    dataset_sizes,
    df_result,
    device,
):
    since = time.time()

    with TemporaryDirectory() as tempdir:
        best_model_params_path = os.path.join(tempdir, "best_model_params.pt")

        torch.save(model.state_dict(), best_model_params_path)
        best_acc = 0.0
        best_epoch = 0

        for epoch in range(num_epochs):
            print(f"Epoch {epoch}/{num_epochs - 1}")
            print("-" * 10)

            for phase in ["train", "val"]:
                if phase == "train":
                    model.train()
                else:
                    model.eval()

                running_loss = 0.0
                running_corrects = 0

                for inputs, labels in dataloaders[phase]:
                    inputs = inputs.to(torch.float32).to(device)
                    labels = labels.to(torch.int64).to(device)

                    optimizer.zero_grad()

                    with torch.set_grad_enabled(phase == "train"):
                        outputs = model(inputs)
                        if model_name in ["googlenet"]:
                            _, preds = torch.max(outputs[0], 1)
                            loss = criterion(outputs[0], labels)
                        else:
                            _, preds = torch.max(outputs, 1)
                            loss = criterion(outputs, labels)

                        if phase == "train":
                            loss.backward()
                            optimizer.step()

                    running_loss += loss.item() * inputs.size(0)
                    running_corrects += torch.sum(preds == labels.data)
                if phase == "train":
                    scheduler.step()

                epoch_loss = running_loss / dataset_sizes[phase]
                epoch_acc = running_corrects.float() / dataset_sizes[phase]

                print(f"{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}")

                if type(epoch_loss) == torch.Tensor:
                    df_result.loc[epoch, f"{phase} Loss"] = (
                        epoch_loss.to("cpu").detach().numpy().copy()
                    )
                else:
                    df_result.loc[epoch, f"{phase} Loss"] = epoch_loss
                if type(epoch_acc) == torch.Tensor:
                    df_result.loc[epoch, f"{phase} Acc"] = (
                        epoch_acc.to("cpu").detach().numpy().copy()
                    )
                else:
                    df_result.loc[epoch, f"{phase} Acc"] = epoch_acc

                if phase == "val" and epoch_acc > best_acc:
                    best_epoch = epoch

                    best_acc = epoch_acc
                    torch.save(model.state_dict(), best_model_params_path)

            print()

        time_elapsed = time.time() - since
        print(f"Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s")
        print(f"Best val Acc: {best_acc:4f}")

        model.load_state_dict(torch.load(best_model_params_path, weights_only=True))

        df_result.loc[best_epoch, "Best val Acc"] = 1

    return model


def fit(root, results, row):
    folder = results / row.model_id
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "model.pt").exists():
        raise FileExistsError(folder / "model.pt")
    cv_seed = row.seed
    num_epochs = 15
    lr = 0.001
    drop_last = False
    torch.backends.cudnn.benchmark = True
    random.seed(int(cv_seed))
    np.random.seed(int(cv_seed))
    torch.manual_seed(int(cv_seed))
    torch.cuda.manual_seed_all(int(cv_seed))

    data_transforms = transforms_for(row.resize)
    image_datasets = {}
    for role in ["train", "val"]:
        frame = segments(root, TRAINING, row, role)
        image_datasets[role] = SegmentDataset(root, frame, data_transforms[role])
    dataloaders = {
        x: torch.utils.data.DataLoader(
            image_datasets[x], batch_size=4, shuffle=True, num_workers=4, drop_last=drop_last
        )
        for x in ["train", "val"]
    }
    dataset_sizes = {x: len(image_datasets[x]) for x in ["train", "val"]}

    df_result = pd.DataFrame(
        index=range(num_epochs),
        columns=["Epoch", "train Loss", "train Acc", "val Loss", "val Acc", "Best val Acc"],
    )
    df_result["Epoch"] = np.arange(0, num_epochs, 1).astype(int)
    model = network(row.model_name).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer_ft = optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
    model = train_model(
        model,
        criterion,
        optimizer_ft,
        exp_lr_scheduler,
        num_epochs,
        row.model_name,
        dataloaders,
        dataset_sizes,
        df_result,
        DEVICE,
    )
    torch.save(model.state_dict(), folder / "model.pt")
    df_result.to_csv(folder / "epochs.csv", index=False)


if __name__ == "__main__":
    root, results, rows = options(training=True)
    for row in rows:
        fit(root, results, row)
