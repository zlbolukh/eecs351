import torch
from torch.utils.data import TensorDataset
from torchvision import datasets, transforms
from pathlib import Path 
from base import BaseDataLoader
from download import download_csd, process_csd

#TODO: delete this data loader later
class MnistDataLoader(BaseDataLoader):
    """
    MNIST data loading demo using BaseDataLoader
    """
    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=1, training=True):
        trsfm = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        self.data_dir = data_dir
        self.dataset = datasets.MNIST(self.data_dir, train=training, download=True, transform=trsfm)
        super().__init__(self.dataset, batch_size, shuffle, validation_split, num_workers)


class MidiDataLoader(BaseDataLoader):
    """
    This class, MidiDataLoader, inherits from the BaseDataLoader class, which inherits 
    from the torch.utils.data.DataLoader class.

    This class will hold the data to be used during training. The data is accessed in
    trainer.py with enumerate(self.data_loader). The data is split into training and validation
    sets automatically in the BaseDataLoader class.

    data_dir        : Director where the data is stored (should be "data/" from the config.json))
    batch_size      : number of samples per batch.
    shuffle         : shuffles the order of the data before splitting into batches.
    validation_split: fraction of the data to be used for validation (from 0.0 to 1.0)
    num_workers     : number of subprocesses to use for data loading.

    TODO: Load data from the data_dir, and store it in self.dataset.
            If the data doesn't exist, download it, process it, and store it in self.dataset.
            Also, save the dataset with torch.save() for later.
    """
    def __init__(self, data_dir, batch_size, shuffle=True, validation_split=0.0, num_workers=1, training=True):
        
        self.data_dir = data_dir
        self.training = training #doesn't do anything, could be used for train/test sets

        #check if data_dir + "CSD_dataset.pt" exists, if it does, load it with torch.load() and store it in self.dataset
        #if it doesn't exist, download the data, process it, and store it in self.dataset
        path = Path(self.data_dir) / "CSD_dataset.pt"
        
        if not path.exists():
            zip_path = Path(self.data_dir) / "CSD.zip"
            download_csd(data_dir=self.data_dir, zip_path=zip_path)
            process_csd(data_dir=self.data_dir)

        raw_data = torch.load(path)
        self.dataset = TensorDataset(raw_data[0], raw_data[1])

        super().__init__(self.dataset, batch_size, shuffle, validation_split, num_workers)


