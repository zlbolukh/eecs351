
from pathlib import Path #* This class like tells the computer how to look for something, doesn't actually create stuff
import requests #* allows communication with the url
import zipfile  #* allows opening of the zip file

URL = "https://zenodo.org/records/4916302/files/CSD.zip?download=1"  #*This is the url that j downloads the whole folder I think

data_dir = Path("data") #* points to data folder after 351ML folder

zip_path = data_dir / "CSD.zip" #* puts the zip file into the data folder

#downloads the CSD dataset from the URL and extracts it to the data_dir
def download_csd(data_dir=data_dir, zip_path=zip_path, url=URL):
    data_dir.mkdir(exist_ok=True) #*make data folder if theres not already one.

    if not zip_path.exists():
        print("Downloading ") #* downloading if not alr downloaded

        with requests.get(url, stream=True, timeout=60) as response:
            response.raise_for_status()  #* this part i don't rly understand i had chat write it, but the idea is that youre slowing down the download because the zipfile is large and you don't want to overwhelm it:? Idk will learn this part if it doesnt work and is necessary

        with open(zip_path, "wb") as file:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    file.write(chunk) #* actually saves downloads

    print("Extracting CSD...")

    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(data_dir) 

    print("Dataset ready!")

def process_csd(data_dir=data_dir):
    """
    Processes the CSD dataset and saves it as a .pt file for later use.
    This function should be called after the CSD dataset has been downloaded and extracted.
    should use process_csd_wav() and process_csd_midi() and combine them
    """
    pass

def process_csd_wav(data_dir=data_dir):
    """
    Returns (tensor?) array of STFT data. I don't know what dimensions the dataset needs to be
    so we gotta figure that out
    Should incorporate the code from generate-stfts.py
    """
    pass

def process_csd_midi(data_dir=data_dir):
    """
    Returns matching array of midi data (1 label per STFT data point).
    Will likely be a 1 hot vector of length 128 (number of midi notes) for each STFT data point.
    something something else for velocity
    Look into https://craffel.github.io/pretty-midi/ which we'll probably use.
    """
    pass
if __name__ == "__main__":
    download_csd()