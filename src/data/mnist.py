import gzip
from pathlib import Path
import requests
import numpy as np
import struct

MNIST_URLS = {
    "traing-images-idx3-ubyte.gz": "http://yann.lecun.com/exdb/mnist/train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz": "http://yann.lecun.com/exdb/mnist/train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz":  "http://yann.lecun.com/exdb/mnist/t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz":  "http://yann.lecun.com/exdb/mnist/t10k-labels-idx1-ubyte.gz",
}

class MnistDataLoader:
    """MNIST data loader.

    Attributes:
        path: Path to the data directory.
    """
    def __init__(self, data_dir: str = "data/mnist"):
        """Initialize the MNIST data loader.

        Args:
            data_dir: Path to the data directory where the data will be downloaded.
        """
        self.path = Path(data_dir)
        if not self.path.exists():
            self.path.mkdir(parents=True, exist_ok=True)

    def _download(self, file_name: str, download_url: str):
        destination = self.path / file_name
        if not destination.exists():
            print(f"Downloading {download_url} to {destination}...")
            response = requests.get(download_url)
            response.raise_for_status()
            destination.write_bytes(response.content)

    def _parse_images(self, filename: str) -> np.ndarray:
        """Parse the images from the given filename.

        Args:
            filename: Path to the image file.

        Returns:
            Images as a numpy array.
        """
        with gzip.open(filename, "rb") as f:
            # Extract the header information
            # Magic: A special number that identifies the file type
            # N: Number of images
            # Rows: Number of rows in each image
            # Cols: Number of columns in each image
            magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
            assert magic == 2051, "Invalid magic number"

            data = np.frombuffer(f.read(), dtype=np.uint8)
            # Reshape the data into a 2D array of shape (N, rows * cols)
            # Normalize the data to be between 0 and 1
            return data.reshape(n, rows * cols).astype(np.float32) / 255.0

    def _parse_labels(self, filename: str) -> np.ndarray:
        """Parse the labels from the given filename.

        Args:
            filename: Path to the label file.

        Returns:
            Labels as a numpy array.
        """
        with gzip.open(filename, "rb") as f:
            # Extract the header information
            # Magic: A special number that identifies the file type
            # N: Number of labels
            magic, n = struct.unpack(">II", f.read(8))
            assert magic == 2049, "Invalid magic number"

            # Read the labels
            labels = np.frombuffer(f.read(), dtype=np.uint8)
            return labels

    def load_data(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Load the data from the given filenames.

        Returns:
            Tuple of (train_images, train_labels, test_images, test_labels).
        """
        # Download the data
        for file_name, download_url in MNIST_URLS.items():
            self._download(file_name, download_url)

        # Parse the data
        train_images = self._parse_images("train_images.gz")
        train_labels = self._parse_labels("train_labels.gz")
        test_images = self._parse_images("test_images.gz")
        test_labels = self._parse_labels("test_labels.gz")

        return train_images, train_labels, test_images, test_labels