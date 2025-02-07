import os
import zstandard as zstd
import tarfile
from io import BytesIO
from tqdm import tqdm

def compress_directory(input_dir: str, output_file: str, compression_level: int = 3) -> None:
    """
    Compress a directory into a single zstd compressed file.
    
    Args:
        input_dir (str): Path to the directory to compress
        output_file (str): Path where the compressed file will be saved
        compression_level (int): Compression level (1-22), default is 3
    """
    # Calculate total size of files to compress
    total_size = sum(
        os.path.getsize(os.path.join(dirpath, filename))
        for dirpath, _, filenames in os.walk(input_dir)
        for filename in filenames
    )
    
    # Create a BytesIO object to hold the tar archive
    tar_buffer = BytesIO()
    
    # Create a tar archive with progress bar
    with tarfile.open(fileobj=tar_buffer, mode='w') as tar:
        with tqdm(total=total_size, unit='B', unit_scale=True, desc="Creating tar archive") as pbar:
            for dirpath, _, filenames in os.walk(input_dir):
                for filename in filenames:
                    filepath = os.path.join(dirpath, filename)
                    tar.add(filepath, arcname=os.path.relpath(filepath, os.path.dirname(input_dir)))
                    pbar.update(os.path.getsize(filepath))
    
    # Get the tar data
    tar_data = tar_buffer.getvalue()
    
    # Compress the tar data with zstd
    cctx = zstd.ZstdCompressor(level=compression_level)
    with tqdm(total=len(tar_data), unit='B', unit_scale=True, desc="Compressing with zstd") as pbar:
        compressed_data = cctx.compress(tar_data)
        pbar.update(len(tar_data))
    
    # Write the compressed data to file
    with tqdm(total=len(compressed_data), unit='B', unit_scale=True, desc="Writing compressed file") as pbar:
        with open(output_file, 'wb') as f:
            f.write(compressed_data)
            pbar.update(len(compressed_data))

def decompress_directory(input_file: str, output_dir: str) -> None:
    """
    Decompress a zstd compressed file into a directory.
    
    Args:
        input_file (str): Path to the compressed file
        output_dir (str): Path where the contents will be extracted
    """
    # Get compressed file size
    compressed_size = os.path.getsize(input_file)
    
    # Read the compressed file with progress bar
    with tqdm(total=compressed_size, unit='B', unit_scale=True, desc="Reading compressed file") as pbar:
        with open(input_file, 'rb') as f:
            compressed_data = f.read()
            pbar.update(compressed_size)
    
    # Decompress the data with progress bar
    dctx = zstd.ZstdDecompressor()
    with tqdm(total=len(compressed_data), unit='B', unit_scale=True, desc="Decompressing data") as pbar:
        decompressed_data = dctx.decompress(compressed_data)
        pbar.update(len(compressed_data))
    
    # Create a BytesIO object with the decompressed data
    tar_buffer = BytesIO(decompressed_data)
    
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract the tar archive with progress bar
    with tarfile.open(fileobj=tar_buffer, mode='r') as tar:
        members = tar.getmembers()
        with tqdm(total=len(members), unit='files', desc="Extracting files") as pbar:
            for member in members:
                tar.extract(member, path=output_dir)
                pbar.update(1)


if __name__ == "__main__":
    train_path = '/Users/jun/Repository/Research/6-HOFE/code/DataCollection/tmp/bundlesdf/000623301312/2025-01-31_16-55-48.depth'
    compress_directory(train_path, train_path + '.zlib', 9)
    decompress_directory(train_path + '.zlib', train_path + '.decompressed')