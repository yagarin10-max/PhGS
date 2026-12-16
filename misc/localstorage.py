import os
import shutil
import logging
import tarfile
import tempfile
from pathlib import Path

project_name = "monosplat"

def get_local_dir():
    # local scratch for dataset.copy_to_local (TMPDIR, e.g. node-local disk on a cluster)
    tmp = os.environ.get("TMPDIR", tempfile.gettempdir())
    if "SLURM_JOB_ID" in os.environ:
        sub_dir = f"{project_name}/{os.environ['SLURM_JOB_ID']}"
    else:
        sub_dir = project_name
    tmp = os.path.join(tmp, sub_dir)
    return Path(tmp)

def local_storage_path(filename):
    return get_local_dir() / Path(filename).name

def copy_to_local_storage(filename, rank=None):
    storage = get_local_dir()
    os.makedirs(storage, exist_ok=True)
    new_filename = local_storage_path(filename)
    filename = Path(filename)
    if rank is not None and rank != 0:
        return new_filename
    if not new_filename.is_file() or \
        filename.stat().st_size != new_filename.stat().st_size:
        logging.info(f"Copying {str(filename)} to {str(new_filename)} ...")
        shutil.copyfile(filename, new_filename)
        logging.info("Finished copying.")
    return new_filename

def extract_tar(fn, unzip_dir):
    unzip_dir.mkdir(exist_ok=True, parents=True)
    logging.info(f"Unpacking {fn} to {unzip_dir} ...")
    tf = tarfile.open(fn)
    # Detect truncated copies (seen with parallel jobs reading the same network
    # share): compare the number of extracted files with the tar's member count.
    expected_files = [m for m in tf.getmembers() if m.isfile()]
    n_expected = len(expected_files)
    tf.extractall(unzip_dir, filter='fully_trusted')
    n_actual = sum(1 for p in unzip_dir.rglob("*") if p.is_file())
    logging.info(f"Finished unpacking ({n_actual}/{n_expected} files).")
    if n_actual < n_expected:
        raise RuntimeError(
            f"extract_tar: partial extraction detected — "
            f"expected {n_expected} files but found {n_actual} under {unzip_dir}. "
            f"Local tar may be truncated/corrupted (e.g. by concurrent NFS read). "
            f"Re-run serially or use copy_to_local=false."
        )
    fn.unlink()
    logging.info(f"Deleted {str(fn)}.")