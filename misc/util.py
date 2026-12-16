from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def repo_path(path):
    """Resolve a config path: absolute paths are kept, relative ones are taken
    relative to the repository root (Hydra changes the working directory)."""
    if path is None or str(path) in ("", "None"):
        return None
    path = Path(str(path)).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path




def get_source_frame_ids():
    return [0]

def add_source_frame_id(novel_frames):
    return get_source_frame_ids() + novel_frames

def sec_to_hm(t):
    """Convert time in seconds to time in hours, minutes and seconds
    e.g. 10239 -> (2, 50, 39)
    """
    t = int(t)
    s = t % 60
    t //= 60
    m = t % 60
    t //= 60
    return t, m, s

def sec_to_hm_str(t):
    """Convert time in seconds to a nice string
    e.g. 10239 -> '02h50m39s'
    """
    h, m, s = sec_to_hm(t)
    return "{:02d}h{:02d}m{:02d}s".format(h, m, s)
