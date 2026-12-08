"""Environment capture and reproducible seeds for new, separately named runs."""
import os
import platform
import random
import sys
from importlib.metadata import version, PackageNotFoundError

def environment():
    packages = {}
    for name in ['numpy', 'scipy', 'scikit-learn', 'pyod', 'python-flint', 'torch']:
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(python=sys.version, platform=platform.platform(),
                processor=platform.processor(), packages=packages)

def set_seed(seed):
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    try:
        import torch
    except ImportError:
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
