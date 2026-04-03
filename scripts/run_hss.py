"""Example: run HSS to find the optimal embedding location for a given attack."""

from pathlib import Path
import numpy as np
from PIL import Image

from analysis.hss import hss_select_location

_PROJECT_ROOT = Path(__file__).parent.parent

img_u8 = np.array(Image.open(_PROJECT_ROOT / "images" / "sunrise.png"), dtype=np.uint8)
images_u8 = {"sunrise": img_u8}

dominant = {"name": "scaling", "params": {"factor": 0.7}}
# or {"name": "jpeg_compression", "params": {"quality": 70}}
# or {"name": "shielding", "params": {"ratio": 0.25}}

(best_rc, info) = hss_select_location(images_u8, dominant_attack=dominant)
print(best_rc, info)
