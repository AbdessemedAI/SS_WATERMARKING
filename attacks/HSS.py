from PIL import Image
import numpy as np
from HSS_generated import hss_select_location

img_u8 = np.array(Image.open("images/sunrise.png"), dtype=np.uint8)
images_u8 = {"baboon": img_u8}
dominant = {"name": "scaling", "params": {"factor": 0.7}}
# or {"name": "jpeg_compression", "params": {"quality": 70}}
# or {"name": "shielding", "params": {"ratio": 0.25}}
(best_rc, info) = hss_select_location(images_u8, dominant_attack=dominant)
print(best_rc, info)


