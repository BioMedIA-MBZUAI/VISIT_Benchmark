# Verbatim excerpt of MRI_process/nifti_to_numpy.py lines 17-21 from vkola-lab/ncomms2022
# at commit e68d9b651e4200f56b5970458be417df82167a7b. Only "import numpy as np" is added.
import numpy as np


def normalize(data):
    data = data / np.mean(data)
    data = np.clip(data, 0, 8)
    return data
