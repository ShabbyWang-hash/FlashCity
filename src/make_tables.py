"""Build the standard 256-case marching cubes table from the installed scikit-image data."""
import base64
from pathlib import Path
import sys
import numpy as np
from skimage.measure import _marching_cubes_lewiner_luts as luts
shape, text = luts.CASESCLASSIC
table = np.frombuffer(base64.decodebytes(text.encode()), dtype='int8').reshape(shape)
with Path(sys.argv[1]).open('w') as f:
    f.write('__device__ __constant__ signed char tri[256][16]={\n')
    for row in table:
        f.write('{'+','.join(map(str,row))+'},\n')
    f.write('};\n')
