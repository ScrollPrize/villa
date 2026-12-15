"""Import first: numpy madvises large arrays as huge pages; on this host (fragmented memory) every such
allocation can stall for seconds in kernel compaction (a 5 GB tifffile read ran at 2 MB/s). Plain pages
change nothing but speed."""
import numpy as np
try:
    np._core.multiarray._set_madvise_hugepage(False)
except AttributeError:
    pass
