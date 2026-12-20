"""Windows ABI adapter for the isolated scikit-network 0.33 wheel only.

Its Python Louvain wrapper passes int64 arrays, but the Windows Cython wheel
exposes C int/long (both 32 bit on Windows). Preserve numerical values exactly.
Checkpoint replay is a required downstream acceptance check.
"""
import sys
import numpy as np
def install():
    if sys.platform!='win32':return
    import sknetwork.clustering.louvain as module
    if not hasattr(module,"optimize_core"):return
    original=module.optimize_core
    def compatible(*args):
        values=list(args)
        for i in range(3):
            a=values[i]
            assert a.size==0 or (a.min()>=np.iinfo(np.int32).min and a.max()<=np.iinfo(np.int32).max)
            values[i]=a.astype(np.int32)
        labels,increase=original(*values)
        return np.asarray(labels).astype(np.int64),increase
    module.optimize_core=compatible
    # Dense NumPy dot(sparse membership) produces an object array with this
    # SciPy/Windows combination. CSR preserves all graph entries and ordering.
    from scipy import sparse
    original_fit_transform=module.Louvain.fit_transform
    def csr_fit_transform(self,input_matrix,*args,**kwargs):
        return original_fit_transform(self,sparse.csr_matrix(input_matrix),*args,**kwargs)
    module.Louvain.fit_transform=csr_fit_transform
