import numpy as np



def coverage_rate(grid):


    known=np.sum(
        grid!=-1
    )


    total=grid.size


    return known/total