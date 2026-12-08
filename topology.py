import numpy as np
from collections import deque


class TopologyGraph:


    def __init__(self):

        self.nodes = []
        self.edges = []


    def extract_free_regions(self, grid):

        """
        从occupancy grid提取自由区域
        """

        visited=np.zeros_like(
            grid,
            dtype=bool
        )


        regions=[]


        h,w=grid.shape


        for y in range(h):

            for x in range(w):


                # 已知自由区域
                if (
                    grid[y,x]==0
                    and not visited[y,x]
                ):

                    region=[]

                    queue=deque(
                        [(x,y)]
                    )

                    visited[y,x]=True


                    while queue:


                        cx,cy=queue.popleft()

                        region.append(
                            (cx,cy)
                        )


                        for dx,dy in [
                            (1,0),
                            (-1,0),
                            (0,1),
                            (0,-1)
                        ]:


                            nx=cx+dx
                            ny=cy+dy


                            if (
                                0<=nx<w
                                and
                                0<=ny<h
                                and
                                grid[ny,nx]==0
                                and
                                not visited[ny,nx]
                            ):

                                visited[ny,nx]=True

                                queue.append(
                                    (nx,ny)
                                )


                    regions.append(region)


        return regions



    def build_graph(self,grid):


        regions=self.extract_free_regions(
            grid
        )


        self.nodes=[]


        for r in regions:


            center=np.mean(
                r,
                axis=0
            )

            self.nodes.append(
                center
            )


        return self.nodes