import unittest
from collections import deque
from types import SimpleNamespace

from experiments.joint_search import indexed_space
from experiments.nell_frontier import Kernel, explore
from experiments.nell_frontier_policy import hall_witness
from search.dynamic_dfs import dynamic_search
from search.graph import Graph
from search.nlf_index import NLFIndex


class FrontierTests(unittest.TestCase):
    def test_exact_outcomes_and_steps(self):
        target = Graph.from_edges(5, [(0,1),(1,2),(2,3),(3,4),(4,0)], [0]*5)
        for edges in ([(0,1),(1,2)], [(0,1),(1,2),(2,0)]):
            query = Graph.from_edges(3,edges,[0]*3)
            space = indexed_space(query,NLFIndex(target))
            kernel = Kernel(space,"dynamic",None,None,None,"cpu")
            ref = dynamic_search(space,SimpleNamespace(seconds=10,budget=1000),False)
            actual = explore(kernel,"base",None,[("expand",kernel.root)],deque(),1000,10)
            self.assertEqual((actual["outcome"],actual["steps"]),(ref["outcome"],ref["steps"]))

    def test_defer_restores_and_counterfactual_keeps_siblings(self):
        target = Graph.from_edges(4,[(0,1),(1,2),(2,3)],[0]*4)
        query = Graph.from_edges(3,[(0,1),(1,2)],[0]*3)
        kernel = Kernel(indexed_space(query,NLFIndex(target)),"dynamic",None,None,None,"cpu")
        class Delay:
            def eligible(self,mode,kind,n):
                return kind == "decision" and not n.resumed
            def decide(self,kernel,mode,kind,n,force):
                return ("continue" if force == "bypass" else "defer"),n,{}
        forks = []
        def save(kind,value,stack,pending,budget,action,cost,info):
            forks.append(([*stack,(kind,value)],deque(pending),budget))
        result = explore(kernel,"delay",Delay(),[("expand",kernel.root)],deque(),1000,10,capture=save)
        self.assertEqual(result["first_on_replay"],1)
        self.assertTrue(any(p for _,p,_ in forks))
        for stack,pending,budget in forks:
            for force in (None,"bypass"):
                out = explore(kernel,"delay",Delay(),list(stack),deque(pending),*budget,force=force)
                self.assertEqual(out["outcome"],"sat")
                mapping = out["mapping"]
                self.assertEqual(len(set(mapping)),3)
                self.assertTrue(all(target.has_edge(mapping[u],mapping[v]) for u,v in query.edges()))

    def test_hall_certificate(self):
        d = {0:{1,2},1:{1,2},2:{1,2},3:{3,4}}
        witness = hall_witness(d)
        self.assertLess(len(set.union(*(d[v] for v in witness))),len(witness))
        self.assertFalse(hall_witness({0:{1,2},1:{1,2}}))
